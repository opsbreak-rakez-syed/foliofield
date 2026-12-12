"""Stream a local Zarr/NumPy CT volume into a sparse, resumable Zarr ink field."""
import argparse
import itertools
from pathlib import Path
import time

import numpy as np
import torch
import zarr

from .reader import DIGEST, Reader
from .predict import infer_crop

EDGE = 256
MARGIN = 32
STEP = EDGE - 2 * MARGIN
VERSION = 1


def open_source(path):
    if str(path).endswith(".npy"):
        src = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        src = zarr.open(str(path), mode="r")
        if isinstance(src, zarr.Group):
            src = src["0"]
    if len(src.shape) != 3 or any(n <= 0 for n in src.shape):
        raise ValueError("Input must have three nonempty axes Z,Y,X")
    if np.dtype(src.dtype).kind not in "uif":
        raise ValueError("Input intensities must be real-valued")
    return src


def read_block(source, origin, end):
    """Crop at most EDGE voxels per axis and return the owned core."""
    size = np.array(source.shape, dtype=np.int64)
    origin = np.asarray(origin)
    end = np.asarray(end)
    # Shift the crop fully inside the volume near its end. Replicate
    # boundary values only when the entire input is smaller than a crop.
    lo = np.maximum(0, np.minimum(origin - MARGIN, size - EDGE))
    hi = np.minimum(lo + EDGE, size)
    index = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    data = np.asarray(source[index])
    missing = EDGE - np.array(data.shape)
    before = missing // 2
    if np.any(missing):
        data = np.pad(data, tuple(zip(before, missing-before)), mode="edge")
    inner = tuple(slice(int(a), int(b)) for a, b in zip(origin-lo+before, end-lo+before))
    return data, inner


def plan(shape, start, stop):
    """Assign every output voxel to exactly one core, even on a short last tile."""
    if not 0 <= start < stop <= shape[0]:
        raise ValueError("The requested z interval must be nonempty and inside the volume")
    bounds = np.array([stop, *shape[1:]], dtype=np.int64)
    offset = np.array([start, 0, 0])
    grid = (bounds - offset + STEP - 1) // STEP
    for idx in itertools.product(*(range(int(n)) for n in grid)):
        origin = offset + np.asarray(idx) * STEP
        end = np.minimum(origin + STEP, bounds)
        region = tuple(slice(int(a), int(b)) for a, b in zip(origin-offset, end-offset))
        yield idx, origin, end, region


def destination(path, meta, resume):
    path = Path(path)
    if path.exists():
        if not resume:
            raise FileExistsError(f"{path} already exists. Pass --resume for the same job.")
        group = zarr.open_group(str(path), mode="r+")
        if group.attrs.get("foliofield") != meta:
            raise ValueError("Output metadata mismatch. Use a new output directory.")
        return group["0"], group["completed"]
    grid = tuple((n + STEP - 1) // STEP for n in meta["shape"])
    group = zarr.open_group(str(path), mode="w-", zarr_format=2)
    pred = group.create_array("0", shape=tuple(meta["shape"]), chunks=(STEP,)*3,
                              dtype="u1", fill_value=0)
    done = group.create_array("completed", shape=grid, chunks=(1, 16, 16),
                              dtype="u1", fill_value=0)
    group.attrs["foliofield"] = meta
    return pred, done


def run(source_path, output_path, predictor, start=0, stop=None, resume=False, verbose=True):
    source = open_source(source_path)
    size = tuple(map(int, source.shape))
    stop = size[0] if stop is None else stop
    if not 0 <= start < stop <= size[0]:
        raise ValueError("Use a half-open z interval inside the input")
    shape = [stop-start, *size[1:]]
    meta = dict(format_version=VERSION, checkpoint=DIGEST, axes="zyx",
                source=str(Path(source_path).resolve()), source_shape=list(size),
                source_dtype=str(source.dtype), z_start=start, z_stop=stop,
                shape=shape, crop=EDGE, stride=STEP, encoding="uint8, divide by 255")
    output, done = destination(output_path, meta, resume)
    t0 = time.monotonic()
    processed = skipped = 0
    last_crop = pred = None
    for idx, origin, end, region in plan(size, start, stop):
        if resume and int(done[idx]):
            skipped += 1
            continue
        volume, inner = read_block(source, origin, end)
        if np.min(volume) == np.max(volume) and np.isfinite(volume.flat[0]):
            core = np.zeros(tuple(end-origin), dtype=np.float32)
        else:
            crop_id = tuple(np.maximum(0, np.minimum(origin-MARGIN, np.array(size)-EDGE)))
            if crop_id != last_crop:
                pred = predictor(volume)
                last_crop = crop_id
            if pred.shape != volume.shape or not np.isfinite(pred).all():
                raise ValueError(f"Invalid prediction in block {idx}")
            core = pred[inner]
        output[region] = np.rint(np.clip(core, 0, 1) * 255).astype("u1")
        # Committing after the chunk write makes each unfinished core retryable.
        done[idx] = 1
        processed += 1
        if verbose:
            seconds = time.monotonic() - t0
            print(f"Block {idx} complete, {processed + skipped}/{done.size}, "
                  f"{seconds / processed:.2f} s per new block", flush=True)
    return processed, skipped


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", help="ZYX .npy, local Zarr array, or group with array 0")
    cli.add_argument("output", help="New local Zarr group")
    cli.add_argument("--weights", default="reader-v4.pth")
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--batch", type=int, default=2)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--z-start", type=int, default=0)
    cli.add_argument("--z-stop", type=int)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if args.batch < 1 or args.threads < 1:
        cli.error("--threads and --batch must be positive")
    torch.set_num_threads(args.threads)
    reader = Reader(args.weights, device=args.device)
    result = run(args.source, args.output, lambda v: infer_crop(v, reader, args.batch),
                 args.z_start, args.z_stop, args.resume)
    print(f"Finished {result[0]} new blocks, reused {result[1]}")


if __name__ == "__main__":
    main()
