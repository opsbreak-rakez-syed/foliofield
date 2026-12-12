"""Compare crop-only responses with public labels and a surface-informed reader."""
import argparse
from pathlib import Path
import json

import torch
import zarr
from PIL import Image

from benchmark_data import CASES
from foliofield.predict import infer_crop
from foliofield.reader import Reader
import numpy as np
import tifffile
from scipy import ndimage as nd
from scipy.stats import rankdata


def reference(mesh, yx, start, shape, pad=16):
    y, x = yx
    uv = np.mgrid[y-160:y+160, x-160:x+160]
    q = np.stack([nd.map_coordinates(a, uv / 20, order=3) for a in mesh])
    q -= np.asarray(start)[:, None, None]
    normal = np.cross(np.gradient(q, axis=1), np.gradient(q, axis=2), axis=0)
    mag = np.linalg.norm(normal, axis=0)
    normal /= np.maximum(mag, 1e-6)
    margin = np.minimum(q, np.array(shape)[:, None, None]-1-q).min(0)
    inside = (margin >= pad) & (mag > .5) & (mag < 2)
    return q, normal, uv, inside


def render(out, zyx, normal, offset=0):
    """Max projection within three voxels of an evaluation plane."""
    return np.maximum.reduce([nd.map_coordinates(out, zyx + k * normal, order=1)
                              for k in range(offset - 3, offset + 4)])


def auc(positive, response):
    n1 = int(np.sum(positive))
    n0 = len(response) - n1
    if not n0 or not n1:
        return None
    u = rankdata(response)[positive].sum() - n1*(n1+1)/2
    return round(float(u/(n1*n0)), 4)


def score(pred, ref, mesh, yx, start, ink, sup):
    q, n, uv, mask = reference(mesh, yx, start, pred.shape)
    p = render(pred, q, n)
    ref = ref.astype(np.float32)
    # Both surfaces use a 20-pixel mesh, but on different physical scales.
    ids = np.rint(uv * (9.362 / (4*2.399))).astype(int)
    labels = ink[tuple(ids)] != 0
    active = (sup[tuple(ids)] != 0) & mask
    stats = dict(pixels=int(mask.sum()),
                 correlation=round(float(np.corrcoef(p[mask], ref[mask])[0, 1]), 4),
                 labeled=int(active.sum()), positive=int(labels[active].sum()),
                 baseline_auc=auc(labels[active], ref[active]),
                 volume_auc=auc(labels[active], p[active]))
    # A spatial control for how selective the response is in depth.
    # Other nearby sheets can carry real ink, so it is not a negative label.
    offset = .5 * (render(pred, q, n, -10) + render(pred, q, n, 10))
    stats.update(on_surface=round(float(p[mask].mean()), 4),
                 nearby=round(float(offset[mask].mean()), 4))
    return stats, (labels, ref, p, offset, mask, active)


def contact_sheet(columns):
    labels, ref, pred, other, mask, active = columns
    labels = np.where(active, labels.astype(float), .16)
    layers = [labels, np.clip((ref - .26) / .64, 0, 1), pred, other]
    return np.hstack([np.where(mask, layer, .05) for layer in layers])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", default="reader-v4.pth")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--out", type=Path, default=Path("report"))
    cli.add_argument("--save-fields", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(exist_ok=True, parents=True)
    reader = Reader(args.weights, args.device)
    mesh = np.stack([tifffile.imread(args.data / f"{a}.tif") for a in "zyx"])
    ink, sup = [zarr.open_array(str(args.data / name), mode="r")[:]
                for name in ("inklabels", "supervision")]
    results = {}
    pages = []
    for key, origin, center in CASES:
        raw = np.load(args.data / f"{key}.npy")
        pred = infer_crop(raw, reader)
        if args.save_fields:
            np.save(args.out / f"{key}.npy", pred)
        reference_slab = np.load(args.data / f"{key}-ref.npy")
        ref = reader(reference_slab[None, 6:23])[0]
        stats, columns = score(pred, ref, mesh, center, origin, ink, sup)
        results[key] = stats
        print(key, stats, flush=True)
        pages.append(contact_sheet(columns))
    results["macro"] = {
        name: round(float(np.mean([r[name] for r in results.values() if r[name] is not None])), 4)
        for name in ("correlation", "baseline_auc", "volume_auc", "on_surface", "nearby")
    }
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    Image.fromarray(np.rint(255 * np.vstack(pages)).astype("u1")).save(args.out / "panels.png")


if __name__ == "__main__":
    main()
