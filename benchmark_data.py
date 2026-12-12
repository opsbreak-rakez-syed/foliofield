"""Small pinned PHerc0139 benchmark. No downloads occur on import."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import argparse
import itertools
import time

import numpy as np
import requests
import zarr

# Regions centered near the labeled areas on the w043 sheet of PHerc0139.
# Each tuple lists an ID, a ZYX origin and an approximate YX center in
# the 9.362 µm surface render. Only the diagnostic uses surface coordinates.
CASES = [
    ("A", (6656, 3072, 4352), (4500, 2204)),
    ("B", (6144, 3968, 1792), (3844, 5853)),
    ("C", (6144, 3840, 1536), (3844, 6119)),
    ("D", (6144, 3584, 1664), (3834, 6365)),
    ("E", (7296, 3840, 1664), (4982, 6109)),
    ("F", (2816, 2048, 3072), (308, 861)),
    ("G", (3200, 2048, 3200), (728, 1056)),
]

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/"
SCAN = "volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/"
SEG = "segments/20260112000000-w043_2026011217/"
RENDER = SEG + "surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr/"
MESH = SEG + "mesh/20260112000000-on-20250728140407-9.362um.tifxyz/"
LABELS = SEG + "ink-labels/2.399um-volume-20260102150214/20260918/"


def fetch(src, path):
    if path.is_file():
        return path
    path.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(3):
        try:
            r = requests.get(BASE + src, timeout=45)
            r.raise_for_status()
            partial = path.with_name(path.name + ".part")
            partial.write_bytes(r.content)
            partial.replace(path)
            return path
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def verify(data, digest):
    actual = sha256(data).hexdigest()
    if actual != digest:
        raise ValueError(f"Open data digest mismatch. Expected {digest}, got {actual}.")


def cut(source, origin, shape, chunks, cache):
    """Read just the needed uncompressed Zarr v2 chunks, in ZYX order."""
    low = np.asarray(origin) // chunks
    high = (np.asarray(origin) + shape - 1) // chunks + 1
    staging = np.empty((high-low) * chunks, dtype=np.uint8)
    items = list(itertools.product(*(range(n) for n in high-low)))

    def load(index):
        key = "0/" + "/".join(map(str, low + index))
        path = fetch(source + key, cache / key)
        return np.fromfile(path, np.uint8).reshape(chunks)

    def region(start, size):
        return tuple(slice(i, i+n) for i, n in zip(start, size))

    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset, data in zip(items, pool.map(load, items)):
            staging[region(np.asarray(offset)*chunks, chunks)] = data
    return staging[region(np.asarray(origin) % chunks, shape)].copy()


def prepare(folder):
    digests = {
        "z": "b2536418fea6d9c67f2877d08dfbd17e504594c763f8728d04dfb55ca1efb93f",
        "y": "0371b951a2ca0124b70c76855e52518eda050690a73b4c2557a09322cf6e94a7",
        "x": "7435434f9ac4cc4fb34a628c245ecc4302b7a7f6997f3c2636cd09a23e941dd4",
    }
    for name, digest in digests.items():
        key = name + ".tif"
        verify(fetch(MESH + key, folder / key).read_bytes(), digest)
    masks = [
        ("inklabels", "3980ba529cef128c69d1776d24f08b3dddaee0c52835a404725e316afc4cf11a"),
        ("supervision", "e11fe959bcdcb79c1abb9f42a826f678052785dacab23df6f002a98c189e782a"),
    ]
    for name, digest in masks:
        for f in ("zarr.json", "c/0/0"):
            fetch(LABELS + name + ".zarr/2/" + f, folder / name / f)
        a = zarr.open_array(str(folder / name), mode="r")
        if a.shape != (5940, 7900) or a.dtype != np.uint8:
            raise ValueError("Unexpected evaluation mask")
        verify(a[:].tobytes(), digest)
    digests = {
        "A": [
            "5e3500330750b0967dc3105b2d885e8d6b08755f04fb9117472987c17a937d17",
            "4853794b0148978fbce10b654f7a7c83f718e7bcdf64c921c4f98f64345c7f9d"
        ],
        "B": [
            "3a3af1e6bb28490c1f058a6a910cf3d3795b7d326f9502b2d81aff8a7cdb7d11",
            "dfa22feebda4daf565f56f1f5310fdcd2d3c6e0056f6456344548b0c13043a8a"
        ],
        "C": [
            "eee3eab0db109ba67652ecf88e02f223a34d2e2a73e956ead50c27a85345cf8e",
            "930ff4c6d3eccb54946cf6e87bc9113b2c04b51190c7d9892fa2a27f97a33058"
        ],
        "D": [
            "5a5cde2400e10c801a5911d074a5728804c9a8dede47c3cf1e37ca8b4b930a0d",
            "c823ec922b5f66ba84f42daa1dba41d54102f371de164e9c68b1058441e3226d"
        ],
        "E": [
            "7de186542ea36999573efd2717a4c7ba17e162d8a6f3c946b2cd32f88a917e94",
            "91ece5ee3b40ed8056d7aebde506c3eff08281b6503c12dfc9a639dd90672ee4"
        ],
        "F": [
            "c021764b2ce73b66795b40f9cc665360d1da2bc41fe55b45dc1e6646b13850b9",
            "e82f40fe2a747f153b058261755181f539066bb2bec795280aa0b6e712017c8d"
        ],
        "G": [
            "aee5b20023e60450fdebbd72b153e3634323c4825742f272160c16921b0b77c6",
            "6e6cc515dc70e73f4e1b3b5d9a70b0e15ec9c4660139e30970f439909a6a24b1"
        ]
    }
    for key, origin, (y, x) in CASES:
        raw = cut(SCAN, origin, (256,)*3, (128,)*3, folder / "chunks" / "ct")
        verify(raw.tobytes(), digests[key][0])
        np.save(folder / f"{key}.npy", raw)
        ref = cut(RENDER, (0, y-160, x-160), (28, 320, 320), (28, 128, 128),
                  folder / "chunks" / "reference")
        verify(ref.tobytes(), digests[key][1])
        np.save(folder / f"{key}-ref.npy", ref)
        print("Verified", key, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    prepare(cli.parse_args().data)
