# FolioField

Turn one raw CT cube into a 3D field of ink scores. FolioField finds short stretches of papyrus inside the cube, follows their curvature, reads each stretch with frozen Reader V4, then places the response back on the sheet in voxel coordinates.

**Input** · isotropic CT in Z, Y, X order at native 8–9.6 µm resolution.

**Output** · one score per voxel in the same coordinate system.

**Preferred rendering** · maximum along the recto normal from −3 to +3 voxels inclusive.

This is an entry for the [Vesuvius 3D Ink Detection Prize](https://scrollprize.org/prizes#3d-ink-detection-prize). Inference requires only raw voxels and [one fixed, publicly available checkpoint](SOURCES.md). No external segmentation, centreline, surface coordinates or whole-scan statistics enter the prediction.

## Run

Start in the repository root in a fresh Python 3.14 environment. The CPU path uses the package versions below. For GPU inference install the matching CUDA build of PyTorch first.

```sh
python -m pip install -r requirements.txt
python -m foliofield.reader reader-v4.pth
python -m unittest -v test_foliofield
```

The second command downloads 138 MB and checks the SHA-256. The reader checks the digest again before loading. For an offline run, copy the [pinned checkpoint](SOURCES.md) to the working directory or pass its path via `--weights`.

Run a whole volume or a half-open range of z planes with the same settings across scrolls.

```sh
python -m foliofield.volume CT.zarr ink.zarr --device cuda --batch 2
python -m foliofield.volume CT.zarr range.zarr --z-start 50 --z-stop 500 --device cuda --batch 2
```

* Use `--device cpu --threads 4` on a CPU. Input can be a local Zarr group with level `0`, a 3D Zarr array or a memory-mapped `.npy` file. Use finite intensities increasing with attenuation.
* Output is a local Zarr v2 group. Array `0` holds unsigned bytes. Divide by 255 for scores in [0, 1]. A score measures relative ink evidence. The z origin equals `--z-start` and the group attribute `foliofield` records the mapping. Context can extend past the requested output interval within each input cube.
* To restart, repeat the same command with `--resume`. The `completed` array marks each core after its write. Keep the source immutable. The runner checks the source path, dimensions, dtype, checkpoint and region metadata, without hashing the whole scan. Use one writer per destination.
* The CPU benchmark takes tens of seconds per occupied 256³ cube on a desktop. Whole scrolls can require many thousands of cubes. For parallel runs, split z at multiples of 192 and give each process its own output. This preserves the whole-volume grid. The included measurements use CPU inference. Full-scroll throughput and CUDA performance remain unmeasured.

## Method

1. **Find boundaries.** Measure robust contrast inside one cube. On a half-resolution grid, find peaks of the directed intensity change along each axis in both directions. Keep peaks with a substantial gradient component along the chosen axis. Each peak votes for a boundary with a normal pointing toward lower attenuation.
2. **Separate sheets.** Link neighbouring peaks when the difference in height agrees with the local tangent. A component with multiple heights on one ray may have crossed a gap between sheets. Tighten the tangent tolerance on these components and split them. Discard fragments with too little context to read a stroke.
3. **Build local coordinates.** Fit a plane at each location with Gaussian-weighted least squares. Limit its departure from the nearby measurements. Bridge a small hole when the wider fit has sufficient support and low residual variance. Shift the estimated boundary one voxel inward and retain a support map.
4. **Read.** Interpolate 17 planes along the estimated normals, correcting handedness for the direction of the boundary. Clip each stack at its own 1st and 99th percentiles and standardize using the median and median absolute deviation. A small PyTorch adapter runs Reader V4's depth fusion, residual encoder, decoder and ink head.
5. **Localize.** For sigmoid response p and geometric support s, use `s × clip((p − 0.26) / 0.64, 0, 1)`. Deposit this score with a Gaussian depth profile of about 1.4 voxels along the normal, truncated at five grid steps on either side of the rounded height. Retain the maximum when estimates overlap. Unsupported voxels stay at zero.

Each prediction sees at most 256³ voxels, or 2.458 mm per side at 9.6 µm. The runner uses disjoint 192³ output cores with 32 voxels of usual context on each side. It shifts the cube inside the scan near an edge and replicates edge values on axes shorter than 256. The only reused prediction is for an identical input crop. Fixed thresholds, weights and core selection apply everywhere.

## Reproduce the development check

```sh
python benchmark_data.py
python benchmark.py
python -m foliofield.volume data/A.npy example.zarr --device cpu
python -m foliofield.volume data/A.npy example.zarr --device cpu --resume
```

The downloader verifies checksums for seven crops of PHerc0139 and their comparison data. The first benchmark output is `report/metrics.json`. Compare with [the recorded results](results/metrics.json). In `report/panels.png`, rows run from A to G. The columns show supervised ink labels, Reader V4 on the published surface stack, the rendered 3D prediction, and responses displaced by ten voxels on either side. Pass `--save-fields` to keep floating-point predictions.

| Measure | Macro mean | Regions |
|---|---:|---|
| Correlation with surface-informed Reader V4 | 0.8152 | A–G |
| Ink rank AUC, crop-only field | 0.7160 | A–E |
| Ink rank AUC, surface-informed Reader V4 | 0.7538 | A–E |
| Mean response on the sheet | 0.2302 | A–G |
| Mean response ten voxels away | 0.0380 | A–G |

The benchmark runs the raw crop predictor before comparison. It projects the result onto a published mesh using the preferred slab, omits a 16-voxel crop border and checks local mesh area. A displaced slab can include real ink on a second layer. Its mean measures depth selectivity only. The reference uses the same reader on the published surface stack. It has access to geometry that the crop predictor must infer.

The AUC uses supervised pixels in a 2.399 µm scan at pyramid level 2, mapped by nominal pitch ratio. Registration is approximate. F and G lack supervised pixels. Each eligible region has equal weight. These hand-selected regions come from one development segment and may overlap upstream training data. Correlation can reflect shared reader errors. Sheet contacts, short fragments and steep folds can cause omissions or transfer scores onto a neighbour. The figures establish neither readability nor accuracy on reserved scrolls.

See [sources and data coordinates](SOURCES.md) for training provenance, licenses and attribution.
