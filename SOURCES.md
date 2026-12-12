# Reproduction manifest

## Model and training regions

FolioField trains **zero parameters**. The list of training volumes, regions and coordinates for this submission is empty. There is no pretraining, fine-tuning, teacher, pseudo-labeling, calibration fit or scroll-specific adaptation. All runs use the same inference settings and a single frozen third-party checkpoint. The [3D Ink Detection Prize](https://scrollprize.org/prizes#3d-ink-detection-prize) explicitly permits Reader V4.

* [Reader V4](https://github.com/DomRusso2/reader-v4) by Domenico Russo. [Download the exact weights](https://huggingface.co/domenicor046/reader-v4/resolve/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth). SHA-256 `d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb`. The command in the README fetches and verifies this file. See the [MIT notice](reader-license.txt).
* Upstream training provenance follows the author's [V4 description](https://github.com/DomRusso2/reader-v4), [ScribblePU](https://github.com/DomRusso2/scribble-pu) and [Reader V3 corpus](https://github.com/DomRusso2/reader-v3). V4 uses stroke centrelines derived from the V3 corpus. See the [source labels and segment archive](https://huggingface.co/datasets/domenicor046/reader-v2-labels) and [Vesuvius open data](https://scrollprize.org/data). Reproduction starts from the published checkpoint. No upstream training run is required.
* The standalone adapter implements the layers specified by the checkpoint. Architecture references include the team's [koine_machines](https://github.com/ScrollPrize/villa/tree/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0/ink-detection/koine_machines) and [Vesuvius models](https://github.com/ScrollPrize/villa/tree/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0/vesuvius/src/vesuvius/models/build) ([MIT notice](villa-license.txt)). Local patch sampling and normalization are part of this method.

## Development and evaluation

Only PHerc0139 was used to develop the geometry and choose settings. The coordinates below describe development data, including the benchmark. There is no independent test split. This scroll also appears in the upstream label corpus.

All coordinates are zero-based. These are 256 × 256 × 256 crops of PHerc0139, volume 20250728140407, 9.362 µm, 113 keV. The second pair locates the centre of the associated 320 × 320 comparison window in the published render for segment 20260112000000-w043_2026011217. Comparison windows cover all 28 layers, with layers 6 through 22 inclusive used by the reference reader.

| ID | CT origin (z, y, x) | Render centre (y, x) |
|---|---|---|
| A | 6656, 3072, 4352 | 4500, 2204 |
| B | 6144, 3968, 1792 | 3844, 5853 |
| C | 6144, 3840, 1536 | 3844, 6119 |
| D | 6144, 3584, 1664 | 3834, 6365 |
| E | 7296, 3840, 1664 | 4982, 6109 |
| F | 2816, 2048, 3072 | 308, 861 |
| G | 3200, 2048, 3200 | 728, 1056 |

Exploration also used a 384 × 384 × 128 CT window starting at (6656, 3456, 4480), including the subwindow starting at (6720, 3520, 4480) of size 256 × 256 × 128, and a 28 × 640 × 512 reference window at (0, 4224, 2432). Development included inspecting the same segment's mesh, supervision, labels and higher-resolution ink maps (2.399 and 1.129 µm). The benchmark uses the 20260918 labels for scan 20260102150214 and the mesh for scan 20250728140407. [benchmark_data.py](benchmark_data.py) contains the exact bucket, keys, resolutions and digests. The volume runner imports none of these data.

## Credit and licenses

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Vesuvius Challenge.

The [data catalog](https://scrollprize.org/data#licenses) gives the source terms. CT data and derived images retain their [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms. Downloaded data, generated images and model weights remain separate from the [MIT-licensed code](LICENSE).
