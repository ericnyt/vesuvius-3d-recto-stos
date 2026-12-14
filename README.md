# vesuvius-3d-recto-stos

Zero-mesh 3D ink detection for 7.9-9.6 um Herculaneum scroll scans. Every prediction is made inside a single crop of at most 2.5 mm per side (256^3 voxels at about 9 um), using only the voxels in that crop plus a precomputed umbilicus file, as required by the 3D Ink Detection prize rules (`ScrollPrize/villa` PR #2912). No whole-scroll mesh, segmentation or `.tifxyz` surface is read at inference time.

MIT licensed. Everything in this repository was written for it; the only external pieces are three MIT 2.5D reader checkpoints that are downloaded at runtime (see "Models").

![Clean showcase montage](docs/assets/prize_showcase_clean_4panel_step4_montage_final.png)

*Flattened 4-panel views (CT, label, bridge output, contrast-stretched output) from run 09c (`argus-v3`, `--depth-offsets=-2,0,2`, `--global-grid`, `--foliation-step 4.0`) on the four clean showcase targets: PHerc0841 seg 213127 (0.8117), PHerc0139 w047 (0.8955), PHerc1447 w058 (0.7748) and PHerc1447 w060 (0.8166).*

## How it works

The core is `CropRecto25DBridge` (`src/recto_stos/crop_recto_bridge.py`, `src/recto_stos/bridge_distill_3d.py`). For each crop:

1. **Sheet field.** A 3D CT structure tensor gives local sheet normals. The umbilicus file (PR #2912 Exception 1) gives an inward radial direction, which fixes the normal sign so it always points from verso to recto.
2. **3D Poisson foliation.** The normal field is integrated into a scalar potential `phi` by solving `min ||grad(phi) - n||^2` with Neumann boundaries through an exact 3D DCT-II solve. Level sets of `phi` are smooth sheet-following leaves through the crop; they are spaced every `--foliation-step` voxels (default 4.0). With `--foliation-axes auto` the solve is run along the dominant axes for curved inner wraps.
3. **2.5D reading on the leaves.** Each leaf is resampled into a 17-slice (or 32-slice on chart fallback) tangent slab with robust MAD standardization and read by whitelisted MIT 2.5D readers. Leaves are scored in GPU batches (`--leaf-batch-size`, bf16 autocast on CUDA). `--depth-offsets=-2,0,2` reads each leaf at three offsets along the normal and averages the logits.
4. **Splat back to 3D.** Leaf predictions are written back to voxels with a directional normal-peak NMS of radius 1.5 voxels, so a voxel only takes the prediction from the nearest sheet along its normal. This is what keeps ink from bleeding into the next wrap.
5. **Tiling.** Adjacent crops are combined only by overlap weighting (PR #2912 Exception 2). `--global-grid` snaps tile starts to a whole-volume lattice so results do not depend on where a z-ROI starts. This is the same idea as the upstream `stos infer --global-grid` in open PR #2983 (evilaliv3); here it is applied to the foliation bridge.

Optionally the 2.5D logits can be fused with a 3D `StosNet` model (`--stos-ckpt`). `bridge_distill_3d.py` and `colab_jobs/run_p3_bridge_self_distill_3d.py` contain a distillation path that trains a native `fs=1` 3D `StosNet` student from random initialisation on bridge teacher cubes, with no external label set and no pretrained backbone (`init_from` must be `None`). Student results are not reported here yet.

## Models

| Reader | Source | License |
| :--- | :--- | :--- |
| `argus-v3` | `ruiconte/argus-v3` (Hugging Face) | MIT |
| `reader-v3` | `domenicor046/reader-v3` (Hugging Face) | MIT |
| `reader-v4` | `domenicor046/reader-v4` (Hugging Face) | MIT |

Only these three ids are accepted by `load_whitelisted_25d_reader`. Weights are fetched at runtime and not redistributed. `load_stos_checkpoint_or_ensemble` refuses any checkpoint whose name carries a non-commercial marker.

## Results

### Exact PR #2877 PHerc0841 benchmark (9.366 um, 60,213 points, all 3 segments)

`scripts/run_pr2877_exact_benchmark.py` runs the exact `surface_benchmark` query set and Mann-Whitney ROC-AUC scorer from `ScrollPrize/villa` PR #2877 (DeepakEz) across all three held-out PHerc0841 segments (`30,905 + 18,750 + 10,558 = 60,213` strict validation points, normal offsets `-4..+4` voxels at `9.366 um`), predicting only inside global-grid `256^3` crops (`stride=192`, `163` active crops, `13.52 s/crop` on an NVIDIA L4) with no mesh input (`eval/pr2877_pherc0841_exact.json`):

| Segment | Points | `stos` (PR #2877) band-max | Bridge + `argus-v3` (`offset=0`) at-point | Bridge + `argus-v3` (`offset=0`) band-max | `reader-v3` on surface mesh (PR #2877) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `20260220213127-w00` | 30,905 | 0.4950 | 0.7001 | **0.8179** | 0.9140 |
| `20260220214732` | 18,750 | 0.5500 | 0.7875 | **0.8380** | 0.8790 |
| `20260221022814` | 10,558 | 0.5920 | 0.7633 | **0.7791** | 0.8300 |
| **3-segment macro mean** | **60,213** | **0.5460** (`0.5500` point) | **0.7503** | **0.8117** (`+0.2657` vs `stos`) | **0.8750** |

### Internal two-segment harness and reader comparison

Prior to the exact PR #2877 rerun above, reader choice and inter-wrap bleed were compared on our own two-segment evaluation harness (segments `213127` and `022814`, `60,200` sampled points, `9.366 um`, `offset=0`):

### PHerc0841 (fully unseen, 9.366 um, 60,200 points, segments 213127 and 022814, offset 0)

| Method | Band-max AUC |
| :--- | :---: |
| `stos-25.57m` official (from PR #2877) | 0.5460 |
| `andreBurnt/Lift9` (reported value) | 0.5820 |
| Bridge + `reader-v4` | 0.6317 |
| Bridge + `reader-v3` | 0.6875 |
| Bridge + `argus-v3` + `reader-v3` | 0.6975 |
| **Bridge + `argus-v3`** | **0.7115** |

For Bridge + `argus-v3`: segment 213127 alone scores 0.7923; bleed fraction 0.026. Segment 022814 is a tightly curved inner wrap and is the weaker of the two.

### Other clean holdouts (Bridge + `argus-v3`, offset 0)

| Scroll / region | Band-max AUC | Bleed |
| :--- | :---: | :---: |
| PHerc1447 w058 + w060, `Z <= 14500` (below the reserved top third) | 0.7447 | 0.0098 |
| PHerc0139 w047 (`20260206000001`), 2-tile eval | 0.9018 | 0.0196 |
| PHerc0139 w047, showcase window | 0.8886 | 0.0196 |

`w047` is clean for the training-free bridge + reader numbers reported above; it lies inside our `StosNet` training and distillation Z ranges on PHerc0139, so it is a same-scroll, different-wrap holdout and will not be used to score the 3D student.

### Depth jitter, batched leaves and throughput

| Run | Setting | Result |
| :--- | :--- | :--- |
| 09a | `argus-v3`, `--depth-offsets=-2,0,2`, `--global-grid`, `--foliation-step 4.0`, 3 clean scrolls (3-tile eval) | Macro band-max AUC 0.7812 (point 0.7089, bleed 0.0315): PHerc0139 w047 0.8960 (bleed 0.0274), PHerc1447 w058+w060 0.7649 (bleed 0.0226), PHerc0841 0.6828 (bleed 0.0444) |
| 09b | `argus-v3` 0.75 + `reader-v3` 0.25, same settings | Macro band-max AUC 0.7819 (point 0.7052, bleed 0.0254): PHerc0139 w047 0.9024 (bleed 0.0214), PHerc1447 w058+w060 0.7637 (bleed 0.0191), PHerc0841 0.6797 (bleed 0.0358) |
| 09c | `argus-v3`, `--depth-offsets=-2,0,2`, `--global-grid`, `--leaf-batch-size 32`, 4 showcase windows (512x1280) + A100 throughput (88 active 256^3 crops) | Showcase band-max AUC: PHerc0841 213127 0.8117 (cov 95.7%), PHerc0139 w047 0.8955 (cov 98.7%), PHerc1447 w058 0.7748 (cov 93.0%), PHerc1447 w060 0.8166 (cov 98.2%). Throughput: 9.61 s/crop (1.75M vox/s, 86.0 mm^3/min @ 9.362 um), 1.89 ms empty-crop skip, mean 100.3 h (stride 192) or 43.6 h (stride 256) A100 GPU-hours per GP-2027 reserved top-third z-ROI (about 2.5x faster wall time than unbatched offset-0 inference even with 3 depth offsets) |

The `-2,0,2` depth jitter shows a clear split across wrap geometry: it improves buckled/flatter wraps (PHerc1447 macro 0.7447 -> 0.7649, and all four showcase windows) but softens tightly curved inner wraps (PHerc0841 macro drops from 0.7115 at offset 0 to 0.6828 with wider bleed 0.026 -> 0.044). Mixing in 0.25 `reader-v3` (09b) brings 3-scroll bleed down from 0.0315 to 0.0254 and reaches 0.9024 on PHerc0139 w047. A denser `--foliation-step 2.5` check under the same `-2,0,2` settings scored slightly lower (0.7769 macro: 0.8943 / 0.7609 / 0.6757), so `step=4.0` remains the default.

### Contamination audit

`argus-v3`, `reader-v3` and `reader-v4` were trained on `domenicor046/reader-v2-labels`. Any evaluation segment in that set, or next to one in 3D, is in-distribution for the readers and cannot be used as a holdout. We checked every segment we evaluate against that manifest:

| Segment(s) | Status | Used for holdout claims |
| :--- | :--- | :---: |
| PHerc0841 213127, 022814 | Not in reader-v2-labels; PHerc0841 is never used for training | Yes |
| PHerc1447 w058, w060 (`Z <= 14500`) | Not in reader-v2-labels; outside the reserved top third | Yes |
| PHerc0139 w047 `20260206000001` | Not in reader-v2-labels (same-date IDs `20260206000000` on w042 and `20260206000002` are in reader-v2-labels and are not evaluated). Clean for the training-free bridge + reader numbers only; lies inside our StosNet training/distillation regions on PHerc0139, so not used to score the 3D student | Yes (bridge + reader only) |
| PHerc0139 w055-w059 | Overlap reader-v2-labels training segments | No, excluded |
| PHerc0009B `20250919130642` | Listed in reader-v2-labels | No, excluded |
| PHerc0009B `20250510172639` | 3D bounding box adjacent to reader-v2-labels segment `20250510172804` | No, used only for a separate foliation-axes ablation |

`colab_jobs/run_p3_prize_showcase_4scroll.py` writes this audit into every report JSON (`contamination_audit`).

## Reserved-zone firewall

The highest-z third (`z >= floor(2/3 * z_total)`) of each of the 13 `grand-prize-2027` 8.64-9.36 um volumes is reserved. `GP2027_RESERVED_VOLUME_SPECS` in `crop_recto_bridge.py` lists those 13 volumes, matched by both scroll id and volume id, and `validate_training_region_non_reserved` raises `ValueError` on any training region or distillation cube that overlaps a reserved zone by even one slice (including cross-resolution scans mapped onto their coarse volume). `export_training_regions_manifest` writes the exact training coordinates to `training_regions_manifest.json`. PHerc0841 is rejected as a training region outright, and the distillation harvester (`validate_distill_cube_non_reserved`) also excludes PHerc1447, so both eval scrolls stay unseen.

Only four umbilicus files ship, all for public evaluation volumes: `configs/umbilicus/PHerc0841__20250821151531.json`, `PHerc0139__20250728140407.json`, `PHerc1447__20250521151220.json`, `PHerc0009B__20250521125136.json`.

## Install and test

```bash
uv pip install -e ".[io,dev]"
pytest
```

The tests run on CPU with synthetic volumes; no network or GPU is needed.

## Usage

Single crop or z-ROI with the bridge (if no umbilicus file exists yet for a volume, precompute one offline first with `--estimate-umbilicus-out`):

```bash
python colab_jobs/run_p3_crop_recto_25d_bridge.py \
  --volume /path/to/scroll_masked.zarr \
  --voxel-um 9.366 \
  --estimate-umbilicus-out predictions/umbilicus.json

python colab_jobs/run_p3_crop_recto_25d_bridge.py \
  --volume /path/to/scroll_masked.zarr \
  --umbilicus configs/umbilicus/PHerc0841__20250821151531.json \
  --z-min 8000 --z-max 8256 \
  --voxel-um 9.366 \
  --reader-models argus-v3 \
  --depth-offsets=-2,0,2 \
  --global-grid \
  --sheet-extractor poisson_foliation --foliation-step 4.0 --foliation-axes auto \
  --normal-nms-radius 1.5 \
  --output-tif predictions/bridge_ink_prob_8000_8256.tif \
  --export-training-manifest predictions/training_regions_manifest.json
```

Exact PR #2877 PHerc0841 benchmark (60,213 points across all three segments):

```bash
python scripts/run_pr2877_exact_benchmark.py --self-check
python scripts/run_pr2877_exact_benchmark.py \
  --reader-models argus-v3 --stock-foliation-step 4.0 --depth-offsets=0 \
  --out eval/pr2877_pherc0841_exact.json --out-md eval/pr2877_pherc0841_exact.md
```

Clean-holdout benchmark and showcase renders:

```bash
python colab_jobs/run_p3_prize_showcase_4scroll.py --mode clean-eval \
  --reader-models argus-v3 --depth-offsets=-2,0,2 --global-grid \
  --foliation-step 4.0 --foliation-axes auto --normal-nms-radius 1.5 \
  --clean-scrolls PHerc0139_w047_clean,PHerc1447_w058_w060_clean,PHerc0841

python colab_jobs/run_p3_prize_showcase_4scroll.py --mode showcase \
  --reader-models argus-v3 --depth-offsets=-2,0,2 --global-grid --targets all
```

Pure 3D `StosNet` z-ROI inference (`(z1 - z0) * voxel_um <= 2500`):

```bash
python -m recto_stos.infer_3d_crop \
  --volume /path/to/scroll_masked.zarr \
  --checkpoint checkpoints/student.pt \
  --z-roi 8000 8256 --voxel-um 9.362 \
  --out predictions/ink_prob_8000_8256.tif
```

All runners accept `--dry-run` and `--mock-smoke` for a CPU-only check.

## Layout

```
src/recto_stos/
  crop_recto_bridge.py   umbilicus frame, sheet field, Poisson foliation, leaf reading, normal NMS, reserved-zone guard
  bridge_distill_3d.py   multi-axis foliation bridge, teacher cube harvest, 3D student distillation, benchmarks
  train_stos_9um.py      StosNet 3D model with spacing-conditioned norms
  infer_3d_crop.py        <= 2.5 mm z-ROI inference, tiling, OME-Zarr / BigTIFF writers
  streaming_volume_io.py  bounded-RAM 3D Hann streaming accumulator, BigTIFF & multiscale OME-Zarr writers
  eval_benchmark.py       band-max AUC and bleed metrics
colab_jobs/              Colab runners for the bridge, the showcase/benchmark and distillation
scripts/                 standalone exact PR #2877 PHerc0841 60,213-point evaluator
eval/                    saved exact PR #2877 PHerc0841 benchmark output JSON
configs/umbilicus/       precomputed umbilicus files for the four public eval volumes
tests/                   CPU unit tests
```

## Limitations

- At 8.6-9.4 um a carbon ink layer spans only one or two voxels, so contrast is much weaker than at 2.4 um.
- Tightly curved inner wraps (PHerc0841 seg 022814) and compressed wraps with no air gap are the main failure cases; the normal NMS can pick the wrong sheet where two sheets touch.
- The readers carry whatever biases their training labels have; the audit above only removes direct overlap.
- AUC on sparse labels is a proxy. The prize is judged on readable text in a thin recto slab.

## License

MIT, see [LICENSE](LICENSE).
