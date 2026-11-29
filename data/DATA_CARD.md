# Dataset card

## Identity and provenance

- Publisher: MVTec Software GmbH; Bergmann, Fauser, Sattlegger and Steger, CVPR 2019.
- Canonical source: https://www.mvtec.com/research-teaching/datasets/mvtec-ad
- Download mirror: https://huggingface.co/datasets/XavierZXY/MvT-tar/tree/dc1c313de9de1be8e41fe6818dc43caac8601efa
- Categories used: wood (plant-based texture) and carpet (textile; composition not assumed).
- License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International, https://creativecommons.org/licenses/by-nc-sa/4.0/
- Original files are checksum-pinned in `fiber_quality/data.py`. `PROVENANCE.json` in the unpacked category records all modifications.
- Derived dataset: 723 RGB images resized to 224x224 with bilinear interpolation; test masks resized with nearest-neighbor interpolation. No generated images, no synthetic defects, no banana or lotus images.

## Counts

| Category | Train normal | Calibration normal | Test normal | Test anomaly | Total images |
|---|---:|---:|---:|---:|---:|
| wood | 197 | 50 | 19 | 60 | 326 |
| carpet | 224 | 56 | 28 | 89 | 397 |

All publisher training images are normal. We reserve 20% of that training set for calibration with NumPy seed 42. The publisher test set remains unchanged. Masks never enter encoder fitting, normalization, bank sampling, projection or threshold selection.

## Labels and split semantics

`label=0` means the publisher's defect-free `good` folder. `label=1` means a publisher anomaly folder. This does not mean high/low banana fiber quality. `defect` retains the original folder name for evaluation breakdowns; the model does not classify defect type.

The CSV records paths, domain, split, labels, original SHA-256, processed SHA-256, mask path and image-source group ID. The validator rejects group or exact-content overlap across splits. MVTec does not supply physical specimen identities here; image-level groups cannot establish specimen independence. Bootstrap confidence intervals therefore describe image resampling only.

## Distribution and reconstruction

`packs.json` lists 25 independent checksummed tar.gz shards containing all derived images, masks and provenance. `python scripts/bootstrap.py` reconstructs `data/processed/`. For original high-resolution data, run `prepare` and retain source attribution. Raw archives are not stored in Git.

The lower resolution makes the demo compact, but can erase thin or subtle defects. Scores are only comparable to this experiment when the same preprocessing and model are used. Tiny fibers and real extraction backgrounds need a dedicated banana dataset, higher resolution or tiling, imaging calibration and independent evaluation.

## Restrictions and known limitations

Use for non-commercial research and teaching under the stated license. Preserve attribution and license on redistribution. The small held-out normal subsets limit false-alarm estimates. Natural color, lighting and surface differences can produce false alarms. Dataset images do not measure moisture, tensile strength, cellulose content, chemical treatment effects or raw fiber grade.
