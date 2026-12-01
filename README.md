# Jute & Fibre Analysis Lab

## Abaca grade dataset pipeline

Added support for the requested **AbacaFinalVLatest** dataset: eight supervised grade labels, YOLO11n training, held-out test evaluation, image/video/camera inference and a local upload page at `/abaca`.

**Measured offline baseline (1 December 2026):** trained on the supplied v28 export; **367/374 correct (98.13% accuracy), macro-F1 0.9810**. The fitted whole-image classifier is included in `models/abaca_baseline/`. All 374 saved-checkpoint predictions were reproduced. [Results, limitations and run commands](docs/ABACA_BASELINE.md).

YOLO detector training remains pending because package installation is blocked in the execution environment. Its mAP is unmeasured. The creator's displayed 99.5% mAP@50 is an external reference for a different model. Our baseline predicts one grade per photograph and does not localise regions; independent batch/camera and banana-fibre validation remain pending.

Start with [abaca setup and expected outputs](docs/ABACA.md) or the [Colab notebook](notebooks/abaca_training.ipynb). Existing fitted jute/material models do not predict these abaca grades.


**Real jute/fibre monitoring, natural-material identification, and measured-property ML.**

This version focuses on actual fibres and their materials. The former wood/carpet demonstration is retained only in Git history. The current application has three working paths:

1. **Fibre monitoring:** segment real jute/bast-fibre images, measure visible geometry, show overlays, and smooth camera/video measurement signals.
2. **Material identification:** identify Abaca, Cotton, Hessian, Linen, Silk and Wool using a fitted image classifier. Hessian is a source material label associated with jute cloth, not a chemical composition certificate.
3. **Jute property prediction:** use four physically measured fibre parameters to predict yarn tenacity and elongation with a trained Random Forest.

Prepared for **Monu Prakash Nagar · 24118066**. Detailed parameter definitions, units, model choices and limitations: [report](docs/REPORT.md).

## Measured results

| Task | Actual data and test | Measured result |
|---|---|---|
| Natural-material identification | 900 real fabric images; 180 held-out image indices | 85.00% accuracy; macro-F1 0.8119 |
| Hessian identification | 30 held-out Hessian images within that dataset | 30/30 identified; not external jute validation |
| Jute yarn tenacity | 414 published jute records; 83 held-out rows | R² 0.9351; MAE 0.2041 cN/tex |
| Jute yarn elongation | Same 83 held-out rows | R² 0.9105; MAE 0.1342 percentage points |
| Calibrated jute image | Real CSIRO SEM; 15 µm scale bar | Visible envelope span 70.87 µm; median envelope width 28.47 µm |

The material classifier confuses **27/30 held-out cotton images with silk**. Physical specimen IDs are unavailable, so its evaluation is within-source image-block testing, not independent-cloth validation. The calibrated jute dimensions describe a cropped bundle envelope, not total staple length or individual-fibre diameter. No image-based commercial jute grade or raw-fibre defect classifier is claimed.

![Material evaluation](reports/materials/evaluation.png)

## Run the application

Use Python 3.12. Inference needs no internet or API key after setup. The repository includes the frozen encoder, fitted models, complete derived data shards and the original small jute workbook.

```bash
git clone --depth 1 https://github.com/brolydas/quality-detection.git
cd quality-detection
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell instead:
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python scripts/bootstrap.py
python -m fiber_quality.cli serve
```

Open **http://127.0.0.1:8000**. Try the calibrated CSIRO jute example, longitudinal bast-fibre microscopy, a held-out Hessian material image and a held-out jute property record. Camera mode supports single-frame inspection and a sequential live measurement loop. Camera hardware was not available for validation.

## Parameters considered for fibre analysis

| Parameter | Implemented approach | Units / interpretation |
|---|---|---|
| Foreground area / occupancy | Color-background distance or grayscale Otsu; morphology | px² and %, or µm² with scale; projected visible area |
| Visible span / centerline extent | PCA projection; skeleton graph geodesic | px or µm; edge-censored if the fibre leaves the ROI |
| Apparent width distribution | Skeleton plus Euclidean distance transform | Median/P10/P90 in px or µm; mask/bundle proxy |
| Width uniformity | Width coefficient of variation | %; depends on segmentation and geometry target |
| Alignment / orientation | PCA eigenvalues and major axis | Index [0,1] and degrees; visible arrangement only |
| Structural detail | Canny edges, components, skeleton branch fraction | Diagnostic pixel features; not labeled defect categories |
| Color / texture | Mean brightness, CIELAB mean, intensity standard deviation | Camera-dependent appearance; not calibrated lustre or reflectance |
| Signal stability | Causal moving average followed by DEMA | Raw/smoothed area and width; smoothing introduces lag |
| Root content, defects, bundle strength, fineness | Operator-supplied physical measurements | Four inputs to the trained jute property model |

The report explicitly identifies which parameters are measured from images, which need scale calibration, and which require physical tests. Camera occupancy cannot substitute for standardized root content/defect percentages, tex fineness or tested bundle strength.

## Terminal examples

```bash
python -m fiber_quality.cli fibres --image data/processed/references/jute_sem.jpg --mode bright --roi 0,0,1200,620 --microns-per-pixel 0.058823529411764705 --bundle-envelope --output outputs/jute-sem
python -m fiber_quality.cli material --image data/processed/materials/Hessian/Hessian_120.jpg
python -m fiber_quality.cli jute --root 10 --defect 1.5 --strength 19 --fineness 3.2
```

The jute SEM source contains a 255-pixel bar labelled 15 µm. The preset excludes the annotation area from analysis. Do not reuse that calibration for another camera/image scale. Bast-fibre examples without a verified scale remain in pixels.

## Reproduce the models and checks

```bash
python scripts/bootstrap.py
python -m fiber_quality.cli train-materials
python -m fiber_quality.cli train-jute
python -m pytest -q
python scripts/test_api_integration.py
python scripts/validate_fibre_models.py
python scripts/build_report.py
```

Re-fitting overwrites the corresponding local fitted model and results. Source data hashes and split assignments are retained in CSV manifests. scikit-learn is pinned to 1.8.0 for the bundled trusted Random Forest artifact. Do not load untrusted uploaded joblib/pickle models.

**Material model:** frozen ResNet18 layer2/layer3 patch features; five 224px crops; pooled 1,536-dimensional descriptor; standardized multinomial logistic regression. C is selected on validation data only. Data are reduced to a maximum 768px side for the compact demonstration, while raw fibre measurements use native ROI detail up to the analysis cap.

**Jute model:** compare mean baseline, Ridge, RBF-SVR and Random Forest on validation data; select by mean standardized MAE of two targets. Selected Random Forest: 300 trees, minimum leaf size 2, seed 42. Fit/validation/test = 248/83/83. Predicted residual intervals are exploratory because the same validation set selected the model.

## Video monitoring

```bash
python -m pip install -e ".[camera]"
python scripts/monitor_video.py --source your-extraction-video.mp4 --mode bright --output outputs/fibre-signals.csv
# --source 0 selects a local camera
```

The monitor logs raw/smoothed area and apparent width, occupancy, orientation, source timestamps and processing latency. It does not actuate machinery. Filter defaults are demonstration settings, not proven optimal jute extraction settings.

[Included jute replay](reports/fibres/jute_monitor_replay.mp4) uses the real CSIRO image with injected lighting/position changes. It is explicitly labelled **software replay, not extraction footage**. Playback at 10 FPS is not a measured capture-throughput claim.

## Actual datasets and provenance

- **900 natural-material images:** Jhamz/BiodegradableFabricsDataset, revision b28a6a69fe406ef65dd74ff8841f994f10784aa3. Six material classes. CC BY-SA 4.0. Original bytes were verified against source LFS hashes before derivation.
- **96 real bast-fibre micrographs:** Waudby, Thompson and Evans, Zenodo 3384962. Longitudinal and cross-section views of a blind hemp/nettle/flax fibre collection. CC BY 4.0. Species/quality labels were not inferred from blind file numbers.
- **Jute reference images:** CSIRO jute SEM, CC BY 3.0; Fahad Faisal raw-jute bundle photograph, CC BY-SA 3.0. Geometry/reference use only; no quality labels.
- **414 jute property records:** nagesh kumart, DOI 10.17632/sckhb4fk2s.1, CC BY 4.0. Original XLSX retained in `data/sources/`.

See [data card](data/DATA_CARD.md), [model card](models/MODEL_CARD.md), [acquisition notes](docs/DATA_ACQUISITION.md) and [third-party notices](THIRD_PARTY_NOTICES.md). Original code retains the repository MIT license; dataset-specific licenses apply to their files.

## Adaptation to raw jute quality labels

The current raw-fibre branch measures geometry and appearance. It has not learned specific root/defect categories from jute images. To develop that branch, collect accepted/defective jute specimens with expert labels and retain specimen/batch IDs. Use the generic group-safe importer and normal-reference fitting, or develop supervised detection/segmentation after annotations exist.

```bash
python -m fiber_quality.cli import-custom --csv expert_jute_labels.csv --domain jute --output data/jute_manifest.csv
python -m fiber_quality.cli train-anomaly --manifest data/jute_manifest.csv --output models/jute_anomaly
```

The lotus paper informs the monitoring structure: image acquisition, ROI segmentation, geometric signal extraction and causal smoothing. It does not supply a transferable trained jute quality model. Commercial grade validation, calibrated lustre, tensile testing and actual target-board/camera throughput remain separate validation tasks.

