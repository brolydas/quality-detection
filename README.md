# Fiber Quality Lab

**A working, fitted computer-vision demonstration for a proposed banana-fiber quality project.**

The repository includes two fitted anomaly models, an offline frozen deep encoder, a complete derived research dataset, test predictions, a web demo, command-line tools, and a detailed report. No GPU or API key is needed for inference. Setup needs Python packages; runtime inference needs no internet.

**What is demonstrated:** normal/anomalous surface inspection on plant-based **wood** and **carpet textile** images from MVTec AD. **What remains to be developed:** validated quality grading of raw banana fibers. Wood is a plant-based texture proxy, not a substitute for raw banana fiber. Carpet composition is not assumed to be plant-based.

Prepared for **Monu Prakash Nagar · 24118066**.

## Measured results

These are measurements from this implementation, not numbers copied from a paper. Image AUROC measures ranking and must not be described as accuracy. Thresholds were fixed using normal calibration images before evaluating test labels.

| Domain | Training / calibration / test images | Image AUROC | Accuracy | F1 | Test normal false alarms | Pixel IoU |
|---|---:|---:|---:|---:|---:|---:|
| Wood | 197 / 50 / 79 | 99.47% | 96.20% | 97.56% | 3/19 = 15.79% | 18.34% |
| Carpet | 224 / 56 / 117 | 95.79% | 89.74% | 93.02% | 3/28 = 10.71% | 19.79% |

Wood detected 60/60 anomalous test images. Carpet detected 80/89. Heatmaps are coarse: high image AUROC does not imply precise defect segmentation. A nominal 5% calibration false-alarm target did **not** produce 5% empirical test false alarms. See the report for small-sample and distribution-shift limitations.

![Held-out wood evaluation](reports/wood/evaluation.png)

## Run the professor demo

Python 3.12 is recommended. Tested with CPU PyTorch 2.15.0 and torchvision 0.29.2 on Linux. Create and activate a virtual environment first.

```bash
git clone https://github.com/brolydas/quality-detection.git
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

Open **http://127.0.0.1:8000**. Click the provided held-out examples. Upload an image or capture one camera frame. The UI reports anomaly distance, threshold, heatmap, and JSON export. Selecting banana fiber labels the result **exploratory / unvalidated**, with no quality grade.

The repository includes the 11.25 MB frozen encoder and 25 checksummed dataset shards. Bootstrap verifies and unpacks them. It does not retrain or download the original 1.24 GB archives. The normal-reference model files are about 1.6 MB each.

## Architecture

```mermaid
flowchart TD
    A[Camera or dataset image] --> B[RGB and 224px resize]
    B --> C[Frozen ResNet18 patch embeddings]
    C --> D[Normal reference memory]
    D --> E[Anomaly map and image distance]
    E --> F[Independent calibration threshold]
    F --> G[Web result and human review]
```

The encoder uses pretrained ResNet18 layer2/layer3 features. Training learns normalization and a 4,096-patch normal reference bank after a seeded 96-dimensional projection. Nearest-reference distances form a smoothed 224px heatmap. The largest heatmap value is the image score. Calibration uses independent normal images. This is **PatchCore-inspired**, with random memory sampling; it does not reproduce published PatchCore or its benchmark results.

## Reproduce fitting and evaluation

The bundled images are the exact 224px PNG inputs used in the recorded experiment. Hashes, original-image hashes, masks, group IDs, and split assignments are in the manifests.

```bash
python scripts/bootstrap.py
python -m fiber_quality.cli train --manifest data/wood_manifest.csv --output outputs/refit-wood
python -m fiber_quality.cli evaluate --manifest data/wood_manifest.csv --model outputs/refit-wood --output outputs/refit-wood-eval
python -m fiber_quality.cli train --manifest data/carpet_manifest.csv --output outputs/refit-carpet
python -m fiber_quality.cli evaluate --manifest data/carpet_manifest.csv --model outputs/refit-carpet --output outputs/refit-carpet-eval
python -m pytest -q
```

To rebuild the derived dataset from source archives:

```bash
python -m fiber_quality.cli prepare --category wood
python -m fiber_quality.cli prepare --category carpet
```

Preparation downloads checksum-pinned archives from a public Hugging Face mirror, validates them, extracts safely, resizes all images and masks, and recreates the seeded manifests. The historical publisher mydrive links returned 404 during this work. Publisher attribution and the original MVTec license still apply to the mirror and derived dataset.

## Predict from the terminal

```bash
python -m fiber_quality.cli predict --image data/processed/wood/test/hole/000.png --model models/wood --material wood --output outputs/wood-example
python -m fiber_quality.cli predict --image your-banana-fiber.jpg --model models/wood --material banana --exploratory --output outputs/banana-exploration
```

The second command produces an exploratory distance and heatmap; it does not establish banana-fiber quality. A domain declaration is provided by the operator. Basic exposure/detail checks cannot reliably detect unknown material automatically.

## Adapt to real banana fibers

1. Define quality with a textile expert: visible contamination, discoloration, damage, bundle uniformity; keep tensile strength, moisture and chemical properties as separate measured targets.
2. Collect independent physical specimens across batches, suppliers, extraction settings and imaging days. Photograph with a scale, fixed camera, diffuse light, and a uniform background.
3. Give every view/crop/frame of the same specimen the same `group_id`. Label accepted normal samples with `0` and visible anomalies with `1`. Record physical measurements separately.
4. Import the images, fit a banana-domain normal memory, and evaluate completely held-out specimens. Obtain at least 19 independent normal calibration specimens for the default quantile; substantially more are recommended.
5. Validate grades and operating thresholds against expert labels and physical tests before asserting a banana quality result.

Example input CSV:

```csv
path,group_id,label,split
photos/b001_view1.jpg,batch01_specimen001,0,train
photos/b002_view1.jpg,batch01_specimen002,0,calibration
photos/b003_view1.jpg,batch02_specimen003,1,test
```

The three-row example illustrates the schema only; it is too small to train/calibrate. All splits must be supplied, or none; automatic grouping requires at least 30 normal specimen groups and reserves anomalous specimens for testing. Use at least 100 normal independent specimens as a practical pilot target.

```bash
python -m fiber_quality.cli import-custom --csv banana_labels.csv --domain banana --output data/banana_manifest.csv
python -m fiber_quality.cli train --manifest data/banana_manifest.csv --output models/banana
python -m fiber_quality.cli evaluate --manifest data/banana_manifest.csv --model models/banana --output outputs/banana-eval
python -m fiber_quality.cli predict --image new-banana.jpg --model models/banana --material banana
```

The web UI intentionally exposes only the two measured proxy models. Custom banana models run through the CLI until a banana validation study is completed. Binary anomaly fitting is implemented; supervised A/B/C grade learning is a future extension requiring a defined grade rubric and real labels.

## Video and isolated-fiber monitoring

```bash
python -m pip install -e ".[camera]"
python scripts/monitor_video.py --source clip.mp4 --model models/wood --material wood --output outputs/video.csv
```

Source `0` selects a local camera. The script logs raw frame anomaly scores and causal MA-DEMA smoothing. It never controls an extraction machine. The uploaded lotus study inspired the separate monitoring component; its numerical filter settings are not assumed optimal for banana fibers. `visible_geometry` offers experimental foreground area and projected span estimates for isolated fibers on a uniform background; physical units require `pixels_per_mm` calibration.

## Dataset discovery tools requested

[Scrapling](https://github.com/D4Vinci/Scrapling) powers the optional public-page link discovery script:

```bash
python -m pip install -e ".[scrape]"
python scripts/discover_sources.py --url https://www.mvtec.com/research-teaching/datasets/mvtec-ad
```

Discovery never assigns quality labels or silently adds scraped images to training. Source availability, license, specimen IDs, label meaning, and file hashes require review.

[Reverse API Engineer](https://github.com/kalil0321/reverse-api-engineer) was reviewed. Its browser/HAR-to-client workflow is useful if a future authorized dataset portal lacks a documented download API. It is **not required or executed** here: the sources already provide public files/APIs. No hidden endpoints, login captures, or generated API clients are needed for this experiment. See [data acquisition notes](docs/DATA_ACQUISITION.md).

## Repository map

| Path | Purpose |
|---|---|
| `fiber_quality/model.py` | Encoder, feature fitting, calibrated scoring and scope checks |
| `fiber_quality/data.py` | Checksummed acquisition, preprocessing, custom import and leakage checks |
| `fiber_quality/pipeline.py` | Fit, evaluation, bootstrap confidence interval, figures and CSV evidence |
| `fiber_quality/api.py`, `static/` | Local web UI and FastAPI endpoints |
| `fiber_quality/signals.py` | Experimental segmentation and causal signal smoothing |
| `models/` | Frozen encoder, fitted banks, metadata and model card |
| `data/packs/`, `data/*_manifest.csv` | Complete derived dataset, masks and experiment splits |
| `reports/wood/`, `reports/carpet/` | Metrics, all test predictions and evaluation figures |
| `docs/REPORT.md` | Detailed methods, evidence, limitations and banana development plan |
| `docs/DEMO_SCRIPT.md` | Professor presentation walkthrough and questions |
| `tests/` | Leakage, invalid-input, domain, artifact and calibration checks |

## License and permitted claims

Existing repository MIT license applies to original project code. **MVTec images, masks and derived dataset shards use CC BY-NC-SA 4.0**, with non-commercial restriction, attribution and share-alike obligations. Fitted normal-memory banks encode the dataset; treat them conservatively under the same non-commercial/share-alike research terms. The frozen encoder derives from torchvision pretrained weights; see `models/MODEL_CARD.md` and `THIRD_PARTY_NOTICES.md`. This is a research demonstration, not a production inspection certificate.
