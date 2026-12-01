# Abaca grade detection

**1 December update:** the supplied export has been audited and an offline whole-image grade classifier has been fitted. It scored 98.13% accuracy and 0.9810 macro-F1 on 374 test images. [Measured baseline report and checkpoint instructions](ABACA_BASELINE.md). The YOLO detector experiment below remains pending; classification accuracy is not mAP.

## Dataset verified on 30 November 2026

Source: [AbacaFinalVLatest](https://universe.roboflow.com/team-12-design-project-abaca/abacafinalvlatest), Team 12 Design Project Abaca, 2025. License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This integration adapts the dataset to local YOLO training; dataset authors do not endorse this project. Images and weights have not been downloaded or redistributed in this change.

| Item | Source page observation |
|---|---|
| Task | Object detection, with a grade label per annotated region |
| Original project images | 3,998 |
| Selected export | Version 28, generated 4 May 2025 |
| Export images | 10,394 including augmentation |
| Train / validation / test | 9,594 / 426 / 374 |
| Classes | Abaca Grade - EF, G, H, I, JK, M1, S2, S3 |
| Preprocessing | Auto-orient; fit within 320 × 320 |
| Existing train augmentation | Three outputs/example; horizontal/vertical flip; crop up to 10%; hue ±2°; exposure ±2% |

The original project count and augmented version count describe different stages. They are not 10,394 independent fibre specimens. The selected version's counts must be checked against the actual downloaded export by the audit command. Preserve the class order from `data.yaml`; never assume that the display order defines numeric class IDs.

## Present status and results

| Evidence | mAP@50 | Precision | Recall | Interpretation |
|---|---:|---:|---:|---|
| Creator's overview, default model `abacafinalvlatest/23` selected | 99.5% | 98.6% | 99.4% | Displayed publisher metrics; split/protocol not independently checked |
| This repository's YOLO11n run on v28 | Pending | Pending | Pending | No dataset export, trained weights or test run available yet |

The public Example 1 model demo returned an error (Oops something went wrong) during inspection. Dataset export opened a login/create-account dialog. These prevent a measured end-to-end result in this session. The creator's v23 model and our proposed v28 training are different experiments. No numeric accuracy forecast is supported without a run. mAP is not image classification accuracy.

## Run training

Use Python 3.11 or 3.12. From the repository root:

```bash
python -m pip install -e '.[abaca]'
# Set ROBOFLOW_API_KEY in your local environment; do not commit the value.
python -m fiber_quality.abaca download --version 28 --output data/abaca
python -m fiber_quality.abaca audit --data data/abaca/data.yaml --output outputs/abaca/audit
python -m fiber_quality.abaca train --data data/abaca/data.yaml --epochs 100 --batch 16 --device 0 --output outputs/abaca/run01
```

Alternatively, sign in to Roboflow, export version 28 as YOLOv8, extract the ZIP to `data/abaca`, then run audit and train. `--device cpu` works without CUDA but can take substantially longer. Use the notebook for a user-selected Colab GPU. Roboflow usage limits and Colab GPU availability depend on the account. No paid resources are started automatically.

Training uses YOLO11n pretrained detection weights, 320-pixel input, seed 42, maximum 100 epochs and validation early stopping patience 20. The v28 training set already contains augmentations, so extra colour changes, flips and mosaic are disabled. Colour is likely useful for visual grading; this is a design assumption to verify with ablation studies. Test data are used only after selecting the best validation checkpoint. Save separate run directories for comparisons.

The audit requires all eight labels in each split, valid normalized YOLO boxes, explicit annotation files (empty files represent background), distinct split directories and no decoded-pixel or inferred filename-family overlap between splits. It writes image and label hashes. These are safeguards, not proof of specimen independence. Before publication, inspect near duplicates and split by specimen, capture session and batch. If an audit fails, inspect `audit.json` and repair provenance/splits; do not suppress it just to obtain a high score.

## Expected outputs after a successful run

| Output | Contents |
|---|---|
| `outputs/abaca/run01/dataset/audit.json` | Counts, hashes, annotation checks and split warnings |
| `outputs/abaca/run01/train/weights/best.pt` | Selected eight-grade checkpoint |
| `outputs/abaca/run01/train/results.csv` | Epoch loss and validation curves |
| `outputs/abaca/run01/test/metrics.json` | Measured test mAP@50, mAP@50–95, precision, recall, per-class AP and timing |
| `outputs/abaca/run01/test/evaluation/` | Confusion matrix, PR curves and prediction/label plots from Ultralytics |
| `outputs/abaca/predict/prediction.jpg` | Input photograph with grade-labelled boxes |
| `outputs/abaca/predict/prediction.json` | Detection labels, confidence, box coordinates and inference latency |
| `outputs/abaca/predict/frames.jsonl` | One record per processed camera/video frame |

Exact plotting filenames can vary with Ultralytics. The metrics file stores its version and weights hash. Timing is machine dependent; `speed_ms` reports validation stage timing, not camera-to-display throughput.

Image prediction:

```bash
python -m fiber_quality.abaca predict --weights outputs/abaca/run01/train/weights/best.pt --source your_abaca.jpg
python -m fiber_quality.abaca predict --weights outputs/abaca/run01/train/weights/best.pt --source your_video.mp4 --frames 300
# --source 0 selects a local camera.
```

An illustrative detection has this structure; **the values below are examples, not model results**:

```json
{
  "material": "abaca",
  "detections": [{"grade": "Abaca Grade - S2", "confidence": 0.92, "xyxy_px": [35, 20, 290, 300]}],
  "decision": "detected",
  "physical_properties": null,
  "banana_validated": false
}
```

The detector may return multiple grade-labelled regions, or `no_detection` with an empty list. It does not force a whole-frame grade or convert grade names into an unsupported quality ranking. A low-confidence/empty detection should be reviewed by an operator, not treated as rejected material. Confidence is not a calibrated probability or a measure of tensile quality.

## Local web demonstration

Set `ABACA_WEIGHTS` to your trained `best.pt` path, or copy the trusted checkpoint to `models/abaca/best.pt`. Start `python -m fiber_quality.cli serve`, then open `http://127.0.0.1:8000/abaca`. This page calls the existing `/api/analyze` endpoint with `task=abaca`. Upload inference stays local. The server caches the model; restart it when changing checkpoints. Camera/video inference is available through the command above and writes the latest overlay plus frame logs. No physical camera throughput has been tested.

## Parameters and interpretation

| Parameter | Approach | Interpretation |
|---|---|---|
| Grade | Supervised YOLO11n detector | One of the dataset's eight abaca labels |
| Region position and extent | Predicted axis-aligned box | Pixel coordinates of a region; not individual fibre diameter |
| Confidence | Detector score with 0.50 display threshold | Threshold chosen for demonstration; tune on validation data |
| Colour and texture | Learned image features | Likely visual cues; no calibrated lustre or explicit chemical measurement |
| Latency | Wall-clock prediction timer | Hardware, preprocessing and warm-up dependent |
| Width, alignment, visible span | Existing separate fibre-measurement branch | Requires suitable close-up ROI/segmentation; physical units need calibration |
| Tensile strength, fineness, moisture, composition | Not labelled by this dataset | Require paired laboratory measurements/sensors |

Abaca is a relevant natural-fibre demonstration for the banana-fibre project. Success on these images alone does not establish banana-grade performance, laboratory-property accuracy or readiness for factory monitoring. Collect labelled banana specimens and an independently held-out camera/batch set for that next stage.

## Reproducibility and references

Run `python -m unittest discover -s tests -p test_abaca.py -v` for the synthetic safeguards. These tests check malformed boxes, labels, leakage, absent checkpoints, empty detections and invalid thresholds. They do not measure ML performance. The optional dependencies use compatible version ranges; retain `pip freeze`, run arguments, dataset audit and checkpoint hash with each trained run.

- Team 12 Design Project Abaca (2025). *AbacaFinalVLatest Dataset*. Roboflow Universe. Source URL above; accessed 30 November 2026. CC BY 4.0.
- Ultralytics. [Training](https://docs.ultralytics.com/modes/train/) and [validation](https://docs.ultralytics.com/modes/val/) documentation. Accessed 30 November 2026. Ultralytics software/weights have their own licensing requirements; this repository's code license does not replace them.
