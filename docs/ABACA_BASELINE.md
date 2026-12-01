# Abaca v28: measured baseline results

Trained on the supplied AbacaFinalVLatest v28 YOLOv8 export on 1 December 2026. This fitted model classifies the whole image into one of eight abaca grades. It does not predict bounding boxes.

| Measure | Held-out result |
|---|---:|
| Accuracy | 98.1283% |
| Macro-F1 | 0.9810 |
| Correct images | 367/374 |
| Training / validation / test images | 9,594 / 426 / 374 |
| Selected Linear SVM C | 0.001 |
| Median feature + scoring latency | 3.71 ms/image |

![Confusion matrix](../reports/abaca/baseline/confusion_matrix.png)

The descriptor combines spatial LAB/HSV histograms and HOG texture. StandardScaler is fitted on training data only. Three completed regularisation values are compared using validation macro-F1; the selected setting is refitted on training data only before test evaluation. A fourth C=1 trial was stopped after more than five CPU minutes without completing. No pretrained model or download was required.

| Grade | Precision | Recall | F1 | Test images |
|---|---:|---:|---:|---:|
| Abaca Grade - EF | 1.000 | 1.000 | 1.000 | 50 |
| Abaca Grade - G | 0.959 | 0.940 | 0.949 | 50 |
| Abaca Grade - H | 1.000 | 1.000 | 1.000 | 50 |
| Abaca Grade - I | 1.000 | 0.918 | 0.957 | 49 |
| Abaca Grade - JK | 0.943 | 1.000 | 0.971 | 50 |
| Abaca Grade - M1 | 1.000 | 1.000 | 1.000 | 50 |
| Abaca Grade - S2 | 0.980 | 1.000 | 0.990 | 50 |
| Abaca Grade - S3 | 0.962 | 1.000 | 0.980 | 25 |

All 374 saved-checkpoint predictions were reproduced from image files. Numeric weights are in `models/abaca_baseline/model.npz`; predictions, metrics, example JSON and a dataset audit summary are in `reports/abaca/baseline/`. The model returns a decision margin, not a calibrated probability.

The export audit found no exact decoded-pixel or filename-family overlaps. Independent specimen and acquisition-batch IDs are unavailable, and near duplicates or colour/background shortcuts have not been ruled out. These scores describe this exported test split and do not establish generalisation to new factories, lighting, cameras or banana fibres. Latency excludes image loading and capture; it is not a measured camera frame rate.

## Run the fitted model

Install the project and its baseline extra (`python -m pip install -e ".[baseline]"`). Then:

```bash
python -m fiber_quality.abaca_baseline predict --weights models/abaca_baseline/model.npz --image your_abaca.jpg
python -m fiber_quality.cli serve
```

Open `http://127.0.0.1:8000/abaca` and select the offline whole-image classifier. The YOLO option requires a separate detector checkpoint.

To reproduce fitting:

```bash
python -m fiber_quality.abaca_baseline train --data data/abaca/data.yaml --output outputs/abaca/baseline-v28
python scripts/summarize_abaca_baseline.py
```

## YOLO status

YOLO training has not run. This runtime has a CPU-only PyTorch build, Ultralytics is absent, and network access blocked package installation. The existing YOLO/Colab pipeline remains available. Classification accuracy above must not be presented as detector mAP or as the dataset creator's published model result.

Dataset attribution: Team 12 Design Project Abaca (2025), *AbacaFinalVLatest*, version 28, Roboflow Universe, CC BY 4.0. https://universe.roboflow.com/team-12-design-project-abaca/abacafinalvlatest/dataset/28. Dataset images are not republished in this update.
