# Model card: jute and fibre version 2

## Geometry monitoring

Deterministic image analysis, no fitted quality labels. Foreground segmentation uses grayscale Otsu or Otsu on RGB distance from estimated border background. Small components/holes are cleaned; optional convex hull provides an explicit bundle envelope. PCA gives projected span/orientation/alignment, skeleton plus distance transform gives apparent widths, and a skeleton graph gives approximate visible centerline diameter. Edge censoring and overlap are reported. Width is not tex fineness, an individual anatomical diameter or a tensile measurement.

## Natural-material identification

Frozen ImageNet ResNet18 through layers 2/3, distributed as the existing 11.25 MB TorchScript encoder. Five 224px crops are taken after a maximum 768px-side normalization. Per-patch channel mean/std produce 768 dimensions per crop; crop mean/std produce a 1,536-dimensional image descriptor. A train-only StandardScaler and multinomial logistic regression are fitted. Validation selects C from 0.01, 0.1, 1; the tie chooses 0.01. No backbone fine-tuning.

Data: actual Abaca, Cotton, Hessian, Linen, Silk and Wool images. Fit/validation/test 540/180/180 with contiguous source-index block boundaries. Test accuracy 0.85 and macro-F1 0.8119; cotton recall is only 0.10. This is not a specimen-independent validation. Softmax scores are not calibrated probabilities and cannot reliably reject every unknown material. No quality grade is output.

`models/materials/model.npz` contains numeric scaler coefficients and linear weights; loading disables NumPy pickles and verifies SHA-256. Encoder hash is also verified. TorchScript is a compatibility export; the tested runtime deprecates this path, so future board work should evaluate newer supported exports and numerical parity.

## Jute property regression

Published Mendeley workbook with 414 records, no paired images. Four measured fibre inputs: root content %, defect %, bundle strength g/tex, fineness tex. Two targets: yarn tenacity cN/tex and elongation %. Fit/validation/test is 248/83/83, seed 42. Validation compares mean baseline, standardized Ridge alpha 10, standardized RBF-SVR (C=30, gamma=0.2, epsilon=0.05), and Random Forest (300 trees, min_samples_leaf=2, max_features=1.0).

Selection minimizes mean validation MAE divided by training-target standard deviations. Selected Random Forest remains fitted on the training rows only. Test R² is 0.9351/0.9105 and MAE 0.2041 cN/tex / 0.1342 percentage points. These are row-held-out estimates; missing specimen/batch IDs limit independence claims.

90% validation-residual half-widths are 0.3775 cN/tex and 0.2380 percentage points. The same set selected the model, so intervals are exploratory and have no formal conformal coverage guarantee. Empirical test interval coverage is 85.54% and 86.75%. The API flags inputs outside the fitted training ranges and rejects nonphysical values. Images cannot supply these laboratory inputs automatically.

The bundled `model.joblib` is a trusted serialized sklearn artifact. Only load this verified local file; never accept uploaded pickles. scikit-learn 1.8.0 is pinned for compatibility. Metadata retains artifact/data hashes, feature order, units and training ranges.

## Scope and licenses

The current interface exposes actual fibres, natural materials and jute measured-property models. It does not claim a trained raw-jute image defect classifier, commercial TD/W grades, camera-based tensile strength or chemically authenticated composition. Generic group-safe anomaly fitting remains available for a future expert-labeled fibre dataset.

Original code: existing MIT license. Material images/derived features: source CC BY-SA 4.0; microscopy CC BY 4.0; jute workbook CC BY 4.0; jute reference image licenses recorded separately. torchvision software is BSD-3-Clause; underlying pretrained-image rights are separate from its software license.
