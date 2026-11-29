# Model card

## Intended use

Professor demonstration of an operational image-anomaly pipeline using two fitted proxy domains. The wood model illustrates a plant-based surface; carpet illustrates textile defect inspection. No banana or lotus fiber examples were available for fitting, calibration or testing.

## Architecture and training

Frozen torchvision ResNet18 ImageNet-1K V1, through layers 2 and 3. Per-layer 3x3 average pooling, bilinear alignment at 28x28, concatenated 384-dimensional patch vectors. Train-only mean and standard deviation (floor 0.05), fixed Gaussian projection to 96 dimensions, uniform random 4,096-vector reference bank (seed 42). This is nearest-neighbor density modeling, not supervised grade classification or CNN fine-tuning.

`encoder.ts` is an exported TorchScript encoder with no classification head/layer4. `encoder.json` records hash, tensor shapes and exact eager/export parity. TorchScript remains a supported compatibility path in the tested runtime but is deprecated upstream; a future embedded deployment should consider `torch.export`/ExecuTorch or an independently validated ONNX conversion. No ARM/NPU inference was tested.

Each `model.npz` stores four numeric arrays: center, scale, projection and bank. Loading disables NumPy pickles and checks SHA-256 against metadata. Only load the bundled trusted TorchScript artifact; its checksum protects integrity, not the trustworthiness of arbitrary external code.

## Decision rule

Nearest-bank Euclidean patch distances are resized and Gaussian-smoothed (sigma 4). Image score is heatmap maximum. Image decision threshold is the finite-sample upper conformal normal-calibration quantile at alpha=0.05. Calibration group maxima are used if several images share a physical group. Marginal normal coverage needs exchangeability of calibration and inference groups; it does not guarantee the observed test false-alarm rate or cover shifted materials.

Pixel threshold is the 99.5th percentile of all normal-calibration heatmap pixels. It is diagnostic and has no independent pixel-coverage guarantee. A heatmap is not an object bounding box or a reliable individual-fiber segmentation. The UI highlights a heuristic review band from 0.9x to 1.1x the image threshold, which is not calibrated uncertainty.

## Evaluation

See `reports/*/metrics.json` and `predictions.csv` for exact measured evidence, confusion matrices, latency and manifest hashes. AUROC and accuracy are different. Some anomalies are missed; some normal surfaces trigger false alarms. Scores are distances, not confidence percentages.

## Scope safeguards

The operator must declare material. A different declared material requires explicit exploratory mode and returns `decision=unvalidated`, `grade=null`, `banana_validated=false`. Small, near-uniform and mostly clipped images are also unvalidated. These capture checks cannot detect all out-of-domain inputs. A user who misdeclares material can receive a misleading in-domain result.

## Edge deployment

Frozen encoder 11.25 MB; each bank about 1.6 MB compressed (1.57 MB bank values before container overhead; bank contains 4096x96 float32 entries). Main tensors: image 1x3x224x224 and patch features 1x28x28x384. Query chunks cap distance-matrix memory at about 32 MiB per 2048x4096 float32 chunk. The fresh desktop inference process measured peak RSS 424.82 MiB; target-board memory, power and thermal behavior still require measurement. Current CPU timing excludes upload and model-loading time.

## Licenses

Original code retains the repository MIT license. Data and derived reference memory banks should be treated under MVTec CC BY-NC-SA 4.0. The encoder derives from torchvision's publicly distributed ResNet18 ImageNet weights. torchvision software is BSD-3-Clause; that software license does not itself establish rights to all underlying ImageNet training images. Review intended deployment rights separately for commercial use.
