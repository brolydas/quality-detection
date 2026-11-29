# Five-minute professor demonstration

## 0:00 - State the scope

"My project goal is banana-fiber quality assessment. This demonstration implements the full visual anomaly pipeline on a public plant-based texture and textile benchmark. I fitted wood and carpet models. I have not yet validated banana grades."

## 0:40 - Show a real input

Start the local web app. Choose wood, click the `good` example, and explain the result. If this normal example triggers an anomaly, use it to explain the measured false-alarm rate; do not hide it. Then click `hole` or `scratch`. Show the input, fixed-scale heatmap, raw score and independently calibrated image threshold.

"The model learns reference features from normal training surfaces. A local patch far from that reference memory raises an anomaly distance. The score is not a probability."

## 1:40 - Show evidence

Open `reports/wood/metrics.json` and `predictions.csv`. Wood image AUROC is 0.9947; accuracy is 0.9620. At the fixed threshold there are 60 true positives, zero false negatives, 16 true negatives and three false positives. The test normal false-alarm rate is therefore 15.79%, even though calibration targeted 5% under exchangeability assumptions.

Carpet image AUROC is 0.9579. At its fixed threshold: 80 true positives, nine false negatives, 25 true negatives and three false positives. Show per-defect failures for thread and metal contamination. Heatmaps have only about 18-20% pixel IoU; localization is coarse.

## 2:40 - Connect to the lotus paper

"The lotus study measures visible geometry and stabilizes a time series with image processing and filtering. It does not supply the trained grade model we need. My project keeps geometric monitoring and signal smoothing separate from learned anomaly detection. The filter defaults are not transferred as proven banana settings."

## 3:20 - Demonstrate honest domain handling

Upload an available banana-fiber photograph if one has been collected with permission. Select banana fiber. The app labels it `Exploratory / no grade`. If no real banana image is available, explain this guard without substituting a fruit image or a synthetic fiber photo.

"A pretrained encoder transfers generic features. The normal reference memory and operating threshold must be fitted and tested on banana specimens."

## 4:00 - Present the banana validation plan

Describe controlled imaging, expert labels, specimen-level splits and a held-out batch. Separate visible contamination/uniformity targets from tensile strength and moisture. Explain that physical properties need physical measurements as labels, or additional sensors.

## Likely questions

**Did you train the CNN?** No. ImageNet ResNet18 features are frozen. I fitted normalization, a projected normal reference memory and calibration thresholds. This is a legitimate fitted anomaly model, not supervised fine-tuning.

**Why wood?** It is a public plant-based texture with labeled anomalies and test masks. It proves the computational workflow. Raw banana fibers have a different geometry and image distribution.

**Why not claim A/B/C grades?** No agreed banana grade rubric or labeled banana specimens were provided. Converting distance to grades would invent ground truth.

**Can it run on a Raspberry Pi?** The exported encoder and CPU inference are ready for a board experiment, but Pi latency, memory, power and sustained performance have not been measured. Desktop timings cannot be used as board guarantees.

**Why use a normal-only model?** Accepted fibers may be easier to collect than a complete catalog of defects. The model detects visual departures, but it still needs representative normal specimens and a defect-rich held-out validation study.

**Can an image measure strength?** A visible proxy may correlate with strength, but a credible strength model needs paired mechanical test labels and independent validation.
