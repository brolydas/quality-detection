# Professor demonstration: real jute and fibres

## 1. Show the calibrated jute image

Open Fibre monitoring and click "Jute fibre - CSIRO SEM". Explain the source image, its visible 15 µm scale bar and the ROI that removes the annotation area. The app segments an explicitly selected convex bundle envelope. Show projected visible span (~70.87 µm), median envelope width (~28.47 µm), width variation, orientation and occupancy.

"These are visible envelope measurements. The fibre crosses the image boundary, so the visible span is not full staple length. The bundle width is not an individual anatomical diameter or tex fineness."

## 2. Show actual longitudinal fibres

Click a bast-fibre microscopy example. Explain Otsu color-background separation, component cleaning, skeletons, distance-transform widths and PCA alignment. The source is a blind hemp/nettle/flax collection; no species or quality labels have been invented. Without a verified scale, results stay in pixels. Cross-section pictures are shown as reference views, not interpreted as longitudinal fibre lengths.

## 3. Connect to the lotus paper

Play `reports/fibres/jute_monitor_replay.mp4`. The video explicitly says it is a software replay of the real CSIRO image, not recorded extraction footage. Explain the camera/video pathway, segmentation and causal MA-DEMA filtering. Show raw/smoothed area in `monitoring.png` and the CSV. The artificial replay's variation reduction is not an industrial performance claim.

A real local camera can be opened from the app. The live loop waits for each server result and plots raw/smoothed geometry. Camera calibration, hardware timing and extraction dynamics still need actual experiments.

## 4. Show material recognition

Choose Material identification and the held-out Hessian example. Explain that this is a real natural-fabric label, not loose-fibre quality. The frozen ResNet18 descriptor plus fitted linear classifier achieved 85% accuracy across six held-out material classes. Hessian was identified for 30/30 test images, but the model confused 27/30 cotton images with silk. Show the full confusion matrix; keep this limitation visible.

## 5. Show jute physical-property ML

Choose Jute properties and load a held-out record. The four inputs are measured root content, defects, bundle strength and fineness. A Random Forest predicts yarn tenacity and elongation. It was selected against Ridge, RBF-SVR and a mean baseline using validation rows only. Held-out R² is 0.9351 for tenacity and 0.9105 for elongation.

"These inputs require the stated physical measurement methods. I do not substitute pixel area for root/defect percentages, or apparent width for tex fineness. There is no paired image-to-strength training in this dataset."

## Questions

**What was trained?** A material-label linear classifier on frozen ResNet features, and a jute property Random Forest. Geometry and smoothing are deterministic algorithms. CNN weights were not fine-tuned.

**What parameters are considered?** Visible span, foreground/envelope area, apparent width median/P10/P90/CV, orientation, alignment, occupancy, edge density, connected components, branch fraction, brightness, CIELAB mean, texture variation and signal stability. Physical jute parameters are a distinct measured-input branch.

**Can it grade raw jute TD/W?** No validated grade is claimed. That needs an accepted rubric, physical inputs, expert-labeled real specimens and independent batch testing. The delivered pipeline makes these next experiments concrete.

**Does it run in real time?** Camera/video input and causal logging are implemented. Desktop analysis times and a labelled replay are measured. No target-board or live extraction throughput is claimed until tested.
