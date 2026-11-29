# Jute, Fibre and Material Analysis
## Vision-based monitoring, material identification and measured-property machine learning

Prepared for **Monu Prakash Nagar**, roll number **24118066**. Date: **29 November 2026**.
Repository: https://github.com/brolydas/quality-detection

## 1. Project objective and delivered scope

The project now operates on actual jute reference images, real bast-fibre microscopy, natural-fabric material images and published jute fibre-property records. It replaces the earlier wood/carpet example in the current application and dataset distribution. The original banana-fibre research objective remains a later adaptation target, but current evidence and examples concern fibres and their materials.

Three working paths are implemented. First, the vision path segments visible fibres or an explicitly selected bundle envelope and measures geometry and appearance. Second, a trained image model identifies six natural-fabric material labels, including Hessian. Third, a trained physical-property model predicts jute yarn tenacity and elongation from four measured fibre inputs. Camera/video measurement and causal signal smoothing connect the vision path to the style of monitoring used in the supplied lotus study.

These paths answer different questions. A visible span is not total staple length when a fibre extends outside the image. Apparent width is not tex fineness. A material label is not a quality grade. A regression using measured bundle strength does not demonstrate image-based strength prediction. The application preserves those distinctions in its outputs and operator instructions.

## 2. Pipeline architecture

![Three evidence paths](../reports/pipeline.png)

The same dashboard presents the outputs, but it does not silently join unpaired datasets. The fibre images and jute-property workbook were collected by different sources and are not paired observations. The physical inputs must be measured separately. This prevents a camera-based occupancy percentage from being passed to a laboratory model as a root-content measurement.

The source repository includes fitted checkpoints, original/processed hashes, complete derived image data, the original small workbook, training/evaluation code, a web UI, camera/video logging, a labelled replay and tests. All reported performance values below were produced by this implementation. Numbers from referenced papers are not reused as this project's accuracy.

## 3. Relation to lotus monitoring and jute quality research

The supplied lotus study combines a controlled camera/ROI setup, thresholding and edge-based feature extraction with time-series stabilization. It motivates an acquisition-to-geometry-to-filter workflow. Its data-availability statement offers data on request; it does not supply the trained jute grade model needed for this project [1]. The current implementation adopts that monitoring structure while making its own segmentation, parameter and validation choices.

ICAR's discussion of jute grading identifies bundle strength, defects, root content, colour and fineness as relevant factors and describes separate testing instruments for several factors [2]. This supports a combined vision-and-physical-measurement design rather than a claim that one image measures every property. Published raw-jute CNN defect work is relevant future context, but its paper results are not evidence for the delivered model and no reusable raw-jute defect checkpoint/data was established from that source [3].

The current work therefore provides measured fibre geometry, a material-label classifier and a measured-input jute regression model. It does not assign validated commercial TD/W grades or claim a trained image classifier for specific raw-jute defects.

## 4. Actual datasets used

| Dataset | Actual contents | Role and license |
|---|---|---|
| BiodegradableFabricsDataset | 900 images: Abaca, Cotton, Hessian, Linen, Silk, Wool | Supervised material identification; CC BY-SA 4.0 |
| Waudby blind bast-fibre collection | 47 longitudinal and 49 cross-section microscopy views | Geometry/reference analysis; CC BY 4.0 |
| CSIRO jute fibre SEM | One real 1200x732 micrograph with a visible 15 µm bar | Calibrated visible envelope example; CC BY 3.0 |
| Raw jute of Faridpur | One real piled-bundle photograph | Challenging-background reference; CC BY-SA 3.0 |
| Published jute property workbook | 414 complete numeric records, four inputs and two outputs | Jute yarn-property regression; CC BY 4.0 |

The material images are from the author's Hugging Face dataset, pinned to revision b28a6a69fe406ef65dd74ff8841f994f10784aa3 [4]. Each embedded source JPEG from the public Parquet conversion was checked against the original LFS SHA-256 value. The compact release applies two documented resizing/JPEG stages, ending at a maximum 768-pixel side. Both source and released-image hashes are retained.

The microscopy source is a blind collection of hemp, nettle and flax views [5]. Blind file numbers do not establish species or quality labels; no such labels were invented. TIFFs were converted to lossless RGB PNG at native dimensions. Cross-section views are available as reference material; longitudinal span/width formulas must not be interpreted as a complete anatomical section analysis.

The original jute property XLSX is retained and parsed directly [8]. Excel rows 2-415 contain 414 complete numeric records. Blank formatted rows are ignored. All full rows and four-input tuples are unique. Physical specimen and batch IDs were not supplied; the publication's laboratory provenance was not independently re-audited by this project.

## 5. Fibre-analysis parameters considered

The following table states what the current vision branch computes, how it is computed, and its scientific meaning. The complete JSON output includes method, ROI, analysis size, resizing factor, calibration and warnings.

| Parameter | Approach used | Units and interpretation |
|---|---|---|
| Foreground area | Otsu segmentation plus component/hole cleaning | px²; visible projected area, or convex-envelope area when selected |
| Foreground occupancy | Foreground pixels divided by ROI pixels | %; not mass, extraction yield or root percentage |
| Projected visible span | Range along foreground PCA major axis | px or µm; cropped when the fibre leaves the ROI |
| Projected transverse span | Range along PCA minor axis | px or µm; overall mask/bundle extent |
| Visible centerline extent | Skeleton graph approximate geodesic diameter | px or µm; a mask-centerline descriptor, not full staple length |
| Apparent width median | Twice distance-transform radius at valid skeleton pixels | px or µm; silhouette/bundle proxy |
| Apparent width P10/P90 | Width distribution quantiles | px or µm; sensitive to overlaps and segmentation |
| Width coefficient of variation | 100 x width standard deviation / mean | %; mask/envelope uniformity, not independently tested fibre fineness |
| Dominant orientation | PCA major-axis angle | Degrees modulo 180; global foreground direction |
| Shape anisotropy/alignment index | (largest eigenvalue - smallest) / eigenvalue sum | [0,1]; global shape elongation, not a local fibre-angle distribution |
| Connected components | Foreground region labeling | Count; segmentation fragments, not certified strand count |
| Branch fraction | Skeleton pixels with three or more neighbors | Diagnostic fraction; may indicate overlap or texture artifacts |
| Edge density | Canny edge pixel fraction | %; image structural detail, not labeled defect incidence |
| Brightness and CIELAB mean | Foreground intensity/RGB-derived Lab statistics | Camera-dependent appearance, not calibrated reflectance or lustre |
| Texture variation | Foreground intensity standard deviation | Appearance proxy; not chemical composition |
| Temporal stability | Raw versus causal MA-DEMA area/width signals | Pixel-unit time series; smoothing has lag and possible overshoot |

Important physical parameters are considered separately. Bundle strength is a mechanical-test value in g/tex. Fineness in tex is linear density, which requires mass/length measurement. Root content and defect percentages need the specified testing/annotation basis, not a substitution from image occupancy. Moisture, chemical composition and commercial grades are not measured by the present camera code.

## 6. Image segmentation and geometry approach

Input images are EXIF-oriented and converted to RGB. An optional ROI is specified in original pixels. Analysis preserves ROI detail up to a maximum side of 1600 pixels; the video logger and browser live mode use 640 pixels to reduce processing cost. Measurements are rescaled to the original ROI pixel coordinate system before optional physical-unit conversion.

Three segmentation choices are available. Automatic mode estimates a representative border-background colour and thresholds RGB distance from that colour with Otsu. Bright mode thresholds grayscale for bright foreground on a dark background; dark mode reverses that test. Small isolated components and small holes are cleaned, followed by a one-pixel morphological closing. These are classical image algorithms rather than trained segmentation masks.

For dense or internally textured bundles, an explicit convex bundle-envelope option fills the convex hull of the segmented foreground. It is useful for the CSIRO jute reference, whose SEM surface grooves would otherwise fragment a strand mask. This deliberately fills internal gaps and changes the meaning of area/width. The output labels the geometry target and reports a warning; it does not call the result an individual-fibre diameter.

PCA gives a global projected span and orientation. Skeletonization and a Euclidean distance transform give local apparent mask widths. Skeleton branch junctions and a border margin are excluded from width sampling. The largest skeleton component is represented as a weighted 8-neighbor graph for an approximate visible geodesic extent. Thick endcaps, branches, disconnected components and cropping can make this descriptor differ substantially from the projected visible span.

No pixelwise ground-truth masks were supplied for these fibres. Consequently, the report does not claim fibre segmentation IoU, anatomical diameter accuracy or a validated defect-detection rate. Known-shape software tests check arithmetic, scale conversion, invalid calibration and censoring behavior.

## 7. Scale calibration and the real jute example

The original CSIRO image [6] contains a white rectangular scale bar labelled 15 µm. Its rectangular component spans 255 original pixels, giving 15/255 = 0.05882353 µm per original pixel. The analysis ROI [0,0,1200,620] removes the scale bar/text from segmentation. The scale label and detected bar rectangle were visually checked against the original source.

The same calibration cannot be reused after a camera-distance, objective, crop-resampling or image-scale change without the correct transformation. Uncalibrated bast-fibre examples remain in pixels. Camera operation should retain a calibration identifier and optical configuration in a subsequent laboratory study.

| CSIRO jute measurement | Measured output | Interpretation |
|---|---:|---|
| Projected visible envelope span | 70.87 µm | Image-edge-censored visible extent, not total fibre length |
| Median apparent envelope width | 28.47 µm | Convex bundle-envelope width, not individual anatomical diameter |
| Envelope occupancy | 77.02% | Includes hull-filled internal gaps |
| Envelope width CV | 0.99% | Uniformity of the selected envelope only |
| Commercial quality grade | None | No validated image grade rubric |

![Actual jute and bast-fibre analysis](../reports/fibres/analysis_examples.png)

The raw-bundle field photograph [7] is intentionally retained as a difficult-background reference. It depicts piled bundles with clutter, overlap and perspective. An isolated-fibre segmentation preset is not assumed valid for that scene, and no test-quality label was assigned to the photograph.

## 8. Real-time monitoring and filtering

The web application supports a local camera preview, single-frame capture and a sequential live-analysis loop. Each request completes before another image is analyzed, preventing an unbounded queue of old frames. The video CLI similarly accepts a local camera or a recorded clip and logs source timestamps, raw area/width, smoothed area/width, occupancy, orientation, latency and warnings.

The smoothing path follows a causal moving average followed by two exponential stages. For a window average m(t), the first exponential estimate is e1(t) = alpha*m(t) + (1-alpha)*e1(t-1); the second is e2(t) = alpha*e1(t) + (1-alpha)*e2(t-1). The DEMA output is 2*e1(t) - e2(t). Filter initialization uses the first measurement, and a missing width is not inserted as zero.

The monitor defaults to a window of 11 and alpha 0.15; the labelled replay below uses window 7 and alpha 0.25. These are demonstration choices. They are not transferred as proven optimal values from the lotus paper. A wider window or smaller alpha can reduce visible fluctuations while increasing response delay; DEMA can overshoot. A real extraction study must quantify both smoothing and event response.

No camera hardware or actual extraction machine was available for validation. The project produces no motor/actuator commands. Camera compatibility, scale stability, capture latency, sustained throughput and defect-event behavior require a real setup.

## 9. Labelled replay experiment

A 60-frame demonstration replay was generated from the actual CSIRO jute image with explicitly injected lighting, noise and small vertical-position changes. The video visibly states that it is a software replay, not extraction footage. Its purpose is to make the implemented monitoring path reviewable, not to manufacture evidence of an extraction experiment.

Using the released envelope segmentation and after omitting the first ten warm-up frames, raw area standard deviation was 578.27 px² and smoothed deviation was 236.06 px²: a 59.18% reduction for this constructed replay. Median analysis time was 163.45 ms for the 600-pixel replay input in the measurement run. The file is encoded for 10 FPS playback; that playback rate is not measured processing/capture throughput.

![Raw and smoothed jute replay signal](../reports/fibres/monitoring.png)

These results are not directly comparable with the lotus paper's noise-reduction percentage because the inputs, signal definition, perturbations, filters and experimental conditions differ. Actual camera/extraction video and synchronized physical reference measurements are needed for a scientific monitoring comparison.

## 10. Trained material-identification model

The model identifies source material labels Abaca, Cotton, Hessian, Linen, Silk and Wool. These are actual material images [4], not a carpet or wood proxy. A Hessian prediction is interpreted as the dataset's fabric label; it does not prove chemically pure jute, identify loose-fibre species under all optics, or assign a quality grade.

The feature encoder is frozen torchvision ImageNet ResNet18 through layer2/layer3 [9]. Its spatial features are aligned into 384 channels. Five 224x224 crops cover four corners and the center of each maximum-768px image. Each crop produces patch-channel mean and standard deviation (768 values). Mean and standard deviation across the five crop descriptors give a 1,536-dimensional image descriptor.

A training-only StandardScaler and multinomial Logistic Regression are fitted. Validation compares C values 0.01, 0.1 and 1.0, all with max_iter 1500, balanced class weights and seed 42. The validation macro-F1 tied at 0.9306, so the first/smallest C, 0.01, was selected. The encoder is not fine-tuned, and no test labels select parameters.

Per class, source indices 0-89 are fit images, 90-119 validation and 120-149 test: total 540/180/180. Ten-image contiguous acquisition blocks do not cross splits. Physical specimen IDs were not available; repeated images can still depict the same cloth. This is therefore an image-block holdout within one source, not independent-cloth or external validation.

## 11. Material results and failure analysis

| Material | Test images | Correct | Recall |
|---|---:|---:|---:|
| Abaca | 30 | 30 | 1.00 |
| Cotton | 30 | 3 | 0.10 |
| Hessian | 30 | 30 | 1.00 |
| Linen | 30 | 30 | 1.00 |
| Silk | 30 | 30 | 1.00 |
| Wool | 30 | 30 | 1.00 |

Overall test accuracy and balanced accuracy are 0.8500; macro-F1 is 0.8119. Twenty-seven of thirty test cotton images were predicted as silk. The full confusion matrix and every held-out prediction are included. This weakness is retained rather than changing the test split or tuning against it after observing the failure.

![Material classifier confusion matrix](../reports/materials/evaluation.png)

Softmax outputs are uncalibrated class scores. The UI recommends review for small maximum scores or small top-two margins, but this heuristic does not reject every unknown material. High in-source Hessian recall cannot establish raw-jute quality accuracy or chemical-composition authentication.

## 12. Published jute-property data and targets

The workbook [8] contains the following variables. Image and physical-property records are not paired.

| Variable | Unit | Role |
|---|---|---|
| Root content | % under the source testing method | Measured model input |
| Defects | % under the source testing method | Measured model input |
| Bundle strength | g/tex | Measured model input |
| Fineness | tex | Measured model input; mass per length |
| Yarn tenacity | cN/tex | Prediction target |
| Yarn elongation | % | Prediction target |

The 414 complete records are split using seed 42 into 248 fit, 83 validation and 83 test rows. No exact input-tuple duplication occurs. There are no batch/specimen identifiers, so correlated production groups cannot be excluded. This limitation prevents a claim of prospective mill or independent-batch validity.

Training ranges and units are recorded in checkpoint metadata. The inference code rejects nonfinite/negative inputs, impossible percentage ranges and zero strength/fineness, and flags values outside the observed fit ranges. The source's percentage measurement basis should be retained in a laboratory replication; it should not be replaced with camera occupancy or highlighted-pixel ratios.

## 13. Regression models and selection approach

Four models are compared using the validation set only. The mean baseline tests whether learned models improve over a constant. Standardized Ridge provides a linear baseline. Standardized RBF-SVR tests a nonlinear smooth relation. A multi-output Random Forest captures nonlinear parameter interactions without requiring image input.

| Model | Settings used | Selection/evaluation role |
|---|---|---|
| Mean baseline | Training mean of each target | Baseline, no feature relation |
| Ridge | StandardScaler, alpha 10 | Linear comparison |
| RBF-SVR | StandardScaler; C 30, gamma 0.2, epsilon 0.05; one regressor per target | Nonlinear comparison |
| Random Forest | 300 trees; minimum leaf size 2; max_features 1.0; seed 42 | Selected measured-property predictor |

Selection minimizes the mean of validation MAE divided by each target's training standard deviation. This avoids allowing the numerically larger target to dominate solely because of units. The selected forest remains fitted on the 248 training rows; validation rows are not merged back into its fit.

No metaheuristic optimization is claimed. The work uses a reproducible comparison of ordinary models rather than copying a referenced paper's reported optimized result. The serialized forest is hash-verified and loaded only from the bundled trusted local checkpoint. scikit-learn 1.8.0 is pinned for artifact compatibility.

## 14. Measured jute-property results

| Held-out target | R² | MAE | RMSE |
|---|---:|---:|---:|
| Yarn tenacity | 0.9351 | 0.2041 cN/tex | 0.2756 cN/tex |
| Yarn elongation | 0.9105 | 0.1342 percentage points | 0.2035 percentage points |

R² is a regression statistic, not a classification accuracy percentage. These numbers are from the 83 untouched test rows. They apply to the source's conditions and variable definitions; there is no evidence that they transfer to every cultivar, extraction treatment or spinning setup.

![Jute property prediction against measurements](../reports/jute_properties/evaluation.png)

Exploratory intervals use validation absolute residuals with nominal 90% quantile half-widths of 0.3775 cN/tex and 0.2380 percentage points. The same validation set selected the model, so these intervals do not have a formal conformal coverage guarantee. Actual test interval coverage was 85.54% for tenacity and 86.75% for elongation. No uncertainty claim is hidden behind a nominal label.

For example, measured inputs root 10%, defect 1.5%, bundle strength 19 g/tex and fineness 3.2 tex produce approximately 10.02 cN/tex predicted yarn tenacity and 8.51% elongation. Those four inputs must come from their specified physical measurements; this example is not a camera inference.

## 15. What the present system can and cannot infer

The delivered vision system can produce interpretable visible geometry under a suitable ROI/background and a verified scale. The material classifier can produce a source-label prediction for a fabric close-up. The physical model can predict two jute yarn properties from four measured inputs. Those are concrete, working examples relevant to fibre processing and materials.

The system has not learned specific raw-jute defect classes from annotated loose-fibre images. It has not validated commercial grades, mass/linear-density fineness from images, calibrated lustre, tensile strength from pixels, moisture, cellulose content or impurity mass. Branching or connected-component counts are diagnostic segmentation features; they are not automatically biological defects or strand counts.

The next supervised image-quality study should define accepted/defective jute specimens with an expert, annotate defects/masks where appropriate, preserve physical sample IDs and retain a later batch as an untouched test set. The generic importer/anomaly fitter is included for that purpose. A banana-fibre adaptation needs the same target-specific collection and validation process.

## 16. Runtime, hardware and operator workflow

The application has three tabs: Fibre monitoring, Material identification and Jute properties. The first displays segmentation, centerlines, calibrated/pixel-only geometry and a live raw/smoothed area plot. The second displays material class scores and a review flag. The third accepts measured physical values and displays yarn-property predictions with explanatory scope.

Uploads are processed in memory. Input size, decoder validity, ROI and calibration are checked. The browser camera requires a secure context such as localhost/HTTPS. The live loop waits for each completed analysis; a fixed high FPS or extraction-control deadline is not promised.

The 11.25 MB frozen encoder and numeric/forest checkpoints run on a desktop CPU. A warm-run profile measured median material inference of 116.83 ms and p95 171.86 ms; native 1200x620 jute envelope analysis had a median of 915.59 ms. Peak process RSS during this combined profile was 604.35 MiB. Native-resolution geometry is slower than the 600-pixel replay, particularly for complex skeleton graphs and bundle envelopes. Hardware timing excludes camera and network unless explicitly stated. No Raspberry Pi/Jetson/NPU, camera hardware or thermal/power benchmark was performed. Export/runtime optimization should retain feature and score parity before making any embedded performance claim.

## 17. Verification and reproducibility

Twenty-two software tests passed in the implementation environment. Tests cover known-width geometry, calibrated versus pixel-only output, image-boundary censoring, empty frames, invalid scale/ROI, model/data hashes, acquisition-block boundaries, input extrapolation, generic group leakage and API invalid inputs. Integration checks use the real jute image, a held-out Hessian image, a blind longitudinal fibre and the physical-property model.

The checkpoint-only validation script checks all 900 material and 96 microscopy image hashes and reproduces the fitted models' recorded held-out metrics without fitting again. Manifests are written with explicit LF line endings, and Git attributes preserve their bytes. The earlier checksum issue in version 1 is therefore guarded by direct model/manifest identity tests.

The README contains setup, reproduction and monitoring commands. The complete derived dataset is bundled in checksummed shards; bootstrap does not require downloading the raw 737 MB material archive. Original source downloads and preparation steps are separately documented. The source workbook is included directly.

The browser UI's JavaScript syntax and API behavior were checked. The available host blocked automated browser launch; no successful visual browser/camera test is claimed. Docker and actual camera/embedded hardware remain untested. The report's PDF was rendered and visually inspected.

## 18. Research development plan

| Next stage | Required evidence | Purpose |
|---|---|---|
| Controlled fibre capture | Fixed optics, background, exposure, scale and specimen ID | Repeatable image measurements |
| Manual geometry reference | Expert masks and measured visible dimensions | Segmentation and measurement error estimates |
| Raw-jute defect labels | Independent accepted/defective specimens and annotations | Train a real jute image-quality model |
| Paired physical tests | Matched images and standardized physical measurements | Investigate image-to-property relations without inventing labels |
| Independent-batch validation | Later supplier/day/batch held out until final testing | Estimate deployment behavior |
| Embedded monitoring trial | Measured capture delay, sustained throughput, RAM, thermal and power | Assess a real extraction-monitoring setup |

The current delivery is a working, reproducible fibre/material laboratory demonstration. Its evidence supports measured image geometry, a limited material-label classifier and a measured-input jute-property regression. Further claims depend on the corresponding paired data and physical validation.

## 19. References and attribution

[1] Vinh-Phuc Mai et al. "Vision-based real-time monitoring and signal stabilization for automated lotus fiber extraction process." Smart Agricultural Technology 13 (2026), 101922. User-supplied PDF. https://doi.org/10.1016/j.atech.2026.101922

[2] Nageshkumar T, Biplab Saha and Gunasindhu Sardar. "Digital instruments for precise grading of jute fibre." Indian Farming 74(2), 2024, pp. 32-34. https://epubs.icar.org.in/index.php/IndFarm/article/view/138565

[3] "Defects identification in raw jute fibre using convolutional neural network models." Journal of the Textile Institute, 2023. Methodological context only; its reported performance is not reproduced here. https://doi.org/10.1080/00405000.2023.2199489

[4] J. G. Gutierrez and J. F. Villaverde. Biodegradable Fabrics Dataset and "Classification and Identification of Natural Biodegradable Fabrics using Convolutional Neural Network," ELTICOM 2025. Source dataset: https://huggingface.co/datasets/Jhamz/BiodegradableFabricsDataset . DOI: 10.1109/ELTICOM67568.2025.11335994. CC BY-SA 4.0.

[5] Denis B. Waudby, Gillian B. Thompson and Adrian A. Evans. Fibre Identification Blind Test dataset, 2019. https://doi.org/10.5281/zenodo.3384962 . CC BY 4.0.

[6] CSIRO. "CSIRO ScienceImage 8271 Jute fibre.jpg", 2008. https://commons.wikimedia.org/wiki/File:CSIRO_ScienceImage_8271_Jute_fibre.jpg . CC BY 3.0. Derived crops, overlays and replay indicate their modifications; no endorsement is implied.

[7] Fahad Faisal. "SilkRoad BD..Raw jute of Faridpur.JPG", 2012. https://commons.wikimedia.org/wiki/File:SilkRoad_BD..Raw_jute_of_Faridpur.JPG . CC BY-SA 3.0.

[8] kumart, nagesh. "Algorithms code (Nine models of swarm intelligence alogirthms-svr) and dataset", Mendeley Data V1, 2026. https://doi.org/10.17632/sckhb4fk2s.1 . CC BY 4.0. Only the original numeric data are used; no supplied algorithm code is executed.

[9] torchvision ResNet18 documentation and pretrained ImageNet-1K V1 weights. https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html . He et al., "Deep Residual Learning for Image Recognition," CVPR 2016, https://arxiv.org/abs/1512.03385 .

Original project code retains the existing MIT license. Dataset-specific licenses apply to their images, workbook and derived artifacts. Attribution, transformations and applicable share-alike terms are recorded in the data card and third-party notices. The torchvision software license does not itself establish rights to every underlying ImageNet training image.
