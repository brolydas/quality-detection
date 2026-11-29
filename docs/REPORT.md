# Banana Fiber Quality Detection
## Working proxy-model demonstration and development pipeline

Prepared for **Monu Prakash Nagar** · Roll number **24118066**

Date: **29 November 2026**. Repository: https://github.com/brolydas/quality-detection

## 1. Executive assessment

A complete, fitted, reproducible visual-anomaly demonstration has been developed using two public proxy domains: plant-based wood texture and carpet textile surfaces. It includes source acquisition, checksums, dataset reconstruction, train/calibration/test manifests, a frozen deep feature encoder, two fitted normal-reference models, held-out evaluation, anomaly heatmaps, a local web interface, a command-line interface and adaptation tools for real banana-fiber specimens.

The wood model achieved image AUROC 0.9947 and accuracy 0.9620 on 79 untouched test images. The carpet model achieved image AUROC 0.9579 and accuracy 0.8974 on 117 test images. These results were measured by the delivered implementation. They are not results reported by the attached papers and are not banana-fiber accuracy estimates.

The remaining research task is to define and validate banana-fiber quality targets using real banana specimens. The present system does not infer commercial grades, tensile strength, moisture content, cellulose content or suitability for a specific textile application. It supports a defensible professor demonstration: the computational pipeline works; the material-specific dataset and validation remain to be completed.

## 2. Problem definition: what does quality mean?

"Fiber quality" can refer to different targets. A visible inspection model may detect contamination, discoloration, severe structural irregularity, damaged bundles or departures from accepted appearance. A geometric measurement system can estimate projected length, apparent width, occupied area or orientation under controlled imaging. A physical-property predictor instead needs paired labels from mechanical or material tests.

These tasks must not share an invented label. A photograph alone does not establish tensile strength or moisture. Converting an anomaly score into A/B/C grades without expert-defined thresholds and labeled specimens would turn an arbitrary distance into an unsupported quality claim.

| Proposed output | Delivered status | Evidence required for banana use |
|---|---|---|
| Binary visual anomaly | Implemented and measured on wood/carpet | Normal banana references and held-out expert-labeled specimens |
| Coarse unusual-region heatmap | Implemented and evaluated | Banana masks and localization evaluation |
| Isolated-fiber foreground geometry | Experimental helper | Imaging scale, segmentation checks and measurement validation |
| Time-series smoothing | Implemented helper | Measured lag/noise trade-off on extraction video |
| A/B/C banana grade | Not trained | Agreed rubric, expert labels and independent test batches |
| Strength or moisture prediction | Not trained | Paired physical tests or suitable sensors |

## 3. Relationship to the supplied papers

The supplied lotus article, "Vision-based real-time monitoring and signal stabilization for automated lotus fiber extraction process," describes a controlled optical setup and image processing followed by time-series filtering. Its methods include thresholding, Canny edges and a hybrid moving-average/double-exponential-moving-average filter. It is a useful reference for extraction-process monitoring, not evidence of a downloadable pretrained quality-grading network. The supplied PDF states on page 9 that data are available on request [1].

The supplied "An Innovative Machine Learning (ML) Approach in Fabric Defect Detection and Quality Assurance" describes an SVM-based fabric-inspection study using a company-provided image collection [2]. The supplied "Textile Fabric Defect Detection Using ML and DL" discusses fabric-defect learning and CNN-based inspection [3]. Neither attachment supplied a reusable trained checkpoint or an immediately usable dataset package for this project. Their reported results cannot be transferred to a different material or represented as measurements from this implementation.

The delivered project separates the two ideas: learned appearance-anomaly detection operates on individual images; optional geometry extraction and signal filtering support controlled monitoring. It does not claim to reproduce any attached paper exactly.

## 4. Data-source investigation and selection

The requested Scrapling and Reverse API Engineer repositories were reviewed as acquisition tools. Scrapling is used in the optional source-discovery script to parse links from public pages [7]. Reverse API Engineer's browser/HAR-to-client workflow was reviewed but was not executed: public metadata and file endpoints were sufficient [8]. Neither tool creates trustworthy fiber-quality labels from arbitrary web photos.

MVTec AD was selected because its publisher describes a clear normal-only training protocol, held-out anomalous/normal images and pixel masks [4,5]. Wood supplies a plant-based texture example. Carpet supplies a textile example. Carpet composition is not assumed to be plant-based. Wood is not raw fiber and must not be described as biologically equivalent to banana fiber.

Other candidates were examined but not fitted: the Figshare Fabric Defects Object Detection Dataset, FabriD, cotton-related search results and banana fruit-quality datasets. Fruit ripeness data were rejected because the target is fiber quality. An accessible, verified public banana-fiber grading dataset was not established during this search; this does not prove that none exists.

Historical MVTec mydrive URLs returned 404. Downloads therefore used a public Hugging Face mirror pinned to commit dc1c313de9de1be8e41fe6818dc43caac8601efa. SHA-256 values were verified against the selected mirror's LFS content metadata. That proves identity to the chosen mirror version, not a publisher-signed chain of custody.

## 5. Dataset contents, preprocessing and splits

The original wood archive is 498,057,680 bytes; the original carpet archive is 740,285,760 bytes. The download implementation validates complete archive SHA-256 values before extraction. It rejects unsafe archive paths and links. Raw archives are excluded from Git.

Every RGB image is resized to 224x224 with bilinear interpolation. Ground-truth masks use nearest-neighbor interpolation to retain discrete labels. The complete derived dataset contains 723 images, masks and provenance records, distributed in 25 checksummed independent tar.gz shards. Bootstrap reconstructs the exact processed files used for the recorded experiment.

| Domain | Normal fit | Normal calibration | Test normal | Test anomalous | Total |
|---|---:|---:|---:|---:|---:|
| Wood | 197 | 50 | 19 | 60 | 326 |
| Carpet | 224 | 56 | 28 | 89 | 397 |

Twenty percent of each publisher training set is reserved for normal calibration using NumPy seed 42. Publisher test images remain in the test split. No masks or test defect labels enter feature normalization, reference-bank sampling, projection or threshold selection.

The manifests record processed paths, domain, split, binary label, source defect folder, group ID, original SHA-256, processed SHA-256 and mask path. Validation rejects exact-content or group leakage across splits. Publisher images lack the physical specimen identifiers needed to prove independence of all real samples; the supplied group IDs therefore represent image sources, not verified physical specimens. This limitation matters when adapting to multiple views or video frames of banana samples.

## 6. Model architecture and why it fits this demonstration

A normal-only method is practical when accepted material is easier to collect than an exhaustive catalog of defects. The fitted model learns a reference distribution of normal appearance. At inference, image patches that differ from normal reference features receive larger distances.

The encoder is torchvision ResNet18 with ImageNet-1K V1 weights [6,10]. Its parameters stay frozen. Layer2 and layer3 activations provide spatial feature maps at different scales. Each map is locally averaged with a 3x3 window; layer3 is bilinearly resized to the 28x28 layer2 grid. Concatenation produces a 28x28x384 patch-feature tensor per image.

The full image is resized to 224x224 rather than using ImageNet's default center-crop recipe; this preserves coverage of the inspection field. RGB values are scaled to [0,1] and normalized using ImageNet channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225).

For a training patch vector z, normalization uses training-only channel statistics: z_normalized = (z - mean_train) / max(std_train, 0.05). A seeded Gaussian matrix projects 384 dimensions to 96. Uniform random sampling without replacement selects up to 4,096 projected training patches as the reference memory bank.

This is a PatchCore-inspired engineering baseline [9]. It uses a smaller backbone, random memory sampling and a simple maximum score. It does not implement published PatchCore's greedy coreset and reweighted score, and its results must not be advertised as a reproduction of that paper.

## 7. What was actually trained?

The project does not fine-tune CNN weights. Fitting learns the training feature mean, per-channel scale and a material-domain normal reference memory. Independent calibration then selects the operating thresholds. The fixed random projection is seeded and reproducible; it is not learned with class labels.

This distinction is important in a presentation. A frozen pretrained encoder plus a fitted nearest-neighbor reference model is a functioning trained anomaly system. Calling it a banana-trained CNN or claiming supervised grade learning would be inaccurate. Separate memory banks are fitted for wood and carpet because their normal visual distributions differ.

Each numeric `model.npz` contains center, scale, projection and bank arrays, and is about 1.6 MB. Metadata records architecture, seed, dimensions, source manifest hash, artifact hash, training/calibration paths, calibration scores and runtime versions. Loading verifies the numeric checkpoint hash and disables NumPy object pickles.

## 8. Scoring, calibration and interpretation

For each query patch q, its raw anomaly distance is d(q) = min over b in reference_bank of EuclideanNorm(q - b). The 28x28 distance grid is bilinearly upsampled to 224x224 and Gaussian-smoothed with sigma 4. The image score is the maximum value of that smoothed map.

The image decision uses independent normal-calibration scores. With n normal calibration groups, alpha = 0.05 and sorted scores s(1)...s(n), the threshold is the score at rank ceil((n+1)*(1-alpha)). The implementation rejects sample counts for which that rank exceeds n; the default needs at least 19 independent normal calibration groups. Equality with the threshold is classified as normal. Multiple calibration views of one specimen are reduced to the group maximum before selecting the quantile.

A conformal normal-coverage interpretation assumes exchangeable calibration and future normal groups. It is marginal, not a promise that every small test sample will have exactly 5% false alarms. It does not establish coverage on banana fibers, shifted illumination or a changed camera.

A separate pixel threshold is the 99.5th percentile of normal-calibration heatmap pixels. Its highlighted area is diagnostic, not a validated damaged-area percentage. Correlated pixels and coarse features prevent a simple independent-pixel coverage guarantee. The UI's 0.9x-1.1x threshold review band is a heuristic for human review, not a confidence interval or probability.

## 9. Evaluation protocol

All recorded test images were scored after fitting and threshold selection. Evaluation exports every image path, true binary label, source defect category, anomaly score, predicted binary label and latency to CSV. Ground-truth masks are used only after prediction for pixel metrics and figures.

Reported image metrics are AUROC, average precision, accuracy, anomaly precision/recall/F1 and a fixed-threshold confusion matrix. Image AUROC confidence intervals use 1,000 stratified bootstrap resamples with seed 42. They describe resampling of benchmark images, not repeated model-training runs or physical-specimen uncertainty.

Pixel AUROC, pixel average precision and pixel IoU are computed from all 224x224 test pixels with available ground-truth masks plus the all-normal pixels of defect-free images. Good pixel AUROC can coexist with poor IoU when defects occupy a small area and maps are spatially coarse. This is why both metrics are retained.

Latency uses CPU inference after one warm-up. It includes image preprocessing, embedding and memory-bank scoring, but excludes model loading, upload, browser rendering and camera capture. No Raspberry Pi, Jetson, ARM or NPU timing was measured.

## 10. Measured image results

| Metric | Wood | Carpet |
|---|---:|---:|
| Test images | 79 | 117 |
| Image AUROC | 0.9947 | 0.9579 |
| AUROC bootstrap 95% interval | 0.9824-1.0000 | 0.9185-0.9872 |
| Average precision | 0.9984 | 0.9883 |
| Accuracy | 0.9620 | 0.8974 |
| Anomaly precision | 0.9524 | 0.9639 |
| Anomaly recall | 1.0000 | 0.8989 |
| Anomaly F1 | 0.9756 | 0.9302 |
| Image threshold | 21.6604 | 18.7619 |
| Normal test false-alarm rate | 15.79% | 10.71% |
| Median CPU inference | 35.06 ms | 28.49 ms |
| 95th percentile CPU inference | 55.06 ms | 50.85 ms |

These are strong image-ranking results for a small proxy experiment. The operating point still produces unwanted normal alarms. The wood test set contains only 19 normal images; three normal alarms yield 15.79%. Carpet has three normal alarms among 28 normal images. Thresholds were not retuned to conceal this behavior.

| Actual / predicted | Wood normal | Wood anomaly | Carpet normal | Carpet anomaly |
|---|---:|---:|---:|---:|
| Actual normal | 16 | 3 | 25 | 3 |
| Actual anomaly | 0 | 60 | 9 | 80 |

![Wood evaluation](../reports/wood/evaluation.png)

![Carpet evaluation](../reports/carpet/evaluation.png)

## 11. Localization and defect-type findings

| Pixel metric | Wood | Carpet |
|---|---:|---:|
| AUROC | 0.9244 | 0.9863 |
| Average precision | 0.3857 | 0.5059 |
| IoU at fixed calibration pixel threshold | 0.1834 | 0.1979 |

The low IoU values show that heatmaps are unsuitable for precise individual-fiber segmentation without further work. They help illustrate unusual regions and prioritize human inspection. They must not be used to claim that a displayed percentage is the true proportion of damaged material.

Wood detected all test anomalies in the color, combined, hole, liquid and scratch folders. Carpet detection varies by defect: color 19/19, cut 17/17, hole 16/17, metal contamination 13/17 and thread 15/19. The weaker thread/metal results justify higher-resolution or multi-scale investigation before a fine-fiber application.

Example figures select the first source-ordered example of every anomaly folder and two normal examples. Selection is not based on the most attractive predicted heatmap. The delivered CSV contains all successes and failures.

![Wood source-ordered examples](../reports/wood/examples.png)

## 12. Inference application and operator workflow

FastAPI serves a local HTML/JavaScript interface. An operator chooses a fitted model and declares the material, selects an example or uploads an image, then receives the raw anomaly distance, fixed threshold, heatmap, diagnostic highlighted area and optional JSON download. A camera button captures one browser frame on demand; this is not a verified 100 FPS monitoring system.

Uploads are decoded in memory and are not written as user data. The API limits upload size and checks image validity. Small, near-uniform or severely clipped inputs return an unvalidated decision. These checks do not constitute reliable out-of-domain recognition. An operator who declares the wrong material can still obtain a misleading in-domain result.

A declared material different from the fitted model requires exploratory mode. The returned result is `unvalidated`, with `grade=null` and `banana_validated=false`. The interface exposes the two measured proxy models. Custom banana normal-reference models are available through the CLI until a proper banana validation study is performed.

## 13. Controlled geometry and signal monitoring

The experimental `visible_geometry` helper uses Otsu foreground segmentation and simple projected geometry for isolated visible fibers against a uniform background. A scale conversion is accepted only when pixels_per_mm is supplied. Overlapping fibers, nonuniform background, translucency, shadows and morphology can bias area and projected dimensions. These outputs are not calibrated cross-sectional diameter measurements.

A separate video script logs frame anomaly scores and causal hybrid MA-DEMA smoothed values. A moving-average window is followed by two exponential stages; the reported value is twice the first EMA minus the second EMA. The defaults are window 11 and alpha 0.15 for demonstration. They were not optimized on real banana extraction signals and do not reproduce the lotus experiment's chosen parameters.

Smoothing can reduce visible jitter while delaying real changes. It may also overshoot. Any extraction-control study must separately evaluate response lag, defect-event recall and effect on process actions. This project produces no motor, gripper or extraction-machine commands.

## 14. Embedded deployment assessment

The frozen encoder is exported as an 11.25 MB TorchScript artifact containing the used ResNet layers. The export was reloaded and compared with eager inference; recorded maximum absolute feature difference was zero for the export parity input. Each domain reference bank is small enough for an embedded feasibility study, but tensor arithmetic, software libraries and working memory matter more than checkpoint size alone.

Distance computation is chunked to limit the temporary matrix. A 2,048-query by 4,096-reference float32 matrix uses about 32 MiB, apart from feature tensors and framework overhead. The fresh exported-encoder inference benchmark measured a median 34.40 ms, p95 43.83 ms and peak process RSS 424.82 MiB for one wood model after warm-up. The separate eager-evaluation timings remain in the results table. These desktop measurements are not guarantees of board frame rate, memory or power consumption.

A target-board study should measure cold start, peak RSS, sustained frame latency, end-to-end camera delay, temperature, power and accuracy under the actual optics. Maintain preprocessing and score parity when testing quantization, smaller memory banks, lower-dimensional projection or another runtime. TorchScript is a tested compatibility export here; current PyTorch deprecates that path in favor of newer export/deployment systems, so production work should evaluate torch.export/ExecuTorch or a validated ONNX conversion [11]. No such board optimization is claimed as completed.

## 15. Banana-fiber collection and annotation protocol

Start with a textile expert's description of accepted appearance and specific visible failure modes. Record cultivar/source, extraction method, treatment, wet/dry state, batch, imaging date and specimen ID. Keep camera distance, scale, focus, illumination and background fixed for the pilot. A matte dark background can help isolate bright fibers, but the actual choice needs tests on the fibers being collected.

A practical initial study target is at least 100 independent accepted specimens plus a deliberately diverse set of expert-labeled anomalous specimens. This is a pilot design suggestion, not a proven minimum for commercial accuracy. More specimens and batches are needed as variability and required error bounds increase. Multiple views may enrich training but do not create new independent specimens.

Every image, crop and video frame from the same physical specimen must share one group ID. Reserve a later acquisition batch or supplier as an untouched test set. Split groups before augmentation. Keep normal calibration groups independent of fit groups. At least 19 independent normal calibration groups are necessary for the default quantile; a larger group count gives a more stable estimate.

A recommended metadata CSV adds fields for specimen_id, batch_id, acquisition_day, camera_id, wet_or_dry, treatment, expert_label, annotator, adjudication_status and any measured physical properties with units. If expert labels disagree, preserve disagreement and resolve it before defining the accepted normal reference.

## 16. From proxy demonstration to a banana model

The delivered importer accepts path, group_id, label and optional explicit split columns. Label 0 means expert-accepted normal appearance; label 1 means visible anomaly. It copies/resizes images, records source/processed hashes and validates group boundaries. Automatic splitting reserves anomalous groups for testing and divides normal groups across fit, calibration and test.

Fit a new banana-domain memory using frozen generic features. Evaluate on the untouched test set with no threshold retuning. If performance is inadequate, investigate camera and label quality first, then compare higher resolution/tiling, a stronger encoder or supervised approaches. Any model or hyperparameter comparison should use a separate development set; the final banana test set must remain untouched until the design is frozen.

A/B/C grading requires a further supervised task. Write a measurable rubric, collect independent expert grades and compare suitable ordinal or regression models against simple baselines. Strength prediction needs paired mechanical-test values and error metrics in physical units, not image AUROC. A model acceptable for visible cleanliness may fail completely as a strength predictor.

## 17. Software reproduction and delivery contents

The README contains exact quick-start and refitting commands. The first setup installs CPU packages and unpacks local checksummed shards. Subsequent inference requires no internet or API key. Python 3.12, torch 2.15.0+cpu and torchvision 0.29.2+cpu were used for the recorded experiment; `requirements-tested.txt` lists observed package versions.

The package contains fitting/evaluation code, a model/data card, acquisition notes, model metadata, source and processed hashes, complete derived data, raw test prediction CSVs, evaluation charts, the local web UI and a professor-demo script. The supplied paper PDFs are not redistributed. A Dockerfile is included as a convenience recipe; a container build was not executed in the available environment.

Refitting should use the provided manifests, same random seed, same preprocessing and compatible numerical libraries. Small floating-point differences across runtimes/hardware are possible. A changed dataset or manifest hash requires an explicit audit rather than silently reusing recorded metrics.

## 18. Verification and limitations

Ten contract tests passed in the implementation environment. They exercise finite-sample quantile behavior, domain mismatch, invalid capture handling, checkpoint reload integrity, corruption rejection, physical-group leakage, exact-content leakage, unsafe archives, smoothing and API invalid-input boundaries. Separate integration calls exercised both fitted models, exported overlays and the banana-domain scope guard. Re-fitting with the bundled exported encoder reproduced both reference banks and image thresholds exactly in the tested environment. Local browser automation was blocked by this host's browser/socket restrictions; frontend JavaScript syntax and API contracts were checked. Camera hardware and Docker execution were not tested.

The principal scientific limits are material-domain mismatch, absence of banana labels, small normal test subsets, unknown physical specimen identity in the proxy benchmark, coarse 224px maps, and non-negligible false alarms. There is no multi-seed ablation, extensive hyperparameter search, prospective factory study or independent banana validation. These omissions are explicitly retained in the report rather than replaced with invented accuracy claims.

## 19. Recommended research milestones

| Milestone | Deliverable | Acceptance evidence |
|---|---|---|
| Proxy demo | Delivered software, fitted models and dataset | Reproduce recorded manifests, predictions and metrics |
| Capture pilot | Controlled banana imaging setup | Focus/exposure/scale repeatability and specimen metadata |
| Label study | Expert-defined normal/anomaly and optional grades | Agreement analysis and adjudicated labels |
| Banana fit | Banana normal-reference bank and calibration | Group-safe splits and retained source hashes |
| Final test | Held-out later-batch performance | Error rates, intervals, missed-defect review and threshold rationale |
| Embedded pilot | Target-board runtime | Sustained latency, memory, thermal and accuracy parity measurements |

## 20. References and attribution

[1] Vinh-Phuc Mai et al. "Vision-based real-time monitoring and signal stabilization for automated lotus fiber extraction process." Smart Agricultural Technology 13 (2026), 101922. User-supplied PDF; method pp. 2-4 and data availability p. 9. DOI: https://doi.org/10.1016/j.atech.2026.101922

[2] Nida Khalil et al. "An Innovative Machine Learning (ML) Approach in Fabric Defect Detection and Quality Assurance." International Journal of Innovations in Science & Technology 7(4), October 2025, pp. 2247-2262. User-supplied PDF.

[3] P. V. Kulkarni et al. "Textile Fabric Defect Detection Using ML and DL." IRJMETS 6(11), November 2024. User-supplied PDF. DOI: https://doi.org/10.56726/IRJMETS63755

[4] MVTec Software GmbH. MVTec AD dataset page, license and benchmark description. https://www.mvtec.com/research-teaching/datasets/mvtec-ad

[5] Paul Bergmann et al. "MVTec AD - A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection." CVPR 2019. https://www.mvtec.com/fileadmin/Redaktion/mvtec.com/05_research_teaching/datasets/mvtec_ad.pdf

[6] torchvision ResNet18 model documentation, pretrained weights and normalization. https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html

[7] D4Vinci. Scrapling repository and documented HTML parsing/fetching workflow. https://github.com/D4Vinci/Scrapling

[8] kalil0321. Reverse API Engineer repository and documented HAR-to-client workflow. https://github.com/kalil0321/reverse-api-engineer

[9] Karsten Roth et al. "Towards Total Recall in Industrial Anomaly Detection." CVPR 2022. Method inspiration only; no published result claimed as reproduced. https://arxiv.org/abs/2106.08265

[10] Kaiming He et al. "Deep Residual Learning for Image Recognition." CVPR 2016. https://arxiv.org/abs/1512.03385

[11] PyTorch TorchScript documentation and deprecation notice. https://docs.pytorch.org/docs/stable/jit.html

[12] Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International. https://creativecommons.org/licenses/by-nc-sa/4.0/

MVTec data, masks and derived dataset shards retain CC BY-NC-SA 4.0 restrictions. Fitted reference-memory banks are conservatively treated under the same research terms. Original project code retains the existing repository MIT license. The torchvision software license does not itself confer rights to every ImageNet training image. Preserve third-party notices when redistributing research artifacts.
