# Version 2 validation record

Completed locally:

- Verified source JPEG identities against the pinned material dataset's LFS hashes; both microscopy archive checksums matched.
- Checked all 900 released material-image and 96 microscopy-image hashes.
- Fitted material classifier with validation-only C selection; retained all 180 held-out predictions and its full confusion matrix.
- Compared four jute property models on validation rows; selected Random Forest and measured two targets on 83 untouched rows.
- Checkpoint-only re-evaluation reproduced material accuracy/macro-F1 and both jute target R² values.
- Twenty-two software tests passed, covering known geometry/calibration, censoring, invalid inputs, artifact/manifest identity, source blocks, extrapolation and generic leakage contracts.
- Real-model API integration used the calibrated jute reference, a held-out Hessian image, an unscaled bast-fibre micrograph and the jute measured-input predictor.
- Frontend JavaScript syntax parsed successfully.
- Generated a labelled transformed-image replay; its statistics are explicitly not extraction-video or industrial throughput evidence.
- PDF report rendered and visually reviewed.

Remaining validation:

- No expert fibre segmentation masks, image-grade labels or paired image/physical-property records were supplied; no raw-jute image defect/classification accuracy is asserted.
- Material images lack physical cloth specimen IDs, and property rows lack batch IDs. These are source-held-out images/rows, not independent-specimen or prospective mill tests.
- Camera hardware, browser camera, extraction hardware, embedded board and Docker execution remain untested. The host blocked automated browser launch; API and syntax tests do not substitute for a visual browser test.
- The 640px logger/live path and native-resolution geometry have different processing costs. Desktop profiles and replay playback rate are not target-board capture-throughput guarantees.

GitHub Actions reruns the test suite for the published commit. Check the remote run before describing CI as passed.
