# Third-party attribution and licenses

## Current datasets

- Gutierrez, J. G.; Villaverde, J. F. "Classification and Identification of Natural Biodegradable Fabrics using Convolutional Neural Network," ELTICOM 2025, DOI 10.1109/ELTICOM67568.2025.11335994. Dataset https://huggingface.co/datasets/Jhamz/BiodegradableFabricsDataset , revision b28a6a69fe406ef65dd74ff8841f994f10784aa3. Source license CC BY-SA 4.0. Changes: compact resizing/JPEG encoding and explicit image-index splits. Derived dataset/learned representation notices retain the share-alike research attribution.
- Waudby, Denis B.; Thompson, Gillian B.; Evans, Adrian A. (2019). Fibre Identification Blind Test dataset, DOI 10.5281/zenodo.3384962. CC BY 4.0. Changes: native-size TIFF to lossless RGB PNG conversion and measurement overlays. Blind specimen identities remain unresolved.
- CSIRO. "CSIRO ScienceImage 8271 Jute fibre.jpg", 29 October 2008. https://commons.wikimedia.org/wiki/File:CSIRO_ScienceImage_8271_Jute_fibre.jpg . CC BY 3.0, https://creativecommons.org/licenses/by/3.0/ . Changes in derived outputs: ROI cropping, segmentation overlay, scale-bar-based measurement and a clearly labelled perturbed-image replay. CSIRO does not endorse this project.
- Fahad Faisal. "SilkRoad BD..Raw jute of Faridpur.JPG", 10 April 2012. https://commons.wikimedia.org/wiki/File:SilkRoad_BD..Raw_jute_of_Faridpur.JPG . CC BY-SA 3.0, https://creativecommons.org/licenses/by-sa/3.0/ . The original reference photograph is retained; any modified image retains its required attribution/license.
- kumart, nagesh (2026). "Algorithms code (Nine models of swarm intelligence alogirthms-svr) and dataset", Mendeley Data V1, DOI 10.17632/sckhb4fk2s.1. CC BY 4.0. Original XLSX retained; changes: numeric CSV extraction, seeded partition and newly fitted models. No provided algorithm code was executed or copied.

## Software and references

- torchvision software: BSD-3-Clause, https://github.com/pytorch/vision/blob/main/LICENSE . The frozen ResNet18 derives from publicly distributed ImageNet-1K V1 weights. Software licensing does not establish unrestricted rights to all underlying ImageNet training images.
- He et al., Deep Residual Learning for Image Recognition, CVPR 2016, https://arxiv.org/abs/1512.03385 .
- Scrapling, BSD-3-Clause, https://github.com/D4Vinci/Scrapling . Optional public-source parser; no vendored code.
- Reverse API Engineer, MIT, https://github.com/kalil0321/reverse-api-engineer . Reviewed optional acquisition workflow; not executed or required by inference.
- The user's lotus monitoring paper supplies methodological context; its PDF is not redistributed. This project does not claim to reproduce its chosen filter settings or experimental results.
- The former MVTec wood/carpet assets were removed from the current distribution. Their historical Git versions retain their original notices and CC BY-NC-SA 4.0 terms.

The repository's existing MIT LICENSE covers original project code. Dataset/checkpoint-specific rights and notices apply to those artifacts. Preserve attribution, changes and applicable share-alike notices on redistribution.
