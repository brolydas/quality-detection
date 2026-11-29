# Data card: actual jute, fibres and natural materials

## 1. Natural-material images

Source: https://huggingface.co/datasets/Jhamz/BiodegradableFabricsDataset , commit b28a6a69fe406ef65dd74ff8841f994f10784aa3. Authors: J. G. Gutierrez and J. F. Villaverde; cite their ELTICOM 2025 paper, DOI 10.1109/ELTICOM67568.2025.11335994. License: CC BY-SA 4.0 according to the author's dataset card.

900 original 2560x1440 images, six classes of 150: Abaca, Cotton, Hessian, Linen, Silk, Wool. Material labels are inherited from the source, not inferred by scraping. Hessian is not proof of chemically pure jute. Optical distance/configuration and repeated cloth views can affect recognition.

Changes: RGB conversion, maximum 1024px Lanczos reduction/JPEG94 then maximum 768px Lanczos/JPEG88 chroma-subsampled compact release. The exact two-stage derivation is implemented in `scripts/prepare_fibre_data.py`. Source JPEG bytes in the public Parquet conversion were checked against the original repository's LFS SHA-256 values. The released processed files have their own hashes.

Per class, source indices 0-89 fit (90), 90-119 validate (30), 120-149 test (30), giving 540/180/180 images. Ten-image contiguous acquisition blocks never cross splits. Source sequence is used as an acquisition-block proxy; actual specimen identifiers are unavailable. Repeated views may still show the same cloth. Do not describe this split as independent-specimen or external validation. No source class denotes good/bad quality.

## 2. Bast-fibre microscopy

Source: Waudby, Denis B.; Thompson, Gillian B.; Evans, Adrian A. (2019), "Fibre Identification Blind Test dataset: Images of longitudinal and cross-section views of hemp, nettle, and flax fibres", https://doi.org/10.5281/zenodo.3384962 . CC BY 4.0.

Two source archives: BTMFA.zip (47 longitudinal images; MD5 f03521a9d4721c4353ca744b52881cd4) and BTCT.zip (49 cross-section images; MD5 c8d9d2d87e46e59cc6175355b88a81b0). All 96 TIFFs were converted to lossless RGB PNG at native pixel dimensions. Original names/group numbers are retained in the manifest. No species, defect, quality or scale labels were invented from the blind identifiers. The images demonstrate measurement, not supervised fibre grading. Longitudinal span/width methods should not be interpreted as anatomical cross-section measurements when viewing a section image.

## 3. Real jute reference images

- CSIRO, "CSIRO ScienceImage 8271 Jute fibre.jpg", SEM, 1200x732. CC BY 3.0. https://commons.wikimedia.org/wiki/File:CSIRO_ScienceImage_8271_Jute_fibre.jpg . Original image retained. For the analysis preset only, ROI [0,0,1200,620] removes scale annotation; the visible 15 µm bar spans 255 original pixels, giving 15/255 µm/px. Geometry uses a convex bundle envelope and marks edge censoring. The preset is not a calibration for a new camera.
- Fahad Faisal, "SilkRoad BD..Raw jute of Faridpur.JPG", 661x520, CC BY-SA 3.0. https://commons.wikimedia.org/wiki/File:SilkRoad_BD..Raw_jute_of_Faridpur.JPG . Original image retained. It depicts piled bundles in a real scene and is a reference/challenging-background example, not an isolated-fibre benchmark or labeled quality sample.

Attribution and source licenses must accompany derived overlays/replay frames.

## 4. Jute property workbook

nagesh kumart (2026), "Algorithms code (Nine models of swarm intelligence alogirthms-svr) and dataset", Mendeley Data V1, https://doi.org/10.17632/sckhb4fk2s.1 . CC BY 4.0. Original file is preserved at `data/sources/jute_properties.xlsx`.

414 complete numeric records occur in Excel rows 2-415. Remaining formatted blank rows are ignored. Inputs: root content (%), defect (%), bundle strength (g/tex), fineness (tex). Outputs: yarn tenacity (source header Cn/tex, reported convention cN/tex), elongation (%). No image-to-row pairing exists.

All 414 input tuples and full rows are unique. Seeded row split is fit 248, validation 83, test 83. There are no batch/specimen identifiers, so independence and prospective validity cannot be established. The rows are author-provided published measurements; this project did not independently audit their laboratory provenance or repeatability.

## 5. Distribution

`data/packs.json` lists the current version's actual fibre/material image shards with hashes. Bootstrap verifies and extracts them. The source workbook and CSVs are tracked directly. Raw source archives/Parquet files are excluded from Git. The previous wood/carpet dataset is no longer distributed in this version; it remains in Git history.
