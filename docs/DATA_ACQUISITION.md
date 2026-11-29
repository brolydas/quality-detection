# Data acquisition and source decisions

The requested tools solve acquisition, not scientific labeling. A web photo containing banana fibers rarely tells us whether the sample meets a grade, which treatment was used, or what tensile strength was measured. Search-engine images were therefore not used as labeled training data.

## Sources examined

1. Uploaded lotus monitoring study: image processing and filtering, not a pretrained ML grade model. Its data-availability section says data will be made available on request. No public lotus checkpoint or downloadable data was established from that paper.
2. Uploaded textile SVM article: company-provided 500-image dataset; no reusable checkpoint was supplied in the attachment. We do not reproduce the article's metrics as our own.
3. Uploaded three-page textile ML/DL article: conceptual CNN workflow and reported results; no reusable checkpoint or unambiguous data download in the supplied text.
4. MVTec AD: established public dataset, official normal/test protocol and pixel masks; publisher explicitly states CC BY-NC-SA 4.0.
5. Fabric Defects Object Detection Dataset, Figshare article 25546465: public metadata reports 720 images and four anomaly types with CC BY 4.0. It was not selected for this normal-only demonstration because a verified normal-reference subset was not established from its description.
6. FabriD Mendeley vncdwps24r v5: prospective cotton-textile dataset; metadata was accessible, file API returned 403 in this environment. It was not downloaded or trained on.
7. Banana fruit-quality datasets found in search: rejected because fruit ripeness is not fiber quality.

## Acquisition actually performed

The historical publisher mydrive download links returned 404. Public mirror archives were downloaded from the pinned Hugging Face commit `dc1c313de9de1be8e41fe6818dc43caac8601efa`. The expected SHA-256 values were compared against the mirror's LFS metadata. These checks establish content identity to the selected mirror version, not a cryptographic publisher signature.

Original download sizes: wood 498,057,680 bytes; carpet 740,285,760 bytes. Both passed full SHA-256 verification. Source archives were safely extracted. The repository distributes only derived 224px images/masks and records original plus derived hashes in CSV manifests. See `DATA_CARD.md` for license and modification notices.

## Scrapling

`discover_sources.py` uses Scrapling's HTML `Selector` to extract candidate public dataset/download/license links from pages retrieved with an identifiable research user agent. The script consults robots.txt, records errors/disallowed sources, and rate-limits requests. It does not log in, evade access controls or automatically label images. Actual run results are in `reports/discovered_sources.json`; unavailable sources remain recorded rather than silently replaced.

## Reverse API Engineer

The requested repository's README was reviewed. Its documented workflow captures browser network traffic and generates a typed API client from a HAR. No such reverse engineering was needed or executed in this experiment because public file endpoints and documented metadata APIs were available. A future authorized portal investigation can use its documented setup; review the generated client, remove credentials from captures, and retain only reusable public schema/download logic.

## Adding a new source

Record canonical URL, authors, material identity, license/version, specimen IDs, physical measurement units and label meaning before adding images. Download with checksums and retain metadata. Deduplicate before splitting; keep all views and augmented crops of a physical sample in one split. Restrict train and normal calibration to expert-accepted images. Keep a previously untouched banana test batch for final evaluation.
