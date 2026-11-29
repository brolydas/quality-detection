# Acquisition: actual fibres and natural materials

## Sources used

1. Jhamz/BiodegradableFabricsDataset on Hugging Face, pinned revision b28a6a69fe406ef65dd74ff8841f994f10784aa3. The public converted Parquet files contain all 900 original JPEG byte streams. Each was checked against the repository LFS SHA-256 metadata before preparing compact images. The data card supplies six material labels and CC BY-SA 4.0, not quality grades.
2. Zenodo 3384962, BTMFA.zip and BTCT.zip. Both original MD5 checksums matched the publisher record. All 96 actual microscopy views were retained. Blind identifiers were not converted into invented species/quality classes.
3. CSIRO jute SEM and Fahad Faisal raw-jute bundle photograph via Wikimedia Commons original-file links. Licenses/attribution were verified on their file-description pages. An identifiable research user agent was used for downloading. No search-result image was assigned an unsupported quality label.
4. nagesh kumart, Mendeley sckhb4fk2s v1. The public page identified the original XLSX. The page/content service exposed its public download location after direct metadata requests returned HTTP 403. The original 32,464-byte workbook was downloaded, preserved, and parsed; its 414 complete numeric rows were validated. No third-party training code was executed.

The optional Scrapling source-discovery script remains available for parsing public source/download/license links. The public-page service used to locate the workbook rendered the actual spreadsheet table, and its original public download endpoint supplied the workbook bytes. Reverse API Engineer was reviewed but not needed: public files/APIs sufficed. No login, HAR capture, private endpoint or access-control bypass was used.

## Rebuild derived data

Install the optional preparation dependencies with `pip install -e '.[prepare]'`. Obtain the pinned original material Parquet files from the public dataset's Parquet API, the two Zenodo archives, and the cited jute original images/workbook. Keep the source tree metadata in `tmp/hf_fabrics_tree.json`. `scripts/prepare_fibre_data.py` checks raw JPEG identities and reproduces the derived images/manifests. `prepare_workbook` in `fiber_quality.jute_properties` recreates the seeded tabular split from the source workbook.

For the ordinary user, all derived data, the workbook and fitted models are included; `scripts/bootstrap.py` is sufficient and needs no source download. All image and model hashes are verified by `scripts/validate_fibre_models.py`.

## Excluded data

Jute leaf/pest/disease datasets were excluded because they do not label extracted-fibre quality. Wood/carpet data are not included in the current version. A publicly reusable raw-jute defect image dataset/checkpoint was not established from the source paper examined; commercial grade training remains a separate labeled-data task.
