# MPPR-LD neonatal ADC synthesis release candidate

This directory is a public-release candidate for the manuscript on the proposed mean-preserving projected residual latent diffusion framework, abbreviated MPPR-LD.

The package was assembled from the frozen Step16C release and the final internal engineering records. The internal implementation name used by the source tree is Step16C Stage2 multiscale latent diffusion. The mapping between the manuscript name and the implementation name is documented in `MPPR_LD_MAPPING.md`.

## Included material

- `frozen_release/` contains the source code, protocols, aggregate evidence, reproducibility notes, and release metadata from the sanitized Step16C snapshot.
- `paper/source_data/` contains pseudonymized source-level metric tables for the recorded tune and audit evaluations.
- `paper/` contains figure contracts, figure legends, and the documented result and limitation boundary.
- `pipeline/` contains package verification, figure-generation, source-data summarization, and portable-loader scripts.
- `verification/` contains package collection and inference-consistency summaries.
- `environment/` contains the recorded runtime and dependency specifications.

## Data access

The study data are BONBID-HIE data obtained from the official Zenodo record
<https://zenodo.org/records/10602767>, version 3. The raw MRI files, patient-level manifests, subject split files, image hashes, and source mappings are excluded. Users must obtain the dataset from the official custodian and follow its license, data-use terms, and institutional requirements.

## Model and privacy boundary

The trained model weights for this release are placed under `models/`. Latent tensors, generated MRI volumes, reference MRI volumes, condition caches, and private debugging records are excluded. The package therefore provides the public computational workflow, weights and aggregate or pseudonymized evidence without redistributing patient-level imaging data. It does not provide a self-contained clinical inference environment.

## Scientific boundary

All 56 source cases were used in the historical foundation-model training cohort. The later 32/12/12 repair partitions isolate repair fitting and audit operations within that cohort. They do not establish independent external generalization. The automatic contour operator is not an expert anatomical reference. The documented repair trade-off includes reduced editable-band diversity and unchanged HD95. Historical downstream segmentation results did not demonstrate benefit, and this package contains no new downstream validation.

## Authors

The author list used for this release candidate is recorded in `AUTHOR_LIST.md`.

## Release status

Repository URL: <https://github.com/SUST-ICPLab/MPPR_LD>

This is a release candidate. No software license is declared in this snapshot. A version tag and final citation metadata can be added as repository-maintenance steps if desired. The data and code release scope remains subject to the official dataset terms and the author-approved manuscript.
