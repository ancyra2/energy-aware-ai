# Data availability

Talih Duran published both datasets on Zenodo on 30 December 2026. Use the version DOI to cite the exact archive analyzed. The concept DOI identifies all versions and resolves to the latest version. The archives are distributed separately from the [original research software](https://github.com/ancyra2/energy-aware-ai/releases/tag/v0.1.0).

| Collection | Version 1.0 DOI | Concept DOI |
|---|---|---|
| Tier 1 · Energy-Aware AI: CNN Inference Energy and Reproducibility Data | [10.5281/zenodo.25798830](https://doi.org/10.5281/zenodo.25798830) | [10.5281/zenodo.25798829](https://doi.org/10.5281/zenodo.25798829) |
| Tier 2 · Energy-Aware AI: Extended Experimental Data and Research Evidence | [10.5281/zenodo.25799801](https://doi.org/10.5281/zenodo.25799801) | [10.5281/zenodo.25799800](https://doi.org/10.5281/zenodo.25799800) |

## Downloads and verification

Download the ZIP file from each version record. Compare its SHA-256 digest before extraction, then follow the [offline checks](REPRODUCIBILITY.md). Each archive contains its own file manifest.

| Archive | Bytes | SHA-256 |
|---|---:|---|
| [portable-v1.zip](https://doi.org/10.5281/zenodo.25798830) | 7,413,091 | `3c1a812ce378cb1951a66b915bfadc2dae5e4ec171388edc636808c96e0506fa` |
| [thesis-evidence-v1.zip](https://doi.org/10.5281/zenodo.25799801) | 24,888,200 | `023e4ab26d1122809ab6ea98f1cea51bdbe6693afcf72ef9ba28128bc580c8d7` |

**Tier 1** includes condition means, forecasts, fitted energy prediction states, grouped comparisons, decisions, sensitivity ranges, workload calculations and four readers. It also includes the architecture catalogue, training descriptors, a literature methods summary and numerical plotting resources.

**Tier 2** includes run-level records, historical studies, alternative models, registered predictions and deployment scenarios. The file `evidence/RUN_SCHEMA.md` describes the fields. The archive can be checked independently. Matching the runs to the S2 and S6 tables requires both archives.

The software includes four [training recipes](notebooks/README.md). Original logs and notebooks, trained image classifiers, split indices, images, manuscripts, restricted search records, vendor exports and rendered figures are excluded.

## Interpretation and reuse

Authorized original data and documentation use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [licensing and attribution](THIRD_PARTY_NOTICES.md) and each archive’s `RIGHTS.md` for MIT software terms and third-party exceptions. Preserve the Power Models attribution for Pi estimates and derived outputs. See the [citation guide](docs/publications/README.md) for full references.

The fitted energy predictors are separate from the trained image classifiers. Pi estimates are conditional on the software model. Counter differences on the laptop cover their respective hardware domains. The Tier 2 file `evidence/RUN_SCHEMA.md` describes retained fields.

Consult the [EuroSAT project](https://github.com/phelber/EuroSAT) for upstream access and attribution. Obtaining a dataset separately does not establish identical sample order, original split or initialization. Some pretrained revisions and eleven optimizer entries remain unresolved. Each extracted collection has a separate SHA256SUMS.txt. Use only an authorized copy and verify the expected manifest digest independently.
