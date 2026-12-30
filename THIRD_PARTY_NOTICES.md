# Software licensing and third-party notices

Energy-Aware AI · Talih Duran · `energy-aware-ai` · companion software 0.1.0

These terms apply to the original v0.1.0 software and the v0.1.1 documentation update. Zenodo distributes [Tier 1](https://doi.org/10.5281/zenodo.25798830) and [Tier 2](https://doi.org/10.5281/zenodo.25799801) separately. Retain the notices in each archive. The grants below apply only to work authorized by the respective rights holders.

- **Original software.** MIT applies to authorized original software. Retain the copyright and permission notice with copies or substantial portions. Existing grants remain in force.
- **Original research data and documentation.** Authorized original research data and documentation are licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). See the [legal code](https://creativecommons.org/licenses/by/4.0/legalcode.en). Credit Talih Duran, *Energy-Aware AI*, identify the collection, version and files used, retain supplied notices, link to the source and licence, and indicate any changes. Preserve prior change notices. No endorsement is implied.
- **Exceptions.** These grants cover only the rights held by the respective licensors. They do not relicense third-party material, upstream database rights, trademarks, images, classifier weights, external software, fonts or third-party publications. Preserve any separate terms and attributions. No additional rights are asserted over facts or public-domain material. No new grant is made for material awaiting clearance.

The [MIT notice](LICENSE) covers authorized original Python implementations, scripts, tests, configuration code and notebook code cells. The software licence in CITATION.cff and pyproject.toml refers to this scope. CC BY 4.0 covers authorized original explanatory text, notebook prose and original technical data, including design records. External identifiers, source citations and provenance metadata retain their own status. The [PowerJoular lock](configs/powerjoular.lock.json) records historical metadata only. The two data collections carry independent terms.

## Raspberry Pi 5 estimates and attribution

Raspberry Pi 5 estimates and outputs derived from them contain information from [Power Models](https://github.com/joular/powermodels), available under the [Open Database License 1.0 (ODbL-1.0)](https://opendatacommons.org/licenses/odbl/1-0/). Estimates were produced with [PowerJoular 1.1.1](https://github.com/joular/powerjoular/releases/tag/1.1.1) (GPL-3.0-only). They are conditional software estimates without local physical validation.

- **PowerJoular.** Copyright (c) 2020-2025, Adel Noureddine, Université de Pau et des Pays de l'Adour. [GNU GPL version 3 only](https://github.com/joular/powerjoular/blob/69a5a5133823fa61fb41d347630f2dff32b40fab/LICENSE) (GPL-3.0-only). Cite Adel Noureddine, [PowerJoular and JoularJX](https://doi.org/10.1109/IE54923.2022.9826760), International Conference on Intelligent Environments, 2022.
- **Power Models.** Copyright (c) 2022-2023, Université de Pau et des Pays de l'Adour. The [upstream model collection](https://github.com/joular/powermodels/tree/40fbcf4a564fbccd93eaef23e11096675baa4435) carries [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Its rights are preserved independently of the MIT and CC BY grants.

### Model provenance

PowerJoular 1.1.1 source revision `69a5a5133823fa61fb41d347630f2dff32b40fab` implements the [embedded Pi formula](https://github.com/joular/powerjoular/blob/69a5a5133823fa61fb41d347630f2dff32b40fab/src/raspberry_pi_cpu_formula.adb). The intercept and all nine ordered polynomial coefficients for `rbp5b1.0-64` match the [8 January 2024 model record](https://github.com/joular/powermodels/blob/40fbcf4a564fbccd93eaef23e11096675baa4435/Raspberry%20Pi/rbp5b1.0-64/rbp5b1.0-64.json) at revision `40fbcf4a564fbccd93eaef23e11096675baa4435`. The [26 August 2026 update](https://github.com/joular/powermodels/commit/7ecf3c247f092c80967d18f52e2c17a7f9eba492) differs at all ten positions. The 2024 reference establishes numerical correspondence. The build record does not identify a separately pinned database checkout.

### Reuse of Pi outputs

The notice above accompanies the estimates and downstream results, including mixed-platform tables, predictions, fitted states, comparisons and graphics that use them. Carry the Power Models credit and links with public extracts and displays so that readers can see them. For non-interactive formats give the database and licence addresses in the caption, credits or accompanying text. This implements the output notice in ODbL section 4.3 wherever applicable.

No PowerJoular binary or source code, model database, model coefficient table or modified copy of Power Models is supplied. The original study's energy prediction states are distinct from the upstream power model. An output notice alone cannot discharge obligations for a derivative database. Under ODbL sections 4.4–4.7, if a derivative database is publicly used, including through an output made from it, preserve the applicable notices and share-alike terms and offer the required machine-readable database or complete alterations, including additional contents, free of charge online. Do not apply conflicting terms or technical restrictions. Keep any such material outside this distribution unless those obligations are met. A produced work alone does not establish that a derivative database was created (section 4.5).

## Other sources and limits

- The image classification task used EuroSAT RGB based on Copernicus Sentinel-2 imagery. Credit Patrick Helber, Benjamin Bischke, Andreas Dengel and Damian Borth, [EuroSAT dataset](https://zenodo.org/records/7711810) and [research article](https://doi.org/10.1109/JSTARS.2019.2918242). The [Copernicus Sentinel legal notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice) governs relevant upstream uses. No images, split indices or classifier weights are included.
- Historical training records identify [PyTorch 2.11.0](https://github.com/pytorch/pytorch/blob/v2.11.0/LICENSE) and [TorchVision 0.26.0](https://github.com/pytorch/vision/blob/v0.26.0/LICENSE). CPU verification used [PyTorch 2.14.0](https://github.com/pytorch/pytorch/blob/v2.14.0/LICENSE) and [TorchVision 0.29.0](https://github.com/pytorch/vision/blob/v0.29.0/LICENSE). Preserve model names, architecture citations and source-specific terms. The [timm 1.0.30 package](https://pypi.org/project/timm/1.0.30/) declares Apache-2.0. Library licences do not establish the terms for pretrained weights.
- Intel RAPL package and NVIDIA NVML device counters cover different domains. Workload projections use [US EPA eGRID2023 revision 2](https://www.epa.gov/egrid/summary-data), US total output, 770.884 lb CO₂e/MWh. The scenarios do not establish realized savings or agency endorsement.

## AI assistance

OpenAI Codex (GPT-6, OpenAI) assisted with programming, numerical verification, statistical and plotting code, plot design and documentation. The original supplementary disclosure reports that no images were synthesized. Codex also assisted with release curation and verification. Original disclosure records are preserved privately.
