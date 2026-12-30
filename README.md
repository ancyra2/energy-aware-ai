# Energy-Aware AI

Can we estimate the energy needed for image inference before running a model on a device? When a prediction improves, does it help us choose a better architecture and batch size?

Energy-Aware AI is the research software for Talih Duran’s MSc thesis, *Energy-Aware Evaluation and Prediction of CNN Architectures for Resource-Constrained Edge and Space AI Systems*. The study focuses on convolutional neural networks (CNNs) fine-tuned on EuroSAT RGB. It examines how the hardware, measurement window and workload affect the choices available under energy, latency and accuracy constraints.

## Research design

The study covers 40 CNNs. The 32 development architectures form 18 groups to keep related networks together during evaluation. Eight other architectures provide the energy prediction test. Three repeats per condition produced 1,560 runs and 520 condition means. A separate 48-run GPU experiment examined the effect of batch size and workload.

| Protocol | Energy boundary | Batch sizes | Means |
|---|---|---|---:|
| Intel Core i7-11800H | RAPL package counter | 1, 2, 4 | 120 |
| RTX 3050 Laptop GPU, SHORT300 | NVML device counter | 1, 2, 4 | 120 |
| RTX 3050 Laptop GPU, LONG | NVML device counter | 8, 16, 32, 64 | 160 |
| Raspberry Pi 5 | Conditional PowerJoular CPU estimate | 1, 2, 4 | 120 |

The counter domains differ across platforms. The Pi estimates depend on the software model. Edge and space workload scenarios explore feasibility under stated assumptions and do not establish flight qualification.

## Predicting energy and selecting a configuration

The [research overview](docs/THESIS_OVERVIEW.md) defines the architecture descriptors and mathematical models. The Batch-Aware Compute–Memory Residual Model (BCMR) combines compute and memory descriptors with a residual correction for Intel, SHORT300 and Pi. Nonnegative Operator Energy Regression (NOER) uses operator components for LONG. Both estimate joules per processed image.

The study froze 104 predictions before the corresponding tests. A later Compact Static-Feature Gaussian Process (CSF-GP) analysis produced 24 retrospective Pi predictions after the outcomes were known. On the Pi, the later model improved R² but selected a more costly configuration. SHORT300 had negative test R², and comparability across sessions and measurement windows remains an open question.

## Install and try the software

The Python package (0.1.0) requires Python 3.14 or later. From the software directory in an activated virtual environment, run the following commands.

```text
python -m pip install .
energy-benchmark --help
python -B scripts/run_pi_operation_thread_sensitivity.py
```

The import name is `energy_benchmark`. The last command prints a 24-job development plan without starting workers. No weights, images or measuring devices are needed for this example. See [reproducibility instructions](REPRODUCIBILITY.md) for offline installation and tests with simulated workers.

To check a downloaded release, extract the GitHub source ZIP into a fresh directory and run `python -I -S -B scripts/verify_release.py` there before installation. A Git checkout contains extra metadata. Use a clean archive for this check.

## Evidence and reproducibility

Both datasets are openly available on Zenodo. The version DOIs below identify the archives used for verification. The [data guide](DATA_AVAILABILITY.md) provides checksums, concept DOIs and exclusions. The [original software release](https://github.com/ancyra2/energy-aware-ai/releases/tag/v0.1.0) accompanies the datasets. Release v0.1.1 updates the documentation and citations only.

- **Tier 1** ([10.5281/zenodo.25798830](https://doi.org/10.5281/zenodo.25798830)) supports replay of stored forecasts, grouped model selection and sensitivity checks. From the extracted `portable-v1` directory, run `python -I -S -B 07-validation/verify.py` and `python -I -S -B 07-validation/verify_catalogue.py`.
- **Tier 2** ([10.5281/zenodo.25799801](https://doi.org/10.5281/zenodo.25799801)) supports comparison with individual run records and historical studies. See the [evidence guide](docs/research/RELEASE_SCHEMA.md) for the relationships between records.

The four [training recipes](notebooks/README.md) document historical splits, model configurations and checkpoint selection. The recipes have not been run to reproduce the checkpoints. Some initialization revisions and eleven optimizer entries remain unresolved. The [technical input guide](docs/research/TECHNICAL_INPUTS.md) explains which historical workflows need additional assets. Some scripts can start acquisition, training or measurements. Keep those workflows separate from saved-data checks.

## Attribution and reuse

Raspberry Pi 5 estimates and outputs derived from them contain information from [Power Models](https://github.com/joular/powermodels), available under the [Open Database License 1.0 (ODbL-1.0)](https://opendatacommons.org/licenses/odbl/1-0/). Estimates were produced with [PowerJoular 1.1.1](https://github.com/joular/powerjoular/releases/tag/1.1.1) (GPL-3.0-only). They are conditional software estimates without local physical validation.

Authorized original software uses the [MIT licence](LICENSE). Authorized original data and documentation use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [third-party notices and AI assistance](THIRD_PARTY_NOTICES.md) for exceptions and upstream credits. OpenAI Codex assisted with programming, numerical verification, visualization and documentation.

Please cite the [software](CITATION.cff) and the [specific datasets](docs/publications/README.md) used in your analysis. The [publication index](docs/publications/README.md) describes the academic context.
