# Technical inputs and execution limits

## Pi development diagnostics

The latency configuration pins the SHA-256 of [the twelve-case design](../analysis/pi5-operation-scope-20261012/latency_panel_draft.json). The sourcing audit and historical panel generator were checked against the two digests in that record. Both remain outside this selection. The lower median unique signature by input and output element volume was chosen for each operation type from eleven known architectures. This is a design heuristic without measured outcomes.

The thread configuration pins the base configuration and selects cases 01, 02, 05 and 07. Three rounds compare one and four threads in adjacent pairs. The default script validates the pins and prints the plan. Synthetic tests cover worker failures, settings and thread-count mismatches. Hardware execution is outside verification.

The [eight-model design](../plans/eight-model-batch-v1.json) is a separate 72-job plan. The [binding record](../analysis/colab-binding-20260921.json) preserves historical enumeration checks, counts and digests. It contains no images or split indices. Its relative references describe earlier inputs. Original pixel identity and geographic independence remain unverified. The V6 preparation module exposes only the strict meta-device topology check. The original workflow also required private seals and model inputs.

## Conditional Pi estimates

The [configuration lock](../../configs/powerjoular.lock.json) records PowerJoular 1.1.1, the source commit, ARM64 package and binary hashes, and polynomial model rbp5b1.0-64. The executable path is historical. The lock captures a preparation stage with runtime validation false. The embedded polynomial matches all ten terms of the [2024 Power Models record](https://github.com/joular/powermodels/blob/40fbcf4a564fbccd93eaef23e11096675baa4435/Raspberry%20Pi/rbp5b1.0-64/rbp5b1.0-64.json). The lock does not identify a separate database checkout. No upstream binary, source or model database is supplied.

The adapter checks UTC timestamps, observer identity and the CPU Power column, then aligns samples with the inference interval for trapezoidal accounting. The signal name does not establish a CPU-only calibration boundary. Missing coverage and invalid observations cannot be replaced by guesses. The Pi values are software estimates without local physical validation. Preserve [upstream attribution](../../THIRD_PARTY_NOTICES.md).

When using an installed package, start observer fixtures from the verified software root. The observer resolves configs/powerjoular.lock.json there. A source checkout uses its own lock. Both paths enforce the reviewed file digest. Missing or substituted locks stop the workflow before worker launch.

Raspberry Pi 5 estimates and outputs derived from them contain information from [Power Models](https://github.com/joular/powermodels), available under the [Open Database License 1.0 (ODbL-1.0)](https://opendatacommons.org/licenses/odbl/1-0/). Estimates were produced with [PowerJoular 1.1.1](https://github.com/joular/powerjoular/releases/tag/1.1.1) (GPL-3.0-only). They are conditional software estimates without local physical validation.
