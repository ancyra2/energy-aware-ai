# Reproducibility

## Offline checks

Download [Tier 1, version 1.0](https://doi.org/10.5281/zenodo.25798830) and [Tier 2, version 1.0](https://doi.org/10.5281/zenodo.25799801) from Zenodo. The [data guide](DATA_AVAILABILITY.md) lists their SHA-256 digests. Compare both downloads before running code. For example, in PowerShell, run `Get-FileHash -Algorithm SHA256 -LiteralPath portable-v1.zip,thesis-evidence-v1.zip` from the download directory. Stop if either digest differs.

Extract both archives into the same empty parent directory. The ZIP files already include the top-level folders `portable-v1/` and `thesis-evidence-v1/`. Keep them beside the software directory. Use the original extracted files for verification and separate working copies for any scripts that write output.

Use the extracted source ZIP for the software integrity check. Alternatively, in a clone, run `git archive --format=zip --output=../energy-aware-ai-0.1.1.zip v0.1.1` and extract the result into an empty directory. The verifier expects exactly the distributed files without .git or installation metadata.

Use Python 3.12 or later with assertions enabled. The standard-library readers were checked with Python 3.12.3 on Ubuntu under WSL 2 and Python 3.14.8 on Windows. The downloaded Zenodo version 1.0 archives also passed the checks below with Python 3.13.7 on Windows. These observations concern the saved records. The research package requires Python 3.14 or later.

Use a fresh extracted copy for each collection. Allow 300 MB for the files plus working space. Compare manifest hashes with the trusted inventory before executing local code. From the pristine software root run `python -I -S -B scripts/verify_release.py`. It checks the software inventory independently. Installation can create metadata, so install from a separate working copy.

From the extracted Tier 1 directory `portable-v1` run the following commands. Expect 128 predictions, 76 original contexts, 19 later GP choices, 26 Pi metric rows and eight contributions.

```text
python -I -S -B 07-validation/verify.py
python -I -S -B 07-validation/verify_catalogue.py
python -I -S -B 05-supplementary/S15/verify_selection.py
python -I -S -B 05-supplementary/S5-Pi/verify_pi.py
```

From Tier 2 run `python -I -S -B verify_evidence.py`. With both collections extracted alongside one another, add `--portable ../portable-v1` for the independent S2 and S6 comparisons. Expect 1,608 runs, 520 means and 72 conditional scenarios. Stop on any mismatch.

| Level | Task | What the records support |
|---|---|---|
| 1 | Replay saved results | Check 520 condition means, ranks, decisions, stored sensitivity ranges, 48 controlled trials and scenario calculations. The ranges do not establish fresh interval estimation |
| 2 | Replay fitted energy predictions | The first portable reader applies S9 states to descriptors and compares 104 frozen and 24 later forecasts with S4. Keep original tolerances. No refit is required |
| 3 | Inspect selection | S15 checks saved eligibility, families, folds, scores and winners across 76 original contexts. Inspect the 19 later GP choices separately. The last reader checks Pi sensitivity. Some optimization history remains unavailable |
| 4 | Regenerate tables and figures | Selected numerical tables can be checked. Plot sources are available in Tier 1. Saved coordinates were compared in a disposable copy. Font and graphics permissions remain open. No rendering equivalence is claimed |
| 5 | Repeat hardware measurements | Requires separate approval, hardware, counter access, matched software, thermal controls and protocol timing. Pi estimates lack local physical validation |
| 6 | Retrain classifiers | Requires the training environment, ordered data, splits, initialization, optimization records and selection rules. Missing revisions and optimizer entries prevent a claim of exact recovery |

## Research software

For an offline installation from a working software copy, use an isolated environment with setuptools, wheel, packaging and PyYAML already available. Run `uv pip install --offline --no-build-isolation --no-deps .` from that copy or add `-e` before the dot for development. Use `energy-benchmark --help` to inspect the entry point. No measurement is part of this check. Dependencies must be provisioned separately. The data readers above need no package installation.

The benchmark package requires Python 3.14 or later and PyYAML 6.0.3 or later below 7. Optional inference pins Torch 2.14.0 and TorchVision 0.29.0. The data extra specifies Pillow 12.3 or later below 13. Historical analysis modules may also need NumPy, statistical libraries or device-specific software. Review `pyproject.toml` and `requirements/` by task. No installation is needed for the portable readers.

Do not run the benchmark CLI, training utilities, hardware collectors, historical tests, plotting scripts, scenario writers or sensitivity generators as part of saved-data verification. Historical paths and lock references may name inputs outside this selection. Never resolve them against a private checkout. Keep assertions enabled and stop on missing files. The local checks do not establish independent reproducibility.

## Software checks in a working copy

With the package installed, run `python -B -m unittest discover -s tests -p test_operation_thread_sensitivity.py` from the software directory. Seven cases exercise the default plan and fake workers. Use the same command with `test_observer_pilot.py` for observer fixtures. Additional framework tests used CPU Torch 2.14.0, TorchVision 0.29.0 and timm 1.0.30. Linux-specific checks used Ubuntu under WSL. Windows symbolic-link permissions and Linux platform checks limit portability. The full historical suite requires additional private assets, older transfer tools and specialized environments.

The additional Tier 1 reader verifies 144 leave-one-architecture-out statistics. All batches of the omitted model are removed together. It checks the recorded draw count for 18 sensitivity rows. No bootstrap samples are generated. See the Tier 1 plotting guide for the separate rendering procedure.
