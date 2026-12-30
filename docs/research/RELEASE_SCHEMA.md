# Evidence guide

The [software index](THESIS_REPRODUCIBILITY_INDEX.json) lists relative paths, sizes in bytes and SHA-256 digests for the software distribution. It excludes itself and the root manifest. The root manifest also covers the index. [Tier 1](https://doi.org/10.5281/zenodo.25798830) (`portable-v1`) and [Tier 2](https://doi.org/10.5281/zenodo.25799801) (`thesis-evidence-v1`) are published separately on Zenodo. The table below maps research questions to records in version 1.0 of each dataset. Historical paths in a saved state record provenance and should never be used to locate private files.

| Question | Records | Interpretation |
|---|---|---|
| Which classifier was used? | S1, S14 and S2 | Match model keys and SHA-256 identifiers. Counts cover eight test architectures |
| Which cells belong to development and test? | S2-core, S15/families and S15/matrix | 416 development and 104 test means. Group exclusion applies to development |
| How were the predictions obtained? | S4, S9, S15 locks, scores, folds and winners | Use protocol, model, batch and stage together. Keep retrospective Pi rows separate |
| How stable are the choices? | S3, S5, S5-Pi, S7 and S8 | Ranks, errors, architecture sensitivity and feasible thresholds |
| What about the measurement window? | S6, S11 and the T2 factorial table | Separate experiment. Counter continuity and short-window comparability matter |
| Which other questions were studied? | S10, S12, T2 analysis and registrations | Alternative predictors, historical failures, feasibility and conditional scenarios |

For example, filter S2-core on `intel`, `alexnet` and batch 1. Its mean is 0.4276110066666667 J per image. The three ordered identifiers in T2 conditions connect to projected runs documented in the Tier 2 run schema. For a frozen forecast, filter S4 on `intel`, `convnext_atto`, batch 1 and `frozen`. The prediction is 0.310027690153593 J per image. S9 stores the state and descriptors. See [replay instructions](../../REPRODUCIBILITY.md).

The index identifies restrictions separately. Omitted source paths, manuscript details and original logs remain private. A listed study can have incomplete inputs.
