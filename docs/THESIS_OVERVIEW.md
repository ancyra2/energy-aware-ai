# Thesis research overview

The study examined architecture selection for resource-constrained image inference. A useful predictor should estimate energy before a deployment run and help choose a configuration under accuracy, latency and energy constraints. A low prediction error alone does not guarantee that choice.

## Design and chronology

Forty CNNs fine-tuned on EuroSAT were evaluated with fixed weights. Thirty-two development architectures formed 18 conservative groups. Related architectures stayed together during grouped evaluation. Eight other architectures supplied the energy test. Batch rows from the same architecture share a classifier and cannot be treated as independent architectures.

Intel, SHORT300 and Pi used batches 1, 2 and 4 with 40 warm-up and 300 measured image occurrences. LONG used batches 8, 16, 32 and 64 with 256 warm-up and 12,288 measured occurrences. Three repeats per cell gave 520 means. The separate GPU study crossed four models, two batch sizes (4 and 32) and two workloads (384 and 12,288) with three repeats. It examined window effects without adding test cases to the main evaluation.

The laptop lock of 7 November 2026 covers 80 forecasts. The Pi lock of 9 November covers 24 and followed laptop testing. Later Pi comparisons used known outcomes. Earlier pilots, prospective studies, unsuccessful trials and alternative models retain their original roles.

## Static prediction

| Symbol | Meaning |
|---|---|
| M | Multiply–accumulate operations per image |
| W | Weight storage in bytes |
| V | Logical activation visits per image |
| B | Images per batch |
| Q(B) | W/B + 4V, a logical FP32 volume in bytes per image |
| E | Energy in joules per processed image, within the stated domain |

Q represents logical volume. Physical memory traffic was outside its definition. Static forecasts use descriptors available before inference. Analyses that add measured telemetry answer a different question.

**Batch-Aware Compute–Memory Residual Model (BCMR).** The Intel, SHORT300 and Pi models use a nonnegative additive base with training-median normalization, inverse batch size and a kernel-area residual adjustment. The saved C_sum states retain the fitted scales. S15 records the trial grid, eligibility, grouped scores and choices. The reader takes the first eligible minimum in catalogue order for tied losses.

**Nonnegative Operator Energy Regression (NOER).** LONG uses ordered operator components, logical volume and inverse batch size. Apply the B_F4_0 divisors, nonnegative coefficients and fitted intercept in the stored order.

**Compact Static-Feature Gaussian Process (CSF-GP).** The later Pi analysis uses log MACs, log logical volume and log batch size with stored standardization and covariance information. The eight test outcomes were already known. See S9 for exact states and the S15 reader for the distinct selection stages.

## Interpretation

SHORT300 test R² was about −4.695. Window and session comparability remain concerns. LONG used different batches and workloads. The protocols cannot be exchanged as replicates. For Pi, R² increased from about 0.495 to 0.926 in the later comparison. Choosing the cell with the smallest forecast increased global regret from 0% to about 9.36%. Regret compares the observed energy of that choice with the lowest observed feasible value, relative to that minimum.

S5 treats architecture as the resampling unit and keeps its batches together. Omission results, undefined statistics and infeasible thresholds should remain visible. The Pi accuracy panel covers eight architectures and 4,050 images. S12 scales conditional workloads under stated assumptions. CPU package counters, GPU device counters and software estimates cannot establish whole-system energy, flight suitability or realized emissions.

Consult the [evidence guide](research/RELEASE_SCHEMA.md) before comparing earlier experiments, alternative predictors and deployment scenarios.
