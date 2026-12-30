"""Build descriptive reports from audited saved evidence, no fits or devices."""
from collections import defaultdict
import statistics as st
from audit import ROOT,HERE,read,save,sha
A=ROOT/'artifacts/analysis/gpu-measurement-audit-v1-20261104'
rows=read(A/'runs.json');summary=read(A/'summary.json');errors=read(A/'v6-errors.json');features=read(A/'static-features.json');plan=read(HERE/'plan.json')

def write(name,text):
 with (HERE/name).open('x') as f:f.write(text)
header='| Protocol / cohort | Runs | Median energy CV % | Median E3/E1 | Median T3/T1 | Max read-gap % |\n|---|---:|---:|---:|---:|---:|\n'
for k,v in summary.items():header+=f"| {k} | {v['runs']} | {v['energy_cv_percent']['median']:.4f} | {v['energy_round3_round1']['median']:.6f} | {v['pipeline_round3_round1']['median']:.6f} | {v['gap_percent']['max']:.6f} |\n"
chronology=[]
for key in summary:
 ds,cohort=key.split('::');rs=[r for r in rows if r['dataset']==ds and r['cohort']==cohort]
 ordered=[]
 for r in rs:
  o=read(ROOT/r['energy_file']);ordered.append((o['entry']['sequence_index'],r))
 ordered.sort(key=lambda x:x[0]);decreases=[];overlaps=[]
 for (_,a),(_,b) in zip(ordered,ordered[1:]):
  if b['raw_start']['energy_mj']<a['raw_end']['energy_mj']:decreases.append([a['run_id'],b['run_id']])
  if b['raw_start']['read_before_ns']<a['raw_end']['read_after_ns']:overlaps.append([a['run_id'],b['run_id']])
 chronology.append({'dataset':ds,'cohort':cohort,'between_job_counter_decreases':decreases,'between_job_clock_overlaps':overlaps,'identity_pairs':sorted({(r['raw_start']['device_uuid'],r['raw_start']['driver_version']) for r in rs}),
  'ordered_runs':[{'sequence_index':i,'run_id':r['run_id'],'round':r['repeat_index'],'model':r['model'],'batch_size':r['batch_size'],'start':r['raw_start'],'end':r['raw_end'],'energy_j':r['energy_j'],'pipeline_s':r['pipeline_s'],'quotient_w':r['quotient_w']} for i,r in ordered]})
save(A/'chronology.json',chronology)
write('ENERGY_ANOMALY.md','''# NVML energy anomaly: saved-record audit

All 780 GPU main runs were reconstructed from their original outcome and raw inference files. For every run, (end_mJ − start_mJ)/1000 matches recorded joules, image normalization matches, read endpoints bracket the synchronized pipeline, and pipeline anchors match saved wall time. There were no failed within-run accounting checks. This is arithmetic/temporal contract verification, not sensor calibration or proof of counter continuity between reads.

'''+header+'''
Each CV is the sample standard deviation of the three repeat energies divided by their mean; reported medians are over matched model/batch conditions. Ratios are paired by the same model and batch. `chronology.json` retains sequence order, raw endpoint values, read times and identity pairs. It reports between-job counter decreases and clock overlaps without repairing them. No intra-window cadence, driver reload log or hidden wrap information can be recovered from two endpoints.

Historical short runs process 300 occurrences on a 100-image panel (3 cycles), warm-up 40 images; historical long runs process 12,000 (120 cycles), warm-up 40. Both use batches 1/2/4. Large runs use a 128-image panel, 12,288 occurrences (96 cycles), warm-up 256, batches 8/16/32/64. Warm-up and measured counts are image occurrences; the plan stores corresponding batch iteration counts. All use four CPU threads, FP32 without autocast or TF32, synchronous transfer and completion, and fresh workers. Large protocols also differ in panel/work/warm-up, so a short/long/large difference is not an isolated causal batch experiment. No laptop temperature admission or forced cooldown applies.

For the old 240 large runs, per-round median E/pipeline quotients are 58.743, 61.715 and 125.904 J/s; summed pipeline times are 2725.626, 2729.966 and 2729.854 s. These are counter-difference/pipeline-duration quotients, not validated instantaneous or exact same-window average physical power. Boundary temperatures span 42–65 °C, median 58 °C; the later six-model large cohort spans 44–63 °C, median 58 °C. Three boundary temperatures do not exclude transient heating or throttling. Narrower thermal ranges do not establish thermal causality.

The old large-window maximum read-gap fraction is only 0.09684%; this does not support an ordinary interval-length mismatch as an explanation of a roughly 112% paired energy increase. However, read timestamps bracket API calls, not the sensor's internal accumulation/update time. Unknown counter update latency, hidden source semantics or external work are not excluded. Without a measured power bound, a small gap alone is not a mathematical proof about every possible transient contribution. No subtraction, time shift, factor-of-two repair, round removal or reweighting is justified.

The separate 12-run ResNet18 batch-8 diagnostic was also retained. Its energy CV is 7.283%; it contains pre/post nvidia-smi power, SM/memory clocks, P-state, utilization, memory usage, temperature and process snapshots in the observer arm. These are boundary-only observations. Its E/T quotient range (108.61–145.75 J/s) and after-work API power (62.63–64.70 W, read roughly 18–33 ms after work) belong to different temporal windows. The old diagnostic does not contain a synchronized power trace. On Ampere GA10x NVIDIA documents `nvmlDeviceGetPowerUsage` as a one-second average; treating such snapshots as instantaneous endpoint truth would be incorrect. See SOURCES.md.

Main-campaign GPU clock, P-state, power draw, utilization, clock-event mask, other-process activity and memory traffic were not recorded throughout the measured interval. `power_context_before/after` in main outcomes is host context, not a GPU trace. No existing Nsight report was located in the project's artifacts/docs inventory. A later stable six-model campaign cannot establish what state produced the earlier anomaly. Architecture, acquisition date, sequence and source state are confounded across cohorts.

Hypotheses still open: source update/averaging behavior; driver/counter state; unobserved competing device work; power-management/clock-state differences; interval/domain mismatch. Ordinary arithmetic normalization was checked and did not explain the discrepancy. Thermal, DVFS, cache or a driver bug is not a demonstrated cause. The new observer controls and same-window buffered reads can test repeatability and API consistency, but independent physical-domain validation remains a separate instrument study. All 312 large-GPU energy records remain preserved and ineligible under the existing V7 policy; this audit changes no eligibility rule.
''')
t='''# GPU architecture and prediction error comparison

These are descriptive re-tabulations of frozen forecasts, not fits or feature selection. V6 six-model timing forecasts were sealed before those measurements. The same six energy labels were already known for V7, hence the V7 cohort remains reserved retrospective, not new blind validation.

| Architecture | Short pipeline MAPE % | Long pipeline MAPE % | Large pipeline MAPE % |
|---|---:|---:|---:|
'''
models=['convmixer_1024_20_ks9_p14','res2net50_26w_4s','xception41','repvgg_a0','mobileone_s0']
for m in models:
 vals=[st.mean(r['absolute_percentage_error'] for r in errors if r['model']==m and r['dataset']==ds and r['target']=='pipeline_ms_per_image') for ds in ['gpu_short','gpu_long','gpu_large']]
 t+='| '+m+' | '+' | '.join(f'{x:.3f}' for x in vals)+' |\n'
t+='''
Only primary frozen V6 variants enter this table; full forward and pipeline per-batch comparisons are in `v6-errors.json`. MobileOne is included in saved-data comparison but not silently added to the five-model first profiling stage.

| Architecture | MACs/image | Static conv calls | Static linear calls | Depthwise calls | FP32 parameter bytes | Logical activation visits/image |
|---|---:|---:|---:|---:|---:|---:|
'''
for m in models+['convnext_tiny']:
 f=next(r['features'] for r in features if r['model']==m)
 t+='| '+m+' | '+' | '.join(str(f[k]) for k in ['total_macs_per_image','conv_calls','linear_calls','depthwise_calls','fp32_weight_storage_bytes','logical_activation_visits_per_image'])+' |\n'
t+='''
Static comparison across all supported GPU batches is preserved in `static-features.json`, including pointwise/depthwise/grouped fractions, logical intensity, batch amortization, operator depth and other existing V6 descriptors. Those quantities describe saved graphs; static call counts are **not measured CUDA kernel counts**. MAC totals cover the defined Conv/Linear rule, not full execution FLOPs. Logical visits, one-weight-read storage and their intensity ratio are not measured DRAM bytes, cache misses, peak memory or a hardware roofline.

ConvMixer combines repeated spatial depthwise and pointwise operations, Res2Net50's graph includes split/branch operations, Xception41 has many separable operations, and ConvNeXt has a high spatial linear-MAC fraction. These graph descriptions suggest contrasts to test, not measured efficiency rankings. RepVGG and MobileOne must use their accepted checkpoint topology; no deploy-time branch fusion/reparameterization is applied. Both Xception41 and ConvMixer have depthwise operations but very different saved errors, so the presence of depthwise operations alone is insufficient explanation.

V7 ConvNeXt is a distinct, demonstrated statistical extrapolation failure: in its held-family fold, linear-MAC fraction is 0.934236 versus training maximum 0.0768404 (about 53.74 training SD). The automatic selector chooses Elastic Net preset 1; batch-1 energy predictions are 443.21887 J/image (short) and 1099.48615 J/image (long), versus 0.419434 and 0.415651 observed labels. The archived coefficient-contribution and valid finite-exponential checks support an extrapolation diagnosis; they do not establish a CUDA kernel or sensor cause. No clipping or feature repair is applied. `extreme-errors.json` retains all registered extreme diagnostics; `v7-errors.json` retains all selected-method comparisons, including failures and successful alternatives. Better physics/hybrid outcomes are not evidence that their assumed terms are literal measured hardware components.

Missing execution information: actual kernel names/counts and launch sizes, cuDNN implementation/workspace, CPU dispatch gaps, transfer sizes/durations and overlap, tensor layout/reorders, achieved SM/DRAM throughput, occupancy/register/shared-memory limits, cache behavior, measured DRAM traffic and selected warp stall indicators. Runtime clock/temperature/P-state observations are also absent inside old measured windows. Operator fusion, launch-bound versus bandwidth-bound behavior, layout cost and occupancy limitations remain hypotheses. No causal claim follows from a static feature/error correlation. Systems supplies execution structure first; bounded Compute collections then test a specific remaining efficiency question. All profiler-derived features would be telemetry-augmented explanatory data and must remain separate from the current static-only models.
'''
write('ARCHITECTURE_ERRORS.md',t)
write('REPORT.md','''# GPU measurement and profiling audit: preparation complete, execution blocked pending review

The saved-record audit covers **780 GPU main runs**: short 234, long 234 and large 312, across twenty historical and six additional CNNs. It also reviews the separate twelve-run counter diagnostic, frozen V6 timing comparisons, V7 energy predictions and V17 provenance. No CNN, benchmark, profiler collection, regression fit, software installation or device-setting write was performed. Existing raw files, checkpoint topology, V1–V7 models and V17 remain unchanged.

## A. Can existing records identify the source of high energy variation?

**No.** They verify accounting, normalization, identities and call/pipeline envelopes, and distinguish a repeat-linked energy change from nearly constant runtime. They do not record the internal sensor update window or simultaneous power/clock/P-state/process traces. The old large campaign's median CV is 45.082%, E3/E1 2.11590 and T3/T1 1.001153; the later six-model large cohort's median CV is 1.297%. These differences do not identify a hardware/driver cause. Boundary duration alone is a weak explanation given the small recorded gaps, but internal accumulation latency remains unknown. See [ENERGY_ANOMALY.md](ENERGY_ANOMALY.md).

## B. What hardware information is missing for architecture errors?

Actual kernel counts/types and launch overhead, CPU/GPU timeline, host-to-device transfers and layout work, achieved SM/DRAM throughput, DRAM bytes, L1/L2 behavior, occupancy/resource limits and selected warp stalls. Static operators are not kernels and logical visits are not traffic. ConvMixer's roughly 41–43% pipeline errors and MobileOne's roughly 29–31% small-batch errors are observed; a launch/cache/occupancy cause is not. ConvNeXt's extreme V7 failure is already supported as statistical feature extrapolation, separately from unmeasured GPU behavior. See [ARCHITECTURE_ERRORS.md](ARCHITECTURE_ERRORS.md).

## C. What is the minimum controlled new study?

Start with **12 paired observer controls**: ConvNeXt and ConvMixer, batch 8, three off/on pairs each. Review overhead and time-aligned same-driver power/counter consistency. Then approve **five Systems traces at batch 1**, one per requested architecture, beginning with one trace to bound cost/size. Only if a specific unresolved efficiency question remains, approve **one kernel-filtered Compute collection** using locally queried supported metrics. Five optional batch-8 Systems contrasts and other Compute jobs are reserved follow-ups, not an automatic sweep. See [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md).

## Readiness and limitations

Python syntax and device-free tests are verified; the complete workload contract, checkpoint/image/source hashes and explicit opt-in job launcher are prepared. SQLite and raw Compute CSV analysis preserve missing schema/metrics as unavailable. Preparation uses a separate research folder and separate output roots; no historical result is overwritten or folded into a model. New numeric observations remain absent.

This execution context exposes CPU PyTorch, no working driver query, no nsys/ncu installation and restricted profiling-counter policy. The worker intentionally refuses CPU fallback or a silently changed CUDA/driver environment. Architecture support is documented by NVIDIA, but **local metric availability and real CLI collection are unverified**. The six-model timm package is already staged and pinned; global `timm` absence does not require installation. No current V17 prose or Word formatting changed.

[README.md](README.md) provides read-only environment checks, conditional installation requirements, capability inventory, command generation and post-collection analysis. [SOURCES.md](SOURCES.md) separates primary documentation from project evidence and inherited literature scopes. `verification.json` and `plan-seal.json` record device-free checks and pinned plan identity. `source-hashes.json` in the analysis output links the 1,572 source files used in the audit. Plan drafts are retained as preparation history, not executable accepted plans.

Next action is to compare the read-only GPU/CUDA checks in the owner's normal laptop terminal, resolve environment/tool access separately, then request/record approval for the 12-control stage. Do not run the printed profiler commands as a batch. None of these diagnostics guarantees recreating the historical anomalous state; independent physical calibration is still unavailable. Future V8 research may use the resulting explanations only after a separately registered data/feature/validation design.
''')
print('Reports generated')
