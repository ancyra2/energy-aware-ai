"""Write evidence-linked research deliverables without touching the thesis."""
from common import *

def load(n):return json.loads((OUT/n).read_text())
def write(n,s):
    with (DOC/n).open('x') as f:f.write(s.rstrip()+'\n')
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
        ['| '+' | '.join(str(x) for x in row)+' |' for row in rows])+'\n'
def fmt(x,d=4):return 'unavailable' if x is None else f'{x:.{d}f}' if abs(x)<1e5 else f'{x:.3e}'
def main():
    h1=load('h1-gpu-raw-replay.json');h2=load('h2-residuals.json');h3=load('h3-existing-feature-comparisons.json')
    h4=load('h4-decisions.json');h5=load('h5-mission-and-accuracy.json');h6=load('h6-reliability.json')
    q7=load('q7-rank-reversals.json');q10=load('q10-thermal.json');ex=load('h2-convnext-extrapolation.json')
    figures=load('figure-manifest-final.json')
    primary=lambda p,co:next(r for r in h2['metrics'] if r['protocol']==p and r['cohort']==co and r['method']=='V8_joint')
    decision=lambda p,m:next(r for r in h4['methods'] if r['protocol']==p and r['method']==m)
    rows=lambda p,co,method='V8_joint':[r for r in h2['architectures'] if r['protocol']==p and r['cohort']==co and r['method']==method]
    headers='''# V19 Energy Aware Scientific Findings Investigation

Date: 13 November 2026. This is an outcome-aware investigation of existing
evidence, not a new prospective hypothesis registration. No CNN was executed,
no energy predictor was fitted, and no historical artifact or V19 was changed.

The contribution is organized as energy-aware evaluation, platform-specific
prediction, and bounded decision support. The Earth-observation classification
task supplies mission context. Space environment, spacecraft energy, flight
qualification and complete mission feasibility were not simulated or validated.

## Evidence and analysis design

The current comparison contains forty matched checkpoint identities per protocol,
with thirty-two development CNNs in eighteen families and eight original test
CNNs. Intel, SHORT300 and Pi have 96 development and 24 test condition means at
batches 1/2/4. LONG has 128 and 32 at batches 8/16/32/64. Three real repeats form
each mean: 520 means and 1,560 distinct runs overall. SHORT300 has 300 measured
occurrences per run; LONG has 12,288. Their panels and warm-up also differ.

Original frozen test energy forecasts retain their documented pre-acquisition
status. Prior architecture/static/other-platform exposure remains disclosed.
Later Pi GP and feature research remain retrospective. Development scores are
family-excluded predictions, not apparent training fit. The development joint
procedure can choose a different route in each fold. It must not be relabeled
as one fixed candidate's development score simply because that candidate won
the final full-development selection.

Pi values are conditional PowerJoular software estimates. Intel values are RAPL
package-0 counter labels. GPU values are NVML device-counter labels. They are
not physically interchangeable whole-device energy. The nominal NVML power
integral is a second same-driver observation, not independent physical truth.

Scores use original J/image units. R2 = 1 - SSE/SST, with SST calculated on the
same evaluated labels. All negative scores and all architectures are retained.
No p-values, confidence intervals, outlier deletion or test-tuned thresholds
are introduced. Architecture and family summaries prevent treating batches or
repeats as additional independent CNNs. Correlations remain descriptive.

The new decision policies and workload scenarios are retrospective analyses.
They do not retroactively become preregistered forecast or deployment tests.
Sources and exact identities are recorded in the stage source manifests.
'''
    text=headers+'\n## Original paired development and test results\n\n'
    text+=table(['Protocol','Development R2','Test R2','Test MAE J/image','Test MAPE %'],[
        [LABEL[p],fmt(primary(p,'development')['r2']),fmt(primary(p,'test')['r2']),fmt(primary(p,'test')['mae']),fmt(primary(p,'test')['mape_percent'],2)] for p in ['intel','g_long','g_short','pi']])
    text+='\nPi MAE has software-estimated units. These values reproduce V19 Table 3.95.\n'

    text+='''
## H1 GPU SHORT energy prediction failure

**Question and hypothesis.** Does the SHORT protocol's batch/window regime
explain its poorer energy prediction? An operational null is no repeatability
or model-error difference between the recorded regimes. The alternative is a
protocol-dependent difference. This is not a randomized causal test: batch,
duration, panels, warm-up, chronology and trained procedures differ.

**Dataset and method.** All 360 SHORT and 480 LONG runs were replayed from saved
inference JSON, outcome endpoints, observer traces and available API logs. Counter
energy was reconstructed as (end_mJ-start_mJ)/1000 and divided by each run's
image count. Pipeline time came from monotonic anchors and matched saved wall
time. Nominal power integrals were independently recomputed using read-envelope
midpoints and linear/trapezoid integration, with no extrapolation or scaling.
All 280 GPU means were reconstructed from their three actual repeats. All
available API logs retained two endpoint energy calls and no interval energy
polling. No counter jumped backward within a replayed run.

**Numerical results.**

'''
    text+=table(['Protocol/cohort','Energy CV median %','Time CV median %','Run duration median s','Counter/integral median'],[
        [LABEL[p]+' '+co,fmt(h1['summary'][p][co]['energy_cv']['median'],2),fmt(h1['summary'][p][co]['time_cv']['median'],2),fmt(h1['summary'][p][co]['duration_s']['median'],3),fmt(h1['summary'][p][co]['counter_integral_ratio']['median'],3)]
        for p in ['g_short','g_long'] for co in ['development','test']])
    text+='''
The ratio measures source disagreement, not a correction factor. The paired
forty-CNN comparison also retains SHORT's longer per-image pipeline time,
while its total measured window is shorter. Increasing small-batch cost does
not by itself imply a low R2; a stable relationship could be learned.

The archived SHORT12000 single-pass study is a useful contrary observation.
It kept batches 1/2/4 but used 12,000 images and one observation per cell. Its
saved development primary R2 was '''+fmt(h1['summary']['short12000_single_pass']['metrics']['r2'])+'''. It therefore does not support the claim that
lengthening the window necessarily repairs prediction. This is not a clean
duration experiment: repeat count, sessions and selection context differed.
Its n=1 does not establish per-cell stability and is never pooled with SHORT300.

'''
    text+=table(['Protocol/cohort','SSE','SST','SST / conditions','SSE / SST'],[
        [LABEL[p]+' '+co,fmt(primary(p,co)['sse']),fmt(primary(p,co)['sst']),fmt(primary(p,co)['target_variance']),fmt(primary(p,co)['sse']/primary(p,co)['sst'])]
        for p in ['g_short','g_long','pi'] for co in ['development','test']])
    text+='''
SHORT test targets span a narrower absolute energy scale than its development
targets. Its negative R2 still reflects genuine forecast error relative to that
spread. Lower variance alone is not a complete explanation. The saved selector's
development error concentration and test overprediction provide additional
evidence in H2. One decrease between retained LONG runs is preserved; those
runs span different acquisition sessions. It is not an in-run accounting failure
and is not silently corrected. SHORT had no such decrease in this retained set.

**Interpretation and contrary evidence.** Higher SHORT energy variability and
larger counter/integral disagreement support a source/window concern. Stable
timing and the failed longer-window single-pass study contradict an explanation
based solely on per-image duration or a guaranteed duration benefit. The
ConvNeXt extrapolation explains a large component of development squared error
mathematically, without explaining the physical counter behavior.

**Limitations and status.** The observations establish different recorded
regimes. The exclusive causal attribution to small batch, low GPU utilization,
measurement noise or sensor averaging remains **inconclusive**. A matched
factorial experiment is specified in FUTURE_CONTROLLED_EXPERIMENT.md and was
not executed. Thesis contribution: separate acquisition validity, architectural
extrapolation and target-distribution effects instead of attributing all failure
to one GPU mechanism. Figure 01 visualizes the repeatability contrast.
'''

    text+='''
## H2 Architecture-specific energy prediction failures

**Question and hypotheses.** Are errors uniformly spread across architectures
(descriptive null), or concentrated in specific architectures/families? Is a
difficult architecture necessarily difficult on every platform? No sampling
null distribution or significance test is justified from dependent conditions.

**Dataset and method.** Recompute all original saved method metrics, then examine
primary development and test residuals per architecture, including all batches.
Report MAE, MAPE, signed error and share of total SSE. Aggregate family MAPE from
architecture means. Relate errors to MACs, parameters, logical bytes, operator
fractions, graph descriptors and observed duration. Observed duration is a
diagnostic variable, not an added static forecast input. Full associations and
cross-platform error correlations are in h2-residuals.json.

**Numerical results.** The four leading SSE contributors in each original
evaluation are listed below; absolute energy scale affects these shares.

'''
    text+=table(['Protocol/cohort','Leading four architectures','Combined SSE share %'],[
        [LABEL[p]+' '+co,', '.join(name(r['model']) for r in sorted(rows(p,co),key=lambda r:r['sse'],reverse=True)[:4]),
         fmt(sum(r['sse_share_percent'] for r in sorted(rows(p,co),key=lambda r:r['sse'],reverse=True)[:4]),2)]
        for p in ['pi','intel','g_short','g_long'] for co in ['development','test']])
    text+='\nThe original Pi concern is confirmed in absolute and relative error:\n\n'
    focus=['resnet34','res2net50_48w_2s','cspresnet50','dla34']
    text+=table(['CNN','Pi test MAPE %','Intel test MAPE %','SHORT test MAPE %','LONG test MAPE %','Pi SSE share %'],[
        [name(m)]+[fmt(next(r for r in rows(p,'test') if r['model']==m)['mape_percent'],2) for p in ['pi','intel','g_short','g_long']]+[fmt(next(r for r in rows('pi','test') if r['model']==m)['sse_share_percent'],2)] for m in focus])
    a=next(r for r in rows('g_short','development') if r['model']=='convnext_tiny');de=ex['decomposition'][0]
    text+=f'''
SHORT ConvNeXt Tiny alone contributes {a['sse_share_percent']:.2f}% of development
SSE. In its excluded-family context, the joint procedure selected B_F4_1, not the
final all-development C_sum route. At b1, its saved prediction is
{de['predicted']:.4f} J/image against an observed {de['actual']:.4f}. Replaying the
saved equation attributes {de['components']['linear_macs']:.4f} J/image to its
Linear-MAC term. Linear MACs are {de['linear_macs_to_training_max']:.2f} times
the training maximum although total MACs remain within the training range.
These are statistical equation contributions, not measured layer energies.
The other batches and all remaining components are retained in
h2-convnext-extrapolation.json. No refit or data deletion was performed.

**Interpretation.** Error concentration is **supported** in these records.
Platform-independent architectural difficulty is **not supported as a universal
rule**: ResNet34 has large Pi relative error but much smaller LONG/Intel error.
SSE overlap alone cannot establish a shared failure mechanism, because larger
energy targets contribute more absolute squared error. Aggregate compute can
hide an unusual operator mixture. The correlations do not identify cache,
DRAM, launch, utilization or frequency causality.

**Limitations and thesis contribution.** Thirty-two development and eight test
architectures limit diversity. Outer folds use different trained procedures;
test architecture errors come from the one final predictor. The known test
outcomes motivated later research and are not fresh confirmation for new
explanations. Figures 02, 03 and 10 make the failures traceable without turning
statistical components into physical operator measurements.
'''

    text+='''
## H3 Which static features explain energy

**Question and hypotheses.** Is aggregate MAC count sufficient, or do additional
static descriptors improve held-family prediction? Any claim of improvement is
limited to a saved procedure and evaluation design. No new candidate is selected
from test performance.

**Dataset and method.** Reuse original 18-family development predictions and the
original test forecasts for the saved F0/F1/F2/F3, nonnegative and residual routes.
Reuse Pi's existing nested feature comparisons and log-log OLS evaluations.
No model is refitted. F1/F2/F3 are compact eight-term representations of different
information, not progressively larger vectors. The later Pi ablation explicitly
uses three, six and nine inputs. A matched MAC-only evaluation is available for
Pi; missing Intel/GPU MAC-only fits are not invented.

**Numerical results.** Original-unit Pi log-log OLS results:

'''
    ll=h3['pi_loglog']
    text+=table(['Saved log predictors','Development R2','Retrospective eight-CNN R2'],[
        [k,fmt(ll['development'][k]['r2']),fmt(ll['retrospective_test'][k]['r2'])] for k in ['log_mac','log_mac_memory','log_mac_memory_batch']])
    text+='\nSelected direct Pi GP representations under the saved development procedures:\n\n'
    text+='The compact three inputs are log total MACs, log amortized logical-byte proxy\nand log batch size. They are static/operational inputs; observed execution time\nand temperature are not required by this direct predictor.\n\n'
    text+=table(['Representation','Development R2','Retrospective eight-CNN R2','Test MAE, estimated J/image'],[
        [r['method'],fmt(r['development']['r2']),fmt(r['retrospective_test']['r2']),fmt(r['retrospective_test']['mae'])]
        for r in h3['pi_feature_routes'] if r['method'] in ['direct::base_3::gaussian_process','direct::operator_6::gaussian_process','direct::graph_9::gaussian_process']])
    text+='\nOriginal feature/procedure comparisons, preserving each procedure’s paired scores:\n\n'
    mm=h3['original_methods'];show=['V8_F0_control','V8_F1','V8_F2','V8_F3','V8_B_nonnegative','V8_C_hybrid','Physics_pair']
    text+=table(['Protocol','Procedure','Development R2','Original test R2'],[
        [LABEL[p],method,fmt(next(r for r in mm if r['protocol']==p and r['cohort']=='development' and r['method']==method)['r2']),
         fmt(next(r for r in mm if r['protocol']==p and r['cohort']=='test' and r['method']==method)['r2'])]
        for p in ['pi','intel','g_short','g_long'] for method in show])
    text+='''
**Interpretation.** MAC-only sufficiency is **not supported on the saved Pi
comparison**. Additional logical-byte and batch information improves that
particular OLS procedure. Richer features do not uniformly improve family
generalization: Pi graph GP has a higher known-eight score but substantially
lower grouped development R2 than compact GP. Extrapolation, correlated features,
limited family diversity and procedure regularization are plausible explanations.
They are not isolated causes. H2 provides a concrete saved-equation extrapolation.

**Limitations and thesis contribution.** The memory descriptor is logical, not
physical traffic. Feature exponents and coefficients are associations, not energy
shares. A method's higher retrospective test score is not a new independent model
selection rule. Platform-specific representation is supported over a universal
feature winner. Full saved comparisons remain in h3-existing-feature-comparisons.json.
'''

    text+='''
## H4 Prediction accuracy versus decision utility

**Question and hypotheses.** Must better R2/MAE/MAPE produce lower configuration
regret? The universal implication can be examined with counterexamples, without
a significance test across correlated method aliases.

**Dataset and method.** Use all frozen original eight-CNN forecast vectors.
Score each method, Spearman rank of architecture-average energy, top-three
overlap, architecture-average selection regret, global model/batch regret and
mean per-architecture batch regret. Original batch near-ties retain the archived
largest-batch rule at relative/absolute tolerance 1e-12. All 768 original local
method/model batch decisions are reproduced. New model/global exact ties use
lexical architecture then smaller batch. Constant-prediction baseline ties are
explicitly arbitrary; changing the new tie policy could change their model choice.
Exact duplicate forecast vectors are deduplicated only for plotting.

**Numerical results.**

'''
    text+=table(['Protocol/method','R2','MAE','MAPE %','Architecture rho','Mean batch regret %','Global cell regret %'],[
        [LABEL[p]+' '+method,fmt(decision(p,method)['r2']),fmt(decision(p,method)['mae']),fmt(decision(p,method)['mape_percent'],2),
         fmt(decision(p,method)['architecture_rank_spearman']),fmt(decision(p,method)['batch_regret_percent'],2),fmt(decision(p,method)['global_cell_regret_percent'],2)]
        for p,method in [('intel','V8_joint'),('g_long','V8_joint'),('g_short','V8_joint'),('pi','V8_joint'),('pi','Pi_GP3_retrospective')]])
    text+='''
All four original primary predictors select MobileNetV4 Conv Small as the lowest
architecture-average energy within their eight-CNN candidate sets, matching the
observed oracle. Their original global model/batch choices also match the
observed minimum. This does not mean absolute energy is accurate: SHORT's R2 is
negative while its architecture rank correlation is high. Rank can survive
systematic positive bias.

The original Intel/LONG/SHORT batch choices all equal always-largest, with mean
regret 1.6628%, 6.6594% and 1.8653%. Original Pi also chooses b4 for all eight,
with mean regret 17.1399%. The later Pi GP improves mean batch regret to 3.7631%
but its global chosen cell is MobileNetV4 b1, costing 9.3572% above the observed
MobileNetV4 b4 minimum. Original Pi had zero global-cell regret. Higher R2 thus
coexists with improvement for one decision metric and deterioration for another.

The constant training median cannot rank architectures: Spearman is undefined,
not zero, for tied forecasts. Its new architecture-average regret is reported
with the stated tie rule in h4-decisions.json. Under the original largest-batch
tie convention it ties the primary's batch regret even when its energy R2 is
poor. This is a useful simple-rule control, not evidence of predictive skill.

**Accuracy constraints.** The verified local Pi accuracy panel concerns eight
historical development checkpoints, not the original independent test eight.
Measured-cost accuracy/latency screens are provided under Q8/H5. They do not
become an independent accuracy-constrained forecast-policy validation. Pooling
different outer-fold models into a production architecture selector is avoided.

**Status and thesis contribution.** The universal accuracy-to-decision implication
is **contradicted by these descriptive counterexamples**. Model-average ranking,
batch regret and constrained application success are different objectives.
Selection is bounded to the available candidates and source labels; no broader
optimality or physical savings claim follows. See Figure 04.
'''

    text+='''
## H5 Mission-oriented Edge AI feasibility

**Question and hypotheses.** Does at least one evaluated configuration satisfy
a declared hypothetical processing requirement? The operational null is no
feasible candidate under that assumption; this is an arithmetic screen, not a
sampling hypothesis test or a flight feasibility decision.

**Dataset and method.** Use recorded warmed pipeline means and throughput
reciprocals. A assumes periodic 0.1 image/s, batch one and a 5 s mean-service
deadline. B assumes periodic 10 image/s, full batches and a 0.25 s mean-response
proxy. For per-image service t and batch b, require lambda*t < 1 and estimate
response as (b-1)/(2*lambda)+b*t. The collection term is separate from processing.
C assumes 1,024 ready occurrences and a 60 s budget, with observed fastest batch.
The scenarios are explicit assumptions, not supplied mission requirements.

**Numerical results.**

'''
    text+=table(['Protocol','A sparse feasible / 40','B streaming feasible / 40','C backlog feasible / 40'],[
        [LABEL[p]]+[str(next(r for r in h5['scenario_counts'] if r['protocol']==p and r['scenario']==s)['feasible']) for s in ['A_sparse','B_stream','C_backlog']]
        for p in ['pi','intel','g_short','g_long']])
    text+='''
LONG has no batch-one candidate for A and its smallest full batch waits too long
for B. Its zeros therefore describe the chosen grid/policy, not inability of the
GPU to process a sparse image. SHORT provides small-batch GPU alternatives.
Within Pi's verified accuracy subset, MobileNetV3 Small combines 98.00% aggregate
accuracy with 26.63 ms recorded mean b1 pipeline time. This supports a bounded
computational candidate under the assumptions, not environmental suitability.

**Limitations.** Recorded cost is assumed representative and constant when scaled.
Mean continuous-pipeline time is not cold single-request latency, p95/p99 or
worst-case response time. The queue expression assumes periodic arrivals, full
batches, no timeout, no overlap and no extra queue beyond the load condition.
Cold start, communication, storage, power transitions and sustained thermal
behavior are unvalidated. Image occurrences are EuroSAT patches, not complete
satellite frames. The laptop CPU/RTX and Pi are not claimed space-qualified.
No mass, protected system cost, physical power or reliability number is invented.

**Status and thesis contribution.** Computational adequacy is **conditional on
the explicit assumptions**. Pi adequacy can change from forty candidates to
thirteen to six as the workload/response requirement changes. This makes task
requirements more informative than a universal device winner. Accuracy-constrained
screens apply only to verified local Pi b1 evidence. See Figure 06.
'''

    text+='''
## H6 Reliability and out-of-distribution architectures

**Question and hypotheses.** Does greater static distance from training families
associate with greater prediction error? The descriptive null is no monotonic
association; a positive association is an exploratory alternative, not a
validated alarm or calibrated predictive interval.

**Dataset and method.** Analyze development first. Use one b1 static row per
architecture, keeping each target architecture's entire family outside its
distance reference. Standardize only using those training architectures. Two
fixed coordinate sets are evaluated: log MAC/log amortized bytes (2D), and those
plus depthwise/pointwise/Linear fractions, log1p kernel area/path depth/split+cat
counts (8D). Nearest Euclidean distance is divided by sqrt(d). Constant training
coordinates use scale one. Report both 32-architecture and 18-family summaries.
No cutoff, feature subset, warning threshold or uncertainty calibration is tuned
using test outcomes. Known-eight distances are archived descriptively only.

**Numerical results.** Original primary development distance/error Spearman rho:

'''
    text+=table(['Protocol','Compact2 architecture rho','Operator/graph8 architecture rho','Operator/graph8 family rho'],[
        [LABEL[p]]+[fmt(next(r for r in h6['associations'] if r['protocol']==p and r['cohort']=='development' and r['method']=='V8_joint' and r['representation']==rep)[key])
         for rep,key in [('compact2','architecture_spearman'),('operator_graph8','architecture_spearman'),('operator_graph8','family_spearman')]] for p in ['pi','intel','g_short','g_long']])
    text+='''
LONG has the clearest positive association in this fixed exploratory signature.
Other original protocols have weaker associations. Operator-range extrapolation
is concrete for ConvNeXt Tiny's saved cost equation, but distance is not a
universal reliability score. The original local test forecast range checks
reported no warnings in all 80 Intel/GPU cells despite the severe SHORT bias.
The Pi forecast file inspected here does not expose that warning field, so Pi
warning coverage is unavailable rather than silently counted as zero.

**Uncertainty and limits.** No calibrated prediction intervals or independently
validated uncertainty detector are available from these inspected records.
Distance/error association, coordinate-range warnings and posterior uncertainty
are not interchangeable. A future detector needs a DEV-only rule and genuinely
untouched architecture costs. Family correlations use eighteen groups and remain
descriptive. Extreme distances partly reflect limited coordinate variation.

**Status and thesis contribution.** LONG's exploratory association is **supported
within these records**; a general validated reliability detector is **not
established**. Figure 08 and the full coordinate/distance records document both
positive and weak evidence without tuning a favorable known-test cutoff.
'''

    text+='''
## Q7 Energy ranking reversals

**Question and hypotheses.** Does source-labelled architecture order stay the
same across platforms? An unchanged ordering would have no strict reversed pairs.

**Method and results.** All forty checkpoint identities are compared at each
common b1/b2/b4 condition, with rank one the lowest. A reversed pair is also
checked against both observed three-repeat ranges. These ranges are not
confidence intervals. No inference treats the 780 pairs as independent samples.

'''
    text+=table(['Batch','Pair','Spearman rho','Reversed / 780','Repeat-range separated reversals'],[
        [r['batch'],LABEL[r['first']]+' / '+LABEL[r['second']],fmt(r['spearman']),r['reversed_pairs'],r['repeat_range_separated_reversals']]
        for r in q7['common_batch_pairs']])
    text+='''
At b1, DLA34 is lower than ResNet34 on Intel, but higher on Pi. The observed
repeat ranges are disjoint in both domains. Thus even accounting descriptively
for these repeats, invariant order is contradicted. Operator/backend efficiency,
cache behavior, batching and estimator/source responses are possible contributors,
not isolated causes. LONG rank comparisons additionally change the batch grid
and workload and cannot identify a hardware-only effect. Thesis contribution:
platform-specific ranking and the limits of a universal CNN energy list. Figure 07.
'''

    text+='''
## Q8 Accuracy and energy trade-offs

**Question and hypothesis.** Is the highest-accuracy checkpoint necessarily the
appropriate constrained choice? Compare accuracy/estimated-energy Pareto dominance
on the verified eight Pi CPU FP32 b1 checkpoints, not all forty or other devices.

**Method.** Maximize saved full-test accuracy and minimize observed conditional
mean cost. No unverified accuracy is imputed. Costs and classification have
different collection dates/panels. Point-estimate dominance is descriptive and
does not establish statistical significance of a small accuracy difference.

**Results.**

'''
    text+=table(['CNN','Accuracy %','Estimated J/image','Mean pipeline ms/image','Accuracy/energy Pareto'],[
        [name(r['model']),fmt(100*r['accuracy'],4),fmt(r['energy']),fmt(r['time_ms'],3),r['energy_accuracy_pareto']] for r in h5['accuracy_rows']])
    text+='''
ConvNeXt Tiny gains 0.3951 percentage points over MobileNetV3 Small, or sixteen
additional correct outputs out of 4,050. Its mean time and estimated energy are
8.41 and 5.33 times higher. Those ratios do not say whether the extra correct
outputs meet a mission-critical class requirement. Illustrative accuracy limits
97.5/98.0/98.2% and mean-service limits 0.1/0.25/5 s are screened in the JSON,
not selected to claim a new validated deployment optimum.

**Status and thesis contribution.** An accuracy/resource trade-off is **observed**.
Whether its marginal cost is justified is **application-dependent**. Geography,
class-specific loss and false negatives are not replaced by aggregate accuracy.
No universal dominance of an architecture family is asserted. Figure 05.
'''

    text+='''
## Q9 Batch efficiency and response latency

**Question and hypothesis.** Does the lowest recorded J/image automatically
satisfy a response-time requirement? The universal implication is contradicted
by full-batch accumulation under sparse arrivals.

**Method and results.** Existing SHORT minima occur at b4 for 34/40 CNNs, and
LONG at b64 for 31/40. At 1 image/s with no partial-batch timeout, b4, b32 and b64
have mean collection waits 1.5, 15.5 and 31.5 s; first-image waits are 3, 31 and
63 s. These are arithmetic consequences of the stated arrival model, not measured
queue observations. Processing and complete mission latency are separate.

**Status and limits.** The conditional trade-off is **supported analytically**;
real latency guarantees remain **unvalidated**. There is no cold-start, burst,
timeout, scheduling or p99 evidence here. Thesis contribution: report energy per
image together with throughput and response requirements instead of optimizing
an energy number in isolation. H5 states the assumptions and Figure 06 the screens.
'''

    text+='''
## Q10 Thermal boundaries and inference cost

**Question and hypotheses.** Are recorded Pi thermal boundaries associated with
cost or prediction error? A positive association would not isolate throttling.

**Dataset and method.** Reuse 360 Pi boundary records and the original predictor
errors, preserving old26/new6/test8 acquisition cohorts and the 58 C admission
rule. Three boundary records are averaged only within their actual condition.
Calculate condition-level and architecture-level correlations separately.
No within-run temperature maximum or unrecorded throttle state is invented.

**Results.** For the original eight test CNNs, pre-warm-up temperature versus
absolute percentage error has condition Pearson r 0.0008 (24 means), while the
after-measurement boundary has r 0.5676. At the eight-architecture level these
become -0.2445 and 0.7164. The data contain zero available reliable throttle
observations. Old26/new6/test8 boundaries and all energy/time associations remain
in q10-thermal.json. Recorded post-measurement maxima are not interval maxima.

**Interpretation and status.** The end-boundary association is **observed**;
temperature causing prediction failure or firmware throttling is **inconclusive**.
Duration and architecture affect both heating and errors. The narrow admission
range limits what can be learned about eliminating that rule. No protocol
change or row removal follows. Thesis contribution: preserve a precise thermal
limitation rather than claim all runs remained at 58 C. Figure 09.
'''

    text+='''
## Q11 Estimated energy per expected correct classification

**Question and definition.** With representative mean estimated energy e and
aggregate accuracy a, the ratio of expected total energy for N classifications
to expected correct count is (N*e)/(N*a)=e/a. This is an exploratory decision
summary; it is not energy measured conditional on a correct result, a retry
strategy, an expectation of a random ratio, or a class-specific mission loss.

**Data and numerical results.** Only the same eight verified Pi b1 records are used.

'''
    text+=table(['CNN','Estimated J / expected correct output','Expected correct outputs / estimated J'],[
        [name(r['model']),fmt(r['expected_energy_per_correct']),fmt(r['expected_correct_per_joule'])]
        for r in sorted(h5['accuracy_rows'],key=lambda r:r['expected_energy_per_correct'])])
    text+='''
**Status and limitations.** The ratio is **computable under the assumptions**.
Its mission value is **unestablished** without class distribution and error costs.
Separate panels supplied cost and accuracy; their joint uncertainty and covariance
are not estimated. Pi costs retain their software-estimate boundary. Figure 05
shows this alongside the Pareto comparison rather than replacing accuracy with
one universal utility number.
'''

    text+='''
## Q12 Onboard processing and communication break-even

**Question and hypothesis.** Can avoiding raw-data transmission offset the extra
cost of onboard processing? This is a system-level hypothesis, not an observation
from the present EuroSAT experiments.

**Symbolic method.** Let S be original bits, p the fraction of original data
retained for downlink, M metadata bits, e_tx the incremental communication J/bit,
and E_proc/E_store the additional physical processing/storage energy in a
consistent system boundary. With linear communication energy, onboard processing
breaks even when

`E_proc + E_store + e_tx * (p*S + M) < e_tx * S`.

Equivalently, the rejected fraction `r = 1-p` must exceed

`(E_proc + E_store) / (e_tx*S) + M/S`.

The units cancel correctly. A right-hand side above one has no feasible rejection
fraction under these assumptions. Fixed transmitter/startup/contact costs may
invalidate the linear per-bit approximation and must then be modeled explicitly.

**Available evidence.** S, p, M, communication power/rate and physical incremental
system energy were not measured for a mission here. NVML/package labels and Pi
software estimates cannot simply be inserted as whole-spacecraft E_proc. Land
cover classification accuracy does not supply a cloud-filter retention rate or
the cost of discarding a useful image. No numerical communication savings,
protected-system mass, device price or reliability probability is invented.

**Status and thesis contribution.** The break-even framework is **formulated**;
its numerical mission result is **unresolved**. It connects energy-aware AI to
onboard design without claiming completed spacecraft optimization. Relevant
NASA/ESA motivation sources are already recorded in the mission question study;
they establish context, not performance transfer to this workload.
'''
    text+='\n## Figure register\n\n'
    for fig in figures:
        text+=f"### {fig['id']}\n\n"+' '.join(fig['caption'])+f"\n\n![{fig['id']}]({ROOT/fig['png']})\n\n[Scalable SVG]({ROOT/fig['svg']}).\n\n"
    text+='''## Reproducibility and evidence limits

Scripts, source SHA-256 manifests, saved metrics, raw replay details and plot
data are retained in the versioned research/artifact directories. Original
datasets and forecast files are read-only inputs. The original V19 hash is
checked before and after the investigation. An independent verifier recomputes
scores with Decimal arithmetic, distance/rank summaries, selection regret and
scenario calculations without fitting. Figure exports were inspected visually.
All results are descriptive/explanatory or explicitly conditional. No favorable
test observation is converted into a new independent model-selection claim.
'''
    write('SCIENTIFIC_FINDINGS.md',text)

    states=[('H1','Why SHORT fails','Batch/window/source confounding; error concentration; target variance','h1-gpu-raw-replay.json','Recorded contrast supported; exclusive cause inconclusive'),
      ('H2','Architecture-specific failures','32-CNN/18-family OOF and eight-test residuals; static operator/graph records','h2-residuals.json; h2-convnext-extrapolation.json','Concentration supported; universal hard architecture rejected'),
      ('H3','Static feature sufficiency','Saved matched feature procedures; Pi log-log and GP ablations','h3-existing-feature-comparisons.json','MAC-only insufficient on Pi; universal feature winner unsupported'),
      ('H4','Prediction versus decision utility','All saved test methods, ranks, regret and simple controls','h4-decisions.json','Accuracy/utility equivalence contradicted'),
      ('H5','Task-level edge feasibility','Recorded means and three explicit workload assumptions','h5-mission-and-accuracy.json','Conditional computational feasibility only'),
      ('H6','Unreliable/OOD architectures','Training-family-only compact/operator distances; DEV errors first','h6-reliability.json','LONG association; no validated detector'),
      ('Q7','Energy ranking reversals','Common b1/b2/b4 checkpoint means and observed repeat ranges','q7-rank-reversals.json','Reversals supported; physical efficiency ordering unavailable'),
      ('Q8','Accuracy and energy trade-offs','Verified eight Pi CPU FP32 b1 accuracy/cost identities','h5-mission-and-accuracy.json','Descriptive Pareto observed; mission loss unresolved'),
      ('Q9','Batch energy and response time','Recorded minima and explicit full-batch arrival assumptions','h5-mission-and-accuracy.json','Conditional trade-off; no real latency guarantee'),
      ('Q10','Thermal behavior','360 saved Pi boundaries, acquisition cohorts and original errors','q10-thermal.json','Association observed; throttling/causality unresolved'),
      ('Q11','Energy per correct output','e/a for verified same eight Pi checkpoints','h5-mission-and-accuracy.json','Aggregate proxy only'),
      ('Q12','Processing versus communication','Symbolic same-boundary energy balance','SCIENTIFIC_FINDINGS.md Q12','Framework formulated; numerical mission result unresolved')]
    registry='''# Research Question Registry

All twelve requested questions were investigated with available records. These
are outcome-aware explanatory analyses. Null/alternative formulations and their
limitations are given in the scientific report; no manufactured p-values or
confidence intervals are attached. Each question retains independent original
test versus retrospective comparison status.

'''+table(['ID','Question','Available evidence / analysis','Output','Final evidence status'],states)+'''
The new 2D/8D reliability signatures were fixed in the explanatory analysis
specification, not selected from the eight test scores. No reliability threshold
or new energy-predictor candidate was trained. The minimal proposed experiment
is design-only. Lack of an observed field is unavailable, not a zero measurement.
'''
    write('RESEARCH_QUESTION_REGISTRY.md',registry)

    write('FUTURE_CONTROLLED_EXPERIMENT.md','''# Minimal controlled experiment proposal

Status: design only. No command, campaign, model fitting or hardware execution
is authorized by this document. The owner runs any later approved campaign.

## Question

Separate batch-size effects from total measurement-window effects in recorded
NVML device labels. This does not by itself establish physical sensor truth.

## Bounded factorial design

Use four existing checkpoints spanning the observed behavior: MobileNetV3 Small,
ConvNeXt Tiny, RegNetY 008 and ConvMixer. Cross batch sizes 4 and 32 with measured
image counts 384 and 12,288. Both counts are divisible by both batches. Reuse the
same ordered 128-image panel, cycled three or ninety-six times. Keep the same
FP32/TF32-disabled stack and fixed 256-image warm-up for all four cells. Warm-up
is divisible by both batches. These are a new explicitly registered protocol,
not silent changes to historical SHORT300 or LONG.

Three fresh-process repeats yield 4 CNNs * 2 batches * 2 lengths * 3 repeats =
48 main runs. Interleave batch/length cells in a predeclared balanced order
within model/repeat blocks and retain timestamps and power-session context.
Checkpoint, input panel, collector, software and boundary/source behavior must
be pinned before measurement. Preserve failures and missing values.

## Measurements and analysis fixed before acquisition

Use the existing G collector with exactly two total-energy endpoints and no
interval total-energy polling. Retain its original non-energy observer fields,
cadence and tail; do not add a collector perturbation experiment incidentally.
Retain per-image pipeline time, energy J/image, repeat CV, source boundary
envelopes and nominal power-integral discrepancy. Compare the two lengths at
each fixed batch, and the two batches at each fixed length, within each CNN.
Report all four CNNs separately before any descriptive aggregate. These are
known architectures and the experiment is not a fresh architecture-transfer test.

Do not fit or retune a predictor to maximize R2 on these four models. The aim is
to identify protocol effects, not manufacture a new regression score. Three
repeats give descriptive variability, not a precise uncertainty bound.

An independent physical reference with a suitably matched GPU domain/window
would be needed to distinguish true device energy from source bias. Whole-laptop
wall energy cannot automatically validate a GPU-device counter. Without that
reference, this experiment can identify protocol dependence but cannot settle
absolute physical accuracy. A fresh unseen-CNN cohort is separately required to
confirm later Pi GP choices or an OOD detector.
''')

    write('THESIS_INTEGRATION_RECOMMENDATIONS.md','''# Thesis integration recommendations

V19 remains unchanged. The following is guidance for a later numbered thematic
rewrite, not a claim that the current document has been edited.

## Already established in V19

- Methods 2.28–2.30: final dataset, grouped evaluation, original versus later
  chronology, feature/model definitions and rank scope.
- Results 3.41–3.42 and Table 3.95: completed 32+8 acquisitions and original
  frozen test scores, including negative SHORT and Pi 0.4949.
- Results 3.43–3.46: saved Pi mathematical/feature/ML/log-log comparisons,
  retrospective GP status, thermal/partition review and same-GP platform scores.
- Results 3.47 and Appendix B: source-specific forty-CNN energy ranks, including
  LONG's different batch grid. Earlier chapters retain collector/profile history.

## New descriptive additions supported by this investigation

- Evaluation/acquisition reliability subsection: 840-run arithmetic replay,
  complete cohort CV/integral summaries and the limited SHORT12000 contrast.
- Architecture-error subsection: full 32+8 error concentration, platform-specific
  hard cases and replay of the actual ConvNeXt excluded-family equation.
- Decision-support subsection: rank/model/global-cell decisions as distinct
  objectives; negative SHORT R2 with strong ranking; original Pi versus GP
  batch-regret improvement and global-cell deterioration.
- Exploratory reliability subsection: fixed distance/error associations, DEV
  first, no calibrated detector. Put coordinate/architecture tables in appendices.
- Task-oriented application subsection: A/B/C assumptions, mean-service versus
  accumulation delay, accuracy-constrained measured-cost screens and e/accuracy.
- Conditional onboard/communication break-even equation, with missing inputs
  and source-domain restrictions clearly stated.

## Requires additional experiments or independent information

The 48-run matched batch/window design; a properly matched physical energy
reference; fresh unknown CNN costs for GP/OOD confirmation; cold/tail/streaming
latency measurements; real workload requirements; physical board/idle/starting
energy; communication and mission-loss parameters; protected hardware BOM,
size/mass and reliability evidence. No cost or space qualification number should
be inserted from an unverified assumption.

## Remains explanatory hypothesis or future work

Low GPU utilization, memory-traffic bottlenecks, launch domination and thermal
throttling as causes of these residuals; validated reliability thresholds;
automated architecture selection, NAS, runtime scheduling and complete mission
optimization. Existing profiler observations can motivate hypotheses but do not
establish these general mechanisms. Favorable known-test scores do not promote
a new method to independent confirmation.

## Narrative recommendation

Organize the next thesis around evaluation, prediction and decision support.
Within each, state the question, measured/source-qualified finding, interpretation
and unresolved limit. Keep Edge/Space AI as task contexts. Prefer a small number
of representative figures in the main text; retain complete data and the rest
in appendices. Avoid reproducing all software-version histories and debug logs
as the main scientific structure. Keep negative outcomes and test chronology.
''')

    pi4=sum(r['sse_share_percent'] for r in rows('pi','test') if r['model'] in focus)
    executive=f'''# Türkçe yönetici özeti

H1–H6 ve Q7–Q12 mevcut kayıtlarla incelendi. Bu çalışma sonuçlar görüldükten
sonraki bilimsel incelemedir. Yeni CNN koşusu, model eğitimi, enerji etiketi
düzeltmesi veya V19 değişikliği yapılmadı. On adet kaynak ve sınırlılık açıklamalı
şekil, yeniden üretilebilir betikler ve veri/provenans kayıtları hazırlandı.

## En güçlü beş bulgu

1. **SHORT ile LONG aynı güvenilirlik rejiminde değil.** Geliştirme enerji CV
   ortancası %18,95 ve %2,12; süre CV’leri %0,46 ve %0,26. SHORT’un sayaç/nominal
   integral oranı geliştirmede 3,847, LONG’un 1,129. Bu fark fiziksel enerji
   hatasının kanıtı veya düzeltme katsayısı değildir. Küçük batch tek başına
   başarısızlığın nedeni olarak gösterilemiyor. Uzun pencereli küçük-batch
   single-pass çalışması da negatif geliştirme R²’sini koruyor.
2. **Hata birkaç mimaride yoğunlaşıyor ve matematiksel ekstrapolasyon görülebiliyor.**
   SHORT geliştirme karesel hatasının %{a['sse_share_percent']:.2f}’i ConvNeXt Tiny’de.
   Eğitim dışındaki Linear MAC sayısı eğitim üst sınırının 34,8 katı. Kaydedilmiş
   denklemde b1 tahmini 7,4488 J/görüntü; gözlenen etiket 0,7232. Bunun 6,9096 J’lik
   kısmı Linear MAC teriminden geliyor. Bunlar fiziksel katman enerjileri değil.
   Pi’de ResNet34, Res2Net50, CSPResNet50 ve DLA34 test SSE’sinin %{pi4:.2f}’ünü
   açıklıyor; aynı mimariler her platformda aynı derecede zor değil.
3. **İyi enerji R²’si ve iyi karar aynı şey değil.** SHORT test R²’si −4,6953
   olmasına rağmen mimari sıralama korelasyonu 0,9762 ve sekiz aday içindeki
   en düşük enerji hücresi seçimi doğru. Pi GP, ortalama batch pişmanlığını
   %17,14’ten %3,76’ya düşürüyor; fakat tek global model/batch seçiminde özgün
   modelin %0 pişmanlığına karşı %9,36 veriyor. Pi GP değerlendirmesi geriye dönük.
4. **Özellik ve güvenilirlik ilişkileri platforma bağlı.** Pi’de üç girdili GP’nin
   geliştirme R²’si 0,9065; graf dokuzlunun 0,4524. Daha çok değişken otomatik
   olarak daha iyi değil. Sekiz boyutlu statik uzaklık ile geliştirme hatası
   LONG’da mimari düzeyinde rho 0,506 ve aile düzeyinde 0,680. Diğer platformlarda
   ilişki daha zayıf. Bu, doğrulanmış bir hata alarmı veya belirsizlik aralığı değil.
5. **Pi’nin görev yeterliliği yük varsayımına göre değişiyor.** Açık örneklerde Pi
   40/40 seyrek akış, 13/40 orta akış ve 6/40 hazır toplu iş elemesini geçiyor.
   Bunlar ortalama sürelerden türetilmiş hesaplar; yeni ölçüm veya gerçek zaman
   garantisi değil. Büyük batch’in görüntü başına enerjisi düşük olsa da geliş
   aralığı nedeniyle biriktirme gecikmesi görevi uygunsuz hale getirebilir.

## En önemli üç açık soru

1. SHORT’un kaynak/pencere/oturum etkisi ile gerçek batch ve cihaz enerji
   davranışı ne ölçüde ayrılabilir? Eş kapsamlı fiziksel doğruluk henüz yok.
2. GP iyileştirmesi ve uzaklık temelli uyarılar yeni, gerçekten görülmemiş CNN
   ailelerinde korunacak mı? Bilinen sekiz test sonucundan eşik seçilemez.
3. Gerçek görev iş yükü, gecikme kuyruğu, sınıf hata maliyeti, boşta/başlangıç
   enerjisi, haberleşme ve korumalı donanım maliyeti birlikte nasıl davranacak?
   Güncel kayıtlar toplam uydu enerji bütçesi veya uçuş uygunluğu vermiyor.

## Sonraki bilimsel olarak yararlı deney

Yalnız tasarım olarak: dört mevcut CNN’de batch 4/32 × görüntü sayısı
384/12.288 × üç tekrar = **48 koşuluk dengeli karşılaştırma**. Aynı 128 görüntü
paneli, aynı 256 görüntü warm-up ve mevcut G toplayıcı kullanılacak. Batch ve
pencere ayrı değiştirilecek. Yeni koşu çalıştırılmadı. Bu deney uygun bağımsız
fiziksel referans olmadan sensörün gerçek fiziksel doğruluğunu kanıtlayamaz.

## Tez açısından anlamı

Energy-Aware AI katkısı, kaynakları açık değerlendirme, platforma özgü tahmin ve
faydasını ayrıca ölçtüğümüz karar desteği olarak kurulabilir. Edge AI açısından
en hızlı cihaz yerine görev ihtiyacını karşılayan adaylar değerlendirilir.
Space AI açısından temsil edilen şey yer gözlem sınıflandırma adımıdır;
radyasyon/vakum simülasyonu, uçuş yeterliliği veya tamamlanmış görev optimizasyonu
iddiası kurulmaz. Otomatik mimari seçimi, NAS ve runtime scheduling gelecekteki
uzantılar olarak kalır.
'''
    write('EXECUTIVE_SUMMARY_TR.md',executive)
    write('README.md',f'''# V19 scientific findings investigation

Start with [Turkish executive summary]({DOC/'EXECUTIVE_SUMMARY_TR.md'}).

- [Research question registry]({DOC/'RESEARCH_QUESTION_REGISTRY.md'})
- [Scientific findings with figures]({DOC/'SCIENTIFIC_FINDINGS.md'})
- [Thesis integration recommendations]({DOC/'THESIS_INTEGRATION_RECOMMENDATIONS.md'})
- [Future experiment design only]({DOC/'FUTURE_CONTROLLED_EXPERIMENT.md'})

Reproducible scripts: `{HERE}`. Numeric artifacts: `{OUT}`.
Set `V19_FINDINGS_NAMESPACE` to a fresh `v19-energy-aware-findings-*` name to
reproduce the outputs without overwriting this delivery. Run analyze.py stages
prepare, gpu, residuals, features, decisions, scenarios, reliability, thermal,
ranks and extrapolation in that order, then figures.py, report.py, verify.py and
seal.py. The supplied runtime has the required NumPy, ReportLab and PDFium.
Historical inputs are read-only. No installations, model fitting, native
inference or Word editing is required. All original forecast and energy-source
qualifications apply. Independent arithmetic/provenance checks are recorded in
verification.json; seal.json contains output SHA256 values. Visual review must
be performed separately for newly generated figures.
''')
    print(json.dumps(dict(reports=6,questions=12,figures=10,output=str(DOC))))

if __name__=='__main__':main()
