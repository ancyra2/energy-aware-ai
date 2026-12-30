"""Publish complete saved V7 results and post-fit failure/range diagnostics."""
import csv
import gzip
import json
import math
import statistics as st
from v7_energy_audit import ROOT,OUT,PUBLIC,read,sha,save

DATASETS=('pi','intel','gpu_short','gpu_long')
METHODS=('A_training_median','A_v5','A_nested_joint','A_nested_ridge','A_nested_elastic_net',
 'A_nested_additive_spline','A_nested_gaussian_process','A_nested_kernel_ridge','A_nested_physics_proxy','A_nested_hybrid','B_energy_selected','P_power_selected')
LABELS={'A_training_median':'Training median','A_v5':'V5','A_nested_joint':'A joint selector','A_nested_physics_proxy':'A physics','A_nested_hybrid':'A hybrid','B_energy_selected':'B / hardware diagnostic'}

def write(p,text):
 with p.open('x') as f:f.write(text)
def table(rows,cols):
 def cell(x):
  if x is None:return 'N/A'
  if isinstance(x,float):return f'{x:.5g}'
  return str(x)
 return '| '+' | '.join(c[0] for c in cols)+' |\n| '+' | '.join('---' for _ in cols)+' |\n'+''.join('| '+' | '.join(cell(r[k]) for _,k in cols)+' |\n' for r in rows)

def run():
 proof=read(OUT/'independent-verification.json');assert proof['status']=='passed'
 audit=read(OUT/'audit.json');summary=read(OUT/'summary.json')
 allmetrics=[];family=[];models=[];regrets=[];ranges=[];extremes=[]
 for ds in DATASETS:
  folder=OUT/ds;metrics=read(folder/'metrics.json');allmetrics += [dict(dataset=ds,**m) for m in metrics if m['scope']=='pooled']
  family += [dict(dataset=ds,**m) for m in metrics if m['scope']=='family'];models += [dict(dataset=ds,**m) for m in metrics if m['scope']=='model']
  pred=read(folder/'predictions.json');states={}
  for s in map(json.loads,gzip.open(folder/'fits.jsonl.gz','rt')):
   states[(s['target'],s['candidate']['id'],tuple(sorted(s['training_condition_ids'])))]=s
  rows=[r for r in read(OUT/'conditions.json') if r['dataset_id']==ds];hist=[r for r in rows if r['cohort']=='historical20'];by={r['condition_id']:r for r in rows}
  for p in pred:
   if p['candidate_id'] is None:continue
   tr=[r for r in hist if p['cohort']!='historical_oof' or r['family_group']!=p['family_group']]
   target='power_or_quotient_w' if p['method'].startswith(('B_','P_')) else 'energy_j_per_image'
   state=states[(target,p['candidate_id'],tuple(sorted(r['condition_id'] for r in tr)))]
   r=by[p['condition_id']];outside=[]
   for name,low,high in zip(state['columns'],state['raw_min'],state['raw_max']):
    value=r['features'][name]
    if value<low or value>high:outside.append(dict(feature=name,value=value,training_min=low,training_max=high))
   ranges.append(dict(dataset=ds,cohort=p['cohort'],condition_id=p['condition_id'],method=p['method'],fit_id=state['fit_id'],outside=outside))
   if p['method']=='A_nested_joint' and p['cohort']=='historical_oof':
    ext=dict(dataset=ds,**p,ape_percent=100*abs(p['predicted']-p['actual'])/p['actual'],outside=outside)
    if state['candidate']['method']=='elastic_net':
     contributions=[dict(feature=name,standardized=(r['features'][name]-mu)/sd,
       log_contribution=(r['features'][name]-mu)/sd*b) for name,mu,sd,b in zip(state['columns'],state['means'],state['scales'],state['coefficients'])]
     ext['log_contributions']=contributions;ext['kkt_max']=state['diagnostics']['kkt_max']
    extremes.append(ext)
  for cohort in ['historical_oof','additional6_retrospective']:
   entries=[e for e in read(folder/'regret.json') if e['cohort']==cohort]
   for method in sorted({e['method'] for e in entries}):
    batches=[b for e in entries if e['method']==method for b in e['batch']]
    for policy in ['predicted','always_smallest','always_largest','training_policy']:
     values=[b['regret'][policy]*100 for b in batches]
     regrets.append(dict(dataset=ds,cohort=cohort,method=method,policy=policy,n_models=len(batches),
      mean_regret_percent=st.mean(values),median_regret_percent=st.median(values),max_regret_percent=max(values),
      exact_minimum_matches=sum(v<=1e-10 for v in values)))
 save(OUT/'range-diagnostics.json',ranges);save(OUT/'extreme-prediction-diagnostics.json',sorted(extremes,key=lambda r:r['ape_percent'],reverse=True))
 save(PUBLIC/'comparison.json',allmetrics);save(PUBLIC/'family-errors.json',family);save(PUBLIC/'model-errors.json',models);save(PUBLIC/'batch-regret.json',regrets)
 cols=[('Dataset','dataset'),('Cohort','cohort'),('Method','method'),('R²','r2'),('MAE J/image','mae'),('RMSE','rmse'),('MAPE %','mape_percent'),('Median APE %','median_ape_percent'),('Equal-family MAE','equal_family_mae'),('Worst-family MAPE %','worst_family_mape_percent')]
 for name,values in [('comparison',allmetrics),('family-errors',family),('model-errors',models),('batch-regret',regrets)]:
  with (PUBLIC/(name+'.csv')).open('x',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
 comparison='# V7 complete mathematical comparison\n\nAll pooled metrics, including every fixed preset and measured-time diagnostic. No post-result winner is adopted. Hardware B rows are counter-quotient diagnostics; strict same-window B is unavailable.\n\n'+table(allmetrics,cols)
 write(PUBLIC/'COMPARISON.md',comparison)
 fm=[m for m in family if m['method'] in METHODS]
 write(PUBLIC/'FAMILY_ERRORS.md','# V7 family/model error record\n\nHistorical groups are the original eight conservative groups. In the reserved-six rows, group identifiers denote individual architectures for reporting, not six independent taxonomic families. Complete model rows are in model-errors.csv.\n\n'+table(fm,[('Dataset','dataset'),('Cohort','cohort'),('Method','method'),('Group','group'),('MAE','mae'),('MAPE %','mape_percent'),('R²','r2')]))
 selected=[m for m in allmetrics if m['method'] in ('A_v5','A_nested_joint','A_nested_physics_proxy','A_nested_hybrid','B_energy_selected')]
 report='''# V7 energy prediction — completed bounded assessment

No new hardware measurement, V6 fit or V16 edit was performed. The four eligible protocols remain separate source-labelled tasks. All forecasts, negative outcomes and raw measurements are retained. This is exploratory known-data development plus a reserved **retrospective** six-architecture transfer assessment, not a new blind prospective energy validation.

## Main comparisons

MAE/RMSE are J/image. B is conditional nominal-window software power × frozen V6 pipeline seconds/image on Pi. On Intel/GPU it is only the counter-energy/pipeline quotient product diagnostic because the counter interval brackets the pipeline. Its numerical scores cannot establish a strict same-window physical B advantage. Historical B scores are conditional on the legacy V6 routing choice, informed by known timing outcomes; exact fold-specific coefficient isolation does not undo route-selection exposure.

'''+table(selected,cols)+'''
## Interpretation

Pi B reduced historical MAE to 0.31749 J/image from V5's 0.35681, with R² 0.6780 versus 0.4097; reserved-six MAE was 0.28846 versus 0.44749, with R² 0.8287 versus 0.7104. This supports further investigation of the conditional software-label product, not physical calibration or universal transfer. Pi direct joint selection was worse than V5 historically (MAE 0.43237) although its separately sealed final fit transferred better on the reserved cohort. The six outcomes were not used to revise the model.

Intel's direct joint selector improved historical MAE from 0.18517 to 0.11166 and R² from 0.7896 to 0.9264. It did not beat V5 on reserved-six MAE/R²: 0.12437/0.9393 versus 0.09759/0.9658. Its MAPE was slightly lower (12.32% versus 12.65%). The separately reported direct hybrid had reserved-six MAPE 11.19% and MAE 0.11430. These comparisons do not justify retrospectively changing the sealed final joint choice from physics to hybrid.

The broad GPU direct selector failed severely on held-out ConvNeXt: batch-one predictions were 443.219 and 1,099.486 J/image for short/long observed 0.41943 and 0.41565. Outer selection chose Elastic Net preset 1 using only inner training families, but operation-fraction extrapolation produced extreme log contributions. Independent KKT, scaler, training membership and prediction checks distinguish a valid numerical fit with poor extrapolation from a hidden solver failure. Huge negative R² values (-248,320.82 and -1,421,623.81) remain in all tables; no clipping, exclusion, retrial or new grid followed.

GPU physics/hybrid families were substantially more stable than the joint procedure. Short GPU direct hybrid had historical MAE 0.04400 and R² 0.8289 versus V5 0.04655/0.8026; long GPU hybrid had 0.04243/0.8589 versus V5 0.05512/0.7686. Short physics had higher R² but worse MAE/MAPE than V5. On the reserved six, hybrid MAE was 0.06988 (short) and 0.07847 (long), below V5's 0.08985 and 0.09440, while long hybrid R² was lower than V5. This is metric-dependent descriptive evidence, not a post-hoc deployment winner. ConvMixer remains a difficult transfer architecture (see every per-model error).

Hardware quotient-product scores are supplementary only. Their apparent Intel historical improvement must not be promoted to a physically aligned B result. Counter-window power bounds and read envelopes are retained. Neither time-bound gap percentages nor repeat CV bound physical energy error or unknown counter update latency.

## Configuration usefulness

Pi direct hybrid historical mean batch regret was 4.384%, compared with 22.134% always batch one, 27.483% always four and 25.155% training-only policy. B gave 4.771%. On the reserved six, Pi B and direct hybrid merely matched always one (4.954%), while the direct joint selector gave 3.886%. These small-six-model comparisons do not establish a universal policy.

Intel models mainly reproduced always four: historical mean regret 5.576%, reserved 2.022%. GPU short methods likewise reproduced always four (0.018% historical, 0.797% reserved). GPU long B diagnostic was worse historically (1.831%) than always four (0.486%); the reserved comparison merely matched always four (0.199%). Higher R² therefore did not produce demonstrated configuration-selection value on these tasks. No small/large protocol minima are combined. Joint CNN/batch choices are descriptive cohort minima without an accuracy acceptance constraint; they are not deployment recommendations.

## Reproducibility and preserved scope

V5 energy was freshly reproduced with 2,120 scalar Cholesky solves and 720 verified prediction rows across four studies, retaining both references and all alpha selections. V7 stored 8,880 new energy/power states from the fixed 28-preset matrix plus four V5 references for A, using eight-family nested holdouts. The independent verifier checks scalers, spline knots, Ridge augmented least squares, Elastic Net KKT, GP/kernel systems, physics orthant conditions, every inner selection, prediction, metric and regret. All original source files and V16 are hash-preserved. Final twenty-CNN models were sealed separately before reserved-six scoring.

Model states and full predictions are under `artifacts/analysis/v7-energy-v1-20261104/<dataset>/`. `matrix.json` and `registration.json` fix definitions and source hashes; `final-models.json` stores parameters and preprocessing, `fits.jsonl.gz` retains all inner/outer/final states, and `timing-contexts.json` links reused immutable V6 states. The range and extreme-prediction diagnostics retain every extrapolation. All 28 fixed presets and measured-time diagnostics are in COMPARISON.md/CSV/JSON; FAMILY_ERRORS.md and model-errors.csv retain unsuccessful architectures. Missing values were not imputed.

Strict B cannot be completed for hardware counters under the current interval contract without changing the forecast-duration definition or collecting compatible interval data. That remains a separately specified future task, not an unreported approximation. Large-batch GPU energy remains ineligible. V7 v1 is closed to score-driven feature/model expansion. The next independent energy test requires new untouched architectures and a frozen forecast/measurement protocol (VALIDATION_PLAN.md).
'''
 write(PUBLIC/'REPORT.md',report)
 quality='''# Energy source audit and reliability

All 26 CNNs have source-labelled energy records across five protocols: 960 historical and 288 additional main runs, 416 three-repeat condition means. All 1,248 positive labels are retained with run/checkpoint identity and processed-image denominator. Readiness, pilots and diagnostics are outside fitting. No energy was guessed or substituted. Existing audits and raw-file receipts were hash-checked; V7 independently recomputed hardware endpoint differences and normalization for every main counter run and verified Pi estimate/window/normalization files. Previously verified PowerJoular time-series replay receipts are retained; V7 does not claim a second new full observer-series integration.

'''
 quality+=table(audit['datasets'],[('Protocol','dataset'),('Main runs','runs'),('Condition means','conditions'),('Fit eligible','energy_usable_for_source_label_fit'),('Max counter gap / pipeline %','gap_percent_max')])
 quality+='\nPi labels retain PowerJoular conditional CPU software-estimation and nominal-write-time alignment assumptions; no local physical calibration, same-process attribution or whole-machine energy claim. Monotonic/UTC clock conversion differences are retained and quantified in window-contract.json. Intel RAPL is package-domain energy; NVML is device-domain energy. No idle subtraction, cross-domain ratio or physical equivalence is asserted. Missing counter-update latency remains unknown. Source-specific physical average power is not obtained by treating any post-work snapshot as an interval mean.\n\n'
 for d in audit['datasets']:
  quality+=f"## {d['dataset']} repeat evidence\n\n"+table([dict(cohort=k,**r) for k,r in d['variability_by_cohort'].items()],[('Cohort','cohort'),('Median energy CV %','energy_cv_median_percent'),('Max energy CV %','energy_cv_max_percent'),('Median round3/1 E','median_round3_round1_energy_ratio'),('Median round3/1 T','median_round3_round1_duration_ratio')])+'\n'
 quality+='''
Historical large GPU reproduces CV median 45.08245%, maximum 84.88199%, and median round3/1 energy ratio 2.1158986 versus duration ratio 1.0011529. Additional-six large GPU has median CV 1.2970%, but a later stable block cannot calibrate or explain the older counter regime. All 312 large-GPU records remain outside training and selection, not removed from the evidence. The short diagnostic's same-driver post-work power snapshots do not resolve this. No round was halved, discarded, reweighted or corrected.

The six architectures' energies existed in V6 audit outputs before V7 design. V7 kept them out of training/tuning and sealed final states before evaluating them; exposure cannot be erased or relabelled blind prospective evidence. The original V6 independent timing validation remains unchanged. Future independent energy validation needs genuinely untouched costs.

Initial adapter checks failed before any V7 fitting: the first three partial audit attempts are retained in separate v7-energy-audit-attempt folders. They exposed nominal/monotonic clock conversion and the historical estimate status/window schema. The final adapter verifies the actual schema and records clock differences rather than forcing equality or replacing source values. These were software-audit failures, not failed hardware runs.
'''
 write(PUBLIC/'ENERGY_QUALITY.md',quality)
 pr=read(OUT/'v5-reproduction.json')
 write(PUBLIC/'V5_REPRODUCTION.md','# Independent V5 energy replay\n\nFresh scalar Cholesky fits; original features, folds, alphas and references. No historical artifact was rewritten; no V6 timing was fitted.\n\n'+table(pr,[('Dataset','dataset'),('Fresh fits','fresh_scalar_fits'),('Predictions verified','predictions_verified'),('Max absolute prediction delta','max_prediction_delta')]))
 window=[]
 for ds in DATASETS:
  rr=[r for r in read(OUT/'runs.json') if r['dataset']==ds]
  window.append(dict(dataset=ds,nominal_clock_conversion_delta_abs_max_s=max(abs(r.get('nominal_alignment_delta_s',0)) for r in rr),
   strict_same_window_physical_B_available=False,nominal_software_B_available=ds=='pi',
   exact_B_flag_in_initial_audit_means='nominal pipeline accounting only on Pi; not a physical alignment or power validation claim',
   hardware_counter_power_bounds_retained=ds!='pi'))
 save(OUT/'window-contract.json',window)
 save(PUBLIC/'summary.json',dict(status='independently_verified',verification=proof,main_comparisons=selected,
   source_qualification='Separate source-label tasks; hardware B diagnostic only; large GPU excluded',new_measurements=False,v6_refits=False))
 print('V7 complete comparison tables and interpretation written',flush=True)

if __name__=='__main__':run()
