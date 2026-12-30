"""Seal, then execute the bounded V7 file-only energy study."""
import argparse
import gzip
import json
import math
import platform
import statistics as st
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import yaml
from energy_benchmark.benchmark import v7_energy as v
from energy_benchmark.benchmark import v6_reproduction as replay
from energy_benchmark.benchmark import static_prediction_v5 as old
from verify_pi_prediction_v5 import cholesky_solve
from v7_energy_audit import ROOT, OUT, PUBLIC, read, sha, save, close

V5_PATHS={'pi':'docs/analysis/pi5-prediction-v5-20261014','intel':'artifacts/analysis/intel-v5-20261030',
 'gpu_short':'artifacts/analysis/nvidia-matched-v5-20261103','gpu_long':'artifacts/analysis/nvidia-long-window-v5-20261101'}
V5_TARGETS={'pi':'conditional_estimated_energy_j_per_image','intel':'package_counter_j_per_image',
 'gpu_short':'gpu_device_counter_j_per_image','gpu_long':'gpu_device_counter_j_per_image'}

def now():return datetime.now(timezone.utc).isoformat()
def verify(hashes):
 for name,h in hashes.items():assert sha(ROOT/name)==h,name

def load_rows(ds):
 rows=[r for r in read(OUT/'conditions.json') if r['dataset_id']==ds]
 runs={r['run_id']:r for r in read(OUT/'runs.json')}
 for r in rows:
  # Pi nominal UTC integration duration is retained instead of silently equating clocks.
  times=[runs[i]['energy_j']/runs[i]['source_power_w']/runs[i]['processed_images'] if ds=='pi'
         else runs[i]['pipeline_s_per_image'] for i in r['repeat_run_ids']]
  r['targets']['source_normalizing_s_per_image']={'mean':st.mean(times),'values':times}
  r['targets'][v.POWER]['mean']=r['targets'][v.ENERGY]['mean']/st.mean(times)
 return rows

class TimingArchive:
 def __init__(self,ds):
  entry=next(x for x in read(ROOT/'docs/analysis/v6-candidate-lock-v1-20261103/selection.json')['models']
             if x['dataset']==ds and x['target']=='pipeline_ms_per_image' and x['primary'])
  self.path=ROOT/entry['source_state_archive'];self.states={};self.events=[]
  with gzip.open(self.path,'rt') as stream:
   for line in stream:
    state=json.loads(line)
    if state['candidate']['id']==entry['preset']:
     key=tuple(sorted(state['training_condition_ids']));assert key not in self.states;self.states[key]=state
  assert len(self.states)==37
 def predict(self,train,test,context):
  key=tuple(sorted(r['condition_id'] for r in train));state=self.states[key]
  v.assert_timing_context(state,train,test)
  result=v.timing.predict(state,test)
  values=[x/1000 for x in result['values']]
  self.events.append(dict(context=context,archive=str(self.path.relative_to(ROOT)),fit_id=state['fit_id'],
   candidate_id=state['candidate']['id'],training_condition_ids=list(key),
   evaluation_condition_ids=[r['condition_id'] for r in test],seconds_per_image=values))
  return values

def prepare():
 assert not (OUT/'registration.json').exists()
 audit=read(OUT/'audit.json');assert audit['total_main_runs']==1248
 sourcefiles=['scripts/evaluate_v7_energy.py','scripts/v7_energy_audit.py','src/energy_benchmark/benchmark/v7_energy.py',
  'tests/test_v7_energy.py','docs/V7_RESEARCH_SPEC.md','src/energy_benchmark/benchmark/v6_timing.py',
  'src/energy_benchmark/benchmark/v6_reproduction.py','src/energy_benchmark/benchmark/method_comparison.py',
  'src/energy_benchmark/models/static_v6.py','scripts/verify_pi_prediction_v5.py',
  'docs/analysis/v6-candidate-lock-v1-20261103/selection.json']
 sourcefiles += [str((OUT/name).relative_to(ROOT)) for name in ['conditions.json','runs.json','audit.json','source-hashes.json','protection-before.json']]
 for ds in v.DATASETS:
  archive=TimingArchive(ds);sourcefiles.append(str(archive.path.relative_to(ROOT)))
  sourcefiles += [V5_PATHS[ds]+'/evaluation.json']
  if ds!='pi':sourcefiles.append(V5_PATHS[ds]+'/rows.json')
 cfg=dict(version='v7-energy-v1-20261104',datasets=v.DATASETS,candidates=v.matrix(),v5=v.references(),
  selection='inner equal-family energy MAE; separate power-MAE selector retained',
  fit_budget=8880,independent_v5_scalar_fit_budget=2120,reserved_cohort='additional6_retrospective',
  strict_B={'pi':'nominal software-window only with recorded clock conversion',
            'intel':'unavailable; quotient product diagnostic only','gpu_short':'unavailable; quotient product diagnostic only',
            'gpu_long':'unavailable; quotient product diagnostic only'},
  no_v6_refits=True,no_measurements=True,no_post_score_expansion=True)
 save(OUT/'matrix.json',cfg);sourcefiles.append(str((OUT/'matrix.json').relative_to(ROOT)))
 save(OUT/'registration.json',dict(created_at_utc=now(),config=cfg,sources={n:sha(ROOT/n) for n in sourcefiles},
  environment=dict(python=platform.python_version(),numpy=np.__version__,numeric_threads=1),
  source_quality_review_preceded_fitting=True))
 print('V7 matrix sealed before first energy fit: '+sha(OUT/'registration.json'),flush=True)

def reproduce_v5():
 result=[]
 dataset=read(ROOT/'docs/analysis/pi5-reusable-dataset-20261014/dataset.json')
 cfg=yaml.safe_load((ROOT/'configs/pi_prediction_v5.yaml').read_text())
 for ds,path in V5_PATHS.items():
  target=V5_TARGETS[ds]
  rows=old.build_rows(dataset,cfg) if ds=='pi' else read(ROOT/path/'rows.json')['rows']
  answer=replay.replay(rows,[target],cholesky_solve)
  previous=read(ROOT/path/'evaluation.json')
  by={(p['condition_id'],p['target'],p['method']):p for p in previous['predictions']}
  delta=0
  for p in answer['predictions']:
   before=by[(p['condition_id'],p['target'],p['method'])]
   close(before['actual'],p['actual']);close(before['predicted'],p['predicted'])
   delta=max(delta,abs(before['predicted']-p['predicted']))
  assert len(answer['fits'])==530 and len(answer['predictions'])==180
  save(OUT/(ds+'-v5-independent-energy-replay.json'),answer)
  result.append(dict(dataset=ds,fresh_scalar_fits=530,predictions_verified=180,max_prediction_delta=delta,
   metrics=[m for m in answer['metrics'] if m['scope']=='pooled']))
  print(ds+': independent V5 energy replay passed',flush=True)
 save(OUT/'v5-reproduction.json',result)

def study(ds):
 folder=OUT/ds;folder.mkdir(exist_ok=False)
 allrows=load_rows(ds);rows=[r for r in allrows if r['cohort']=='historical20']
 assert len(rows)==60 and len({r['family_group'] for r in rows})==8
 archive=TimingArchive(ds);active=v.matrix();refs=v.references();cache={};failures=[];events=[]
 stateslog=gzip.open(folder/'fits.jsonl.gz','xt');predictions=[];power_predictions=[];selection=[];regret=[]
 def obtain(train,c,target):
  key=(target,c['id'],tuple(sorted(r['condition_id'] for r in train)))
  if key not in cache:
   try:
    state=v.fit(train,c,target);state['fit_id']=f'v7-fit-{len(cache)+1:05d}'
    stateslog.write(json.dumps(state,allow_nan=False)+'\n');cache[key]=state
   except (ValueError,ArithmeticError,np.linalg.LinAlgError) as error:
    cache[key]=None;failures.append(dict(context='fit',candidate=c['id'],target=target,training_ids=list(key[2]),error=repr(error)))
  return cache[key]
 def forecast(train,test,c,target):
  state=obtain(train,c,target)
  if state is None:return None
  try:return v.timing.predict(state,test)['values']
  except (ValueError,ArithmeticError,np.linalg.LinAlgError) as error:
   failures.append(dict(context='predict',candidate=c['id'],target=target,fit_id=state['fit_id'],test_ids=[r['condition_id'] for r in test],error=repr(error)));return None
 def tune(train):
  results={}
  for _,tr,te in v.folds(train):
   times=archive.predict(tr,te,'inner')
   events.append(dict(training_ids=[r['condition_id'] for r in tr],validation_ids=[r['condition_id'] for r in te]))
   for target,candidates in [(v.ENERGY,active+refs),(v.POWER,active)]:
    for c in candidates:
     values=forecast(tr,te,c,target);key=(target,c['id']);item=results.setdefault(key,dict(energy=[],power=[],failed=False))
     if values is None:item['failed']=True;continue
     ev=values if target==v.ENERGY else v.combine(values,times)
     item['energy'].append(st.mean(abs(p-r['targets'][v.ENERGY]['mean']) for p,r in zip(ev,te)))
     if target==v.POWER:item['power'].append(st.mean(abs(p-r['targets'][v.POWER]['mean']) for p,r in zip(values,te)))
  def select(target,candidates,metric):
   valid=[c for c in candidates if not results[(target,c['id'])]['failed']]
   if not valid:return None
   return min(valid,key=lambda c:(st.mean(results[(target,c['id'])][metric]),candidates.index(c)))
  choices={'A_nested_joint':select(v.ENERGY,active,'energy'),'A_v5':select(v.ENERGY,refs,'energy'),
   'B_energy_selected':select(v.POWER,active,'energy'),'P_power_selected':select(v.POWER,active,'power')}
  for method in sorted({c['method'] for c in active}):
   choices['A_nested_'+method]=select(v.ENERGY,[c for c in active if c['method']==method],'energy')
   choices['B_nested_'+method]=select(v.POWER,[c for c in active if c['method']==method],'energy')
  selection.append(dict(training_ids=[r['condition_id'] for r in train],chosen={k:c['id'] if c else None for k,c in choices.items()},
   trials=[dict(target=t,candidate=c,failed=r['failed'],energy_equal_family_mae=st.mean(r['energy']) if not r['failed'] else None,
                power_equal_family_mae=st.mean(r['power']) if r['power'] and not r['failed'] else None) for (t,c),r in results.items()]))
  return choices
 def predict_set(train,test,choices,cohort):
  times=archive.predict(train,test,'outer' if cohort=='historical_oof' else 'reserved_six')
  entries=[]
  aliases={**{'A_preset_'+c['id']:c for c in active},**choices}
  aliases.update({'B_preset_'+c['id']:c for c in active})
  for alias,c in aliases.items():
   if c is None:continue
   target=v.POWER if alias.startswith(('B_','P_')) else v.ENERGY
   values=forecast(train,test,c,target)
   if values is None:continue
   if target==v.POWER:
    for r,p in zip(test,values):power_predictions.append(dict(cohort=cohort,method=alias,condition_id=r['condition_id'],model=r['model'],family_group=r['family_group'],batch_size=r['batch_size'],actual=r['targets'][v.POWER]['mean'],predicted=p))
    energypred=v.combine(values,times)
   else:energypred=values
   for i,(r,p) in enumerate(zip(test,energypred)):
    entries.append(dict(cohort=cohort,condition_id=r['condition_id'],model=r['model'],family_group=r['family_group'],batch_size=r['batch_size'],method=alias,
     candidate_id=c['id'],actual=r['targets'][v.ENERGY]['mean'],predicted=p,
     meaning='direct source-label energy' if target==v.ENERGY else ('nominal Pi software-power × V6 pipeline time' if ds=='pi' else 'diagnostic counter quotient × V6 pipeline time; strict B unavailable')))
    if target==v.POWER and not alias.startswith('B_preset'):
     entries.append(dict(entries[-1],method=alias+'_measured_time_DIAGNOSTIC',predicted=values[i]*r['targets']['source_normalizing_s_per_image']['mean'],meaning='Measured time used for diagnosis only, not static deployment prediction'))
  median=st.median(r['targets'][v.ENERGY]['mean'] for r in train)
  for r in test:entries.append(dict(cohort=cohort,condition_id=r['condition_id'],model=r['model'],family_group=r['family_group'],batch_size=r['batch_size'],method='A_training_median',candidate_id=None,actual=r['targets'][v.ENERGY]['mean'],predicted=median))
  for method in sorted({p['method'] for p in entries}):
   pp=[p for p in entries if p['method']==method]
   if len(pp)==len(test):regret.append(dict(cohort=cohort,method=method,held_out_family=test[0]['family_group'] if cohort=='historical_oof' else 'reserved_six',**v.decisions(pp,train)))
  return entries
 try:
  for group,train,test in v.folds(rows):
   choices=tune(train);predictions.extend(predict_set(train,test,choices,'historical_oof'))
   print(f'V7 {ds}: outer {group} complete; {len(cache)} cached fits',flush=True)
  final=tune(rows)
  for target,candidates in [(v.ENERGY,active+refs),(v.POWER,active)]:
   for c in candidates:obtain(rows,c,target)
  stateslog.flush()
  final_states=[]
  for (target,cid,ids),state in cache.items():
   if len(ids)==60 and state is not None:final_states.append(state)
  save(folder/'final-models.json',dict(scope='Historical twenty only; no reserved-six labels in fit or selection',
    selections={k:c['id'] if c else None for k,c in final.items()},states=final_states))
  save(folder/'final-model-seal.json',dict(sealed_before_reserved_scoring_at_utc=now(),files={'final-models.json':sha(folder/'final-models.json')},
    registration_sha256=sha(OUT/'registration.json')))
  # Reserved labels are first scored only after final states and choices are sealed.
  reserved=[r for r in allrows if r['cohort']!='historical20']
  assert len(reserved)==18 and not ({r['model'] for r in rows}&{r['model'] for r in reserved})
  predictions.extend(predict_set(rows,reserved,final,'additional6_retrospective'))
  save(folder/'predictions.json',predictions);save(folder/'power-predictions.json',power_predictions)
  save(folder/'selection.json',selection);save(folder/'regret.json',regret);save(folder/'failures.json',failures)
  save(folder/'timing-contexts.json',archive.events);save(folder/'folds.json',events)
  metrics=[];pmetrics=[]
  for cohort in ['historical_oof','additional6_retrospective']:
   metrics.extend(dict(cohort=cohort,**m) for m in v.scoped_metrics([p for p in predictions if p['cohort']==cohort]))
   pmetrics.extend(dict(cohort=cohort,**m) for m in v.scoped_metrics([p for p in power_predictions if p['cohort']==cohort]))
  save(folder/'metrics.json',metrics);save(folder/'power-metrics.json',pmetrics)
  assert len(cache)==2220
  return dict(dataset=ds,fit_contexts=len(cache),failed_operations=len(failures),strict_B_available=ds=='pi',
   pooled_metrics=[m for m in metrics if m['scope']=='pooled' and m['method'] in ['A_nested_joint','A_v5','B_energy_selected','A_nested_physics_proxy','A_nested_hybrid','A_training_median']])
 finally:stateslog.close()

def run():
 reg=read(OUT/'registration.json');verify(reg['sources']);verify(read(OUT/'protection-before.json'))
 save(OUT/'run-claim.json',dict(started_at_utc=now(),registration_sha256=sha(OUT/'registration.json')))
 try:
  reproduce_v5();studies=[]
  for ds in v.DATASETS:
   studies.append(study(ds));save(OUT/(ds+'-completion.json'),studies[-1])
  verify(reg['sources']);verify(read(OUT/'protection-before.json'))
  assert 'torch' not in sys.modules and 'torchvision' not in sys.modules
  save(OUT/'summary.json',dict(status='fitting_complete_independent_verification_pending',studies=studies,new_measurements=False,
   v6_refit=False,old_files_changed=False,finished_at_utc=now()))
  print('V7 bounded modeling complete; verification/report pending',flush=True)
 except BaseException:
  save(OUT/'failure.json',dict(traceback=traceback.format_exc(),at_utc=now()));raise

if __name__=='__main__':
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--prepare',action='store_true');g.add_argument('--run',action='store_true');a=p.parse_args()
 prepare() if a.prepare else run()
