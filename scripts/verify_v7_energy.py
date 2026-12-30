"""Independent V7 replay using the separate scalar/direct-system verifier.

No calls to V7/V6 fitters, prediction functions or score functions.
"""
import gzip
import json
import math
import statistics as st
from pathlib import Path
import numpy as np
from verify_v6_gpu_timing import audit_state, predict, close
from v7_energy_audit import ROOT, OUT, read, sha, save

def metrics(pp):
 y=np.asarray([p['actual'] for p in pp]);p=np.asarray([p['predicted'] for p in pp]);a=abs(p-y);ape=100*a/y
 families=sorted({r['family_group'] for r in pp})
 fm=[st.mean(abs(r['predicted']-r['actual']) for r in pp if r['family_group']==f) for f in families]
 fp=[st.mean(100*abs(r['predicted']-r['actual'])/r['actual'] for r in pp if r['family_group']==f) for f in families]
 variance=sum((y-y.mean())**2)
 return dict(mae=float(a.mean()),rmse=float(np.sqrt(np.mean(a*a))),r2=float(1-sum(a*a)/variance) if variance else None,
  mape_percent=float(ape.mean()),median_ape_percent=float(np.median(ape)),p90_ape_percent=float(np.quantile(ape,.9)),
  equal_family_mae=st.mean(fm),worst_family_mae=max(fm),worst_family_mape_percent=max(fp))

def verify():
 reg=read(OUT/'registration.json')
 for name,h in {**reg['sources'],**read(OUT/'protection-before.json'),**read(OUT/'source-hashes.json')}.items():assert sha(ROOT/name)==h,name
 runs={r['run_id']:r for r in read(OUT/'runs.json')};allrows={r['condition_id']:r for r in read(OUT/'conditions.json')}
 for r in allrows.values():
  source=[runs[i] for i in r['repeat_run_ids']];assert len(source)==3
  es=[a['energy_j']/a['processed_images'] for a in source];close(st.mean(es),r['targets']['energy_j_per_image']['mean'])
  times=[a['energy_j']/a['source_power_w']/a['processed_images'] if r['dataset_id']=='pi' else a['pipeline_s_per_image'] for a in source]
  r['targets']['power_or_quotient_w']['mean']=st.mean(es)/st.mean(times)
  r['targets']['source_normalizing_s_per_image']={'mean':st.mean(times)}
 counts=dict(fits=0,selections=0,metric_rows=0,energy_predictions=0,power_predictions=0,batch_regrets=0,timing_contexts=0,inner_prediction_values=0)
 largest=[]
 for ds in reg['config']['datasets']:
  folder=OUT/ds;rows=[r for r in allrows.values() if r['dataset_id']==ds]
  lookup={r['condition_id']:r for r in rows};hist=[r for r in rows if r['cohort']=='historical20']
  states={}
  for s in map(json.loads,gzip.open(folder/'fits.jsonl.gz','rt')):
   assert all(lookup[i]['cohort']=='historical20' and lookup[i]['energy_fit_eligible'] for i in s['training_condition_ids'])
   audit_state(s,lookup);counts['fits']+=1
   key=(s['target'],s['candidate']['id'],tuple(sorted(s['training_condition_ids'])));assert key not in states;states[key]=s
  assert len(states)==2220
  timing_entries=read(folder/'timing-contexts.json');timing_states={};tp={}
  archive=ROOT/timing_entries[0]['archive']
  for s in map(json.loads,gzip.open(archive,'rt')):
   if s['candidate']['id']==timing_entries[0]['candidate_id']:timing_states[s['fit_id']]=s
  for e in timing_entries:
   s=timing_states[e['fit_id']];assert set(s['training_condition_ids'])==set(e['training_condition_ids'])
   tr=[lookup[i] for i in s['training_condition_ids']];te=[lookup[i] for i in e['evaluation_condition_ids']]
   assert not {r['family_group'] for r in tr}&{r['family_group'] for r in te}
   assert not {r['model'] for r in tr}&{r['model'] for r in te}
   values,_=predict(s,te);values=values/1000;close(values,e['seconds_per_image'])
   tp[(tuple(sorted(s['training_condition_ids'])),tuple(e['evaluation_condition_ids']))]=values
   counts['timing_contexts']+=1
  # All inner choices are recomputed from exact train-state / validation IDs.
  for selection in read(folder/'selection.json'):
   tr=[lookup[i] for i in selection['training_ids']]
   recorded={(t['target'],t['candidate']):t for t in selection['trials']};scores={}
   for target,candidates in [('energy_j_per_image',reg['config']['candidates']+reg['config']['v5']),('power_or_quotient_w',reg['config']['candidates'])]:
    for c in candidates:
     maes=[];pmaes=[]
     for group in sorted({r['family_group'] for r in tr}):
      innertrain=[r for r in tr if r['family_group']!=group];te=[r for r in tr if r['family_group']==group]
      ids=tuple(sorted(r['condition_id'] for r in innertrain));s=states[(target,c['id'],ids)]
      values,_=predict(s,te);counts['inner_prediction_values']+=len(values)
      ev=values
      if target=='power_or_quotient_w':
       ev=values*tp[(ids,tuple(r['condition_id'] for r in te))]
       pmaes.append(st.mean(abs(p-r['targets'][target]['mean']) for p,r in zip(values,te)))
      maes.append(st.mean(abs(p-r['targets']['energy_j_per_image']['mean']) for p,r in zip(ev,te)))
     item=recorded[(target,c['id'])];assert not item['failed'];close(st.mean(maes),item['energy_equal_family_mae'])
     if pmaes:close(st.mean(pmaes),item['power_equal_family_mae'])
     scores[(target,c['id'])]={'energy':st.mean(maes),'power':st.mean(pmaes) if pmaes else None}
   for alias,cid in selection['chosen'].items():
    target='power_or_quotient_w' if alias.startswith(('B_','P_')) else 'energy_j_per_image'
    candidates=reg['config']['v5'] if alias=='A_v5' else reg['config']['candidates']
    if '_nested_' in alias and not alias.endswith('_joint'):
     method=alias.split('_nested_',1)[1];candidates=[c for c in candidates if c['method']==method]
    metric='power' if alias=='P_power_selected' else 'energy'
    chosen=min(candidates,key=lambda c:(scores[(target,c['id'])][metric],candidates.index(c)))['id']
    assert chosen==cid,(ds,alias,cid,chosen);counts['selections']+=1
  pp=read(folder/'predictions.json');power=read(folder/'power-predictions.json');selections=read(folder/'selection.json')
  selected_by_ids={tuple(sorted(s['training_ids'])):s['chosen'] for s in selections}
  for p in pp+power:
   row=lookup[p['condition_id']]
   tr=[r for r in hist if p['cohort']!='historical_oof' or r['family_group']!=p['family_group']]
   ids=tuple(sorted(r['condition_id'] for r in tr));method=p['method']
   if method=='A_training_median':close(p['predicted'],st.median(r['targets']['energy_j_per_image']['mean'] for r in tr));continue
   ispower=p in power # use separate list handling below for actual target
   target='power_or_quotient_w' if method.startswith(('B_','P_')) else 'energy_j_per_image'
   alias=method.removesuffix('_measured_time_DIAGNOSTIC')
   if alias.startswith('B_preset_'):cid=alias.removeprefix('B_preset_')
   elif alias.startswith('A_preset_'):cid=alias.removeprefix('A_preset_')
   else:cid=p.get('candidate_id') or selected_by_ids[ids][alias]
   s=states[(target,cid,ids)];values,_=predict(s,[row]);value=float(values[0])
   if target=='power_or_quotient_w' and not ispower:
    if method.endswith('_measured_time_DIAGNOSTIC'):value*=row['targets']['source_normalizing_s_per_image']['mean']
    else:
     e=next(e for e in timing_entries if tuple(sorted(e['training_condition_ids']))==ids and row['condition_id'] in e['evaluation_condition_ids'])
     ts=timing_states[e['fit_id']];time,_=predict(ts,[row]);value*=float(time[0])/1000
   close(value,p['predicted'])
   close(p['actual'],row['targets']['power_or_quotient_w' if ispower else 'energy_j_per_image']['mean'])
   counts['power_predictions' if ispower else 'energy_predictions']+=1
  for filename,preds in [('metrics.json',pp),('power-metrics.json',power)]:
   for m in read(folder/filename):
    vals=[p for p in preds if p['cohort']==m['cohort'] and p['method']==m['method']]
    if m['scope']!='pooled':vals=[p for p in vals if p[{'family':'family_group','model':'model','batch':'batch_size'}[m['scope']]]==m['group']]
    for key,value in metrics(vals).items():
     if value is None:assert m[key] is None
     else:close(value,m[key])
    counts['metric_rows']+=1
  for entry in read(folder/'regret.json'):
   for batch in entry['batch']:
    vals=[p for p in pp if p['cohort']==entry['cohort'] and p['method']==entry['method'] and p['model']==batch['model']]
    minimum=min(p['actual'] for p in vals)
    for policy,b in batch['choices'].items():close(next(p['actual'] for p in vals if p['batch_size']==b)/minimum-1,batch['regret'][policy])
    train=[r for r in hist if entry['cohort']!='historical_oof' or r['family_group']!=batch['family_group']]
    policy_scores={}
    for b in (1,2,4):
     family_scores=[]
     for family in sorted({r['family_group'] for r in train}):
      model_scores=[]
      for model in sorted({r['model'] for r in train if r['family_group']==family}):
       modelrows=[r for r in train if r['model']==model]
       model_scores.append(next(r['targets']['energy_j_per_image']['mean'] for r in modelrows if r['batch_size']==b)/min(r['targets']['energy_j_per_image']['mean'] for r in modelrows))
      family_scores.append(st.mean(model_scores))
     policy_scores[b]=st.mean(family_scores);close(policy_scores[b],batch['training_policy_scores'][str(b)])
    assert min(policy_scores,key=lambda b:(policy_scores[b],-b))==batch['choices']['training_policy']
    assert max(batch['predicted_ties'])==batch['choices']['predicted'];counts['batch_regrets']+=1
   vals=[p for p in pp if p['cohort']==entry['cohort'] and p['method']==entry['method'] and (entry['cohort']!='historical_oof' or p['family_group']==entry['held_out_family'])]
   chosen=next(p for p in vals if p['condition_id']==entry['architecture_and_batch']['predicted_choice'])
   close(chosen['actual']/min(p['actual'] for p in vals)-1,entry['architecture_and_batch']['regret'])
  # Same V5 reference must match its independently reselected historic procedure.
  before=read(OUT/(ds+'-v5-independent-energy-replay.json'))['predictions']
  for p in [p for p in pp if p['cohort']=='historical_oof' and p['method']=='A_v5']:
   old=next(a for a in before if a['method']=='v5_compute_weights' and ds+'::'+a['condition_id']==p['condition_id']);close(old['predicted'],p['predicted'])
  final=read(folder/'final-model-seal.json');assert sha(folder/'final-models.json')==final['files']['final-models.json']
  largest.extend(dict(dataset=ds,**p) for p in sorted([p for p in pp if p['method']=='A_nested_joint' and p['cohort']=='historical_oof'],key=lambda p:abs(p['predicted']-p['actual'])/p['actual'],reverse=True)[:3])
  print('Independent V7 replay passed: '+ds,flush=True)
 assert counts['fits']==8880
 for name,h in read(OUT/'protection-before.json').items():assert sha(ROOT/name)==h,name
 result=dict(status='passed',**counts,old_files_preserved=len(read(OUT/'protection-before.json')),
  raw_source_hashes_verified=len(read(OUT/'source-hashes.json')),large_gpu_excluded=True,reserved_six_excluded_from_training=True,
  timing_refits=0,device_queries=0,legacy_timing_route_selection_bias_not_removed=True,largest_joint_failures=largest)
 receipt=OUT/'independent-verification.json'
 if receipt.exists():assert read(receipt)==result,'Existing receipt differs; do not replace it'
 else:save(receipt,result)
 print(json.dumps({k:v for k,v in result.items() if k!='largest_joint_failures'},indent=2))

if __name__=='__main__':verify()
