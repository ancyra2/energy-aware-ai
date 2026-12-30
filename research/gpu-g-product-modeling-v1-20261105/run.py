"""Counter quotient product diagnostic, frozen timing route, no hardware."""
import gzip,json,hashlib,statistics as st,math
from pathlib import Path
from energy_benchmark.benchmark import v6_timing as v
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
BASE=ROOT/'artifacts/analysis/gpu-g-modeling-v1-20261105';OUT=ROOT/'artifacts/analysis/gpu-g-product-modeling-v1-20261105'
ENERGY='gpu_device_counter_j_per_image';Q='counter_quotient_j_per_s'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def main():
 OUT.mkdir(exist_ok=False)
 seal=read(ROOT/'research/gpu-g-modeling-v1-20261105/seal.json')
 for n,h in seal['files'].items():assert sha(ROOT/n)==h,n
 rows=read(BASE/'rows.json');active=[c for c in v.matrix() if c['status']=='available']
 for r in rows:r['targets'][Q]={'mean':r['targets'][ENERGY]['mean']/(r['targets']['pipeline_ms_per_image']['mean']/1000)}
 timing={}
 with gzip.open(BASE/'gpu_g_large/pipeline_ms_per_image/fits.jsonl.gz','rt') as f:
  for state in map(json.loads,f):
   if state['candidate']['id']=='physics_proxy_3':timing[tuple(state['training_condition_ids'])]=state
 assert len(timing)==37
 save(OUT/'registration.json',dict(candidates=active,timing_preset='physics_proxy_3',reason='Original V6 large-GPU primary preset; fixed before these product scores, using new-G archived coefficients',
  sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),HERE/'SPEC.md',BASE/'rows.json',BASE/'gpu_g_large/pipeline_ms_per_image/fits.jsonl.gz',ROOT/'research/gpu-g-modeling-v1-20261105/seal.json']},
  quotient_definition='mean counter J/image / mean pipeline seconds/image',physical_power=False,unique_fit_budget=1036))
 cache={};preds=[];selections=[];events=[]
 log=gzip.open(OUT/'fits.jsonl.gz','xt')
 def timepred(tr,te):
  state=timing[tuple(sorted(r['condition_id'] for r in tr))]
  assert not set(state['training_condition_ids'])&{r['condition_id'] for r in te}
  assert not {r['family_group'] for r in tr}&{r['family_group'] for r in te}
  events.append(dict(train=state['training_condition_ids'],test=[r['condition_id'] for r in te],fit_id=state['fit_id']))
  return [x/1000 for x in v.predict(state,te)['values']]
 def fit(tr,c):
  key=(c['id'],tuple(sorted(r['condition_id'] for r in tr)))
  if key not in cache:
   state=v.fit(tr,c,Q);state['fit_id']=f'fit-{len(cache)+1:05d}';cache[key]=state;log.write(json.dumps(state,allow_nan=False)+'\n')
  return cache[key]
 def tune(tr):
  trials={c['id']:{'energy':[],'quotient':[]} for c in active}
  for g,itr,ite in v.folds(tr):
   times=timepred(itr,ite)
   for c in active:
    values=v.predict(fit(itr,c),ite)['values']
    trials[c['id']]['energy'].append(st.mean(abs(q*t-r['targets'][ENERGY]['mean']) for q,t,r in zip(values,times,ite)))
    trials[c['id']]['quotient'].append(st.mean(abs(q-r['targets'][Q]['mean']) for q,r in zip(values,ite)))
  choose=lambda cs,key:min(cs,key=lambda c:(st.mean(trials[c['id']][key]),cs.index(c)))
  chosen={'B_energy_selected':choose(active,'energy'),'B_quotient_selected':choose(active,'quotient')}
  for method in sorted({c['method'] for c in active}):chosen['B_'+method]=choose([c for c in active if c['method']==method],'energy')
  selections.append(dict(train=[r['condition_id'] for r in tr],trials=trials,chosen={k:c['id'] for k,c in chosen.items()}))
  return chosen
 try:
  for g,tr,te in v.folds(rows):
   chosen=tune(tr);times=timepred(tr,te)
   aliases={**{'B_preset_'+c['id']:c for c in active},**chosen}
   for alias,c in aliases.items():
    state=fit(tr,c);qs=v.predict(state,te)['values']
    for q,t,r in zip(qs,times,te):
     p=dict(method=alias,candidate=c['id'],fit_id=state['fit_id'],condition_id=r['condition_id'],model=r['model'],family_group=g,batch_size=r['batch_size'],actual=r['targets'][ENERGY]['mean'],predicted=q*t,quotient_prediction=q,timing_prediction_s=t)
     preds.append(p)
     if alias=='B_energy_selected':preds.append({**p,'method':'B_measured_time_DIAGNOSTIC','predicted':q*r['targets']['pipeline_ms_per_image']['mean']/1000})
   qmedian=st.median(r['targets'][Q]['mean'] for r in tr)
   for t,r in zip(times,te):preds.append(dict(method='constant_training_quotient_x_predicted_time',condition_id=r['condition_id'],model=r['model'],family_group=g,batch_size=r['batch_size'],actual=r['targets'][ENERGY]['mean'],predicted=qmedian*t,quotient_prediction=qmedian,timing_prediction_s=t))
   print('Completed '+g,flush=True)
  final=tune(rows)
  for c in active:fit(rows,c)
  assert len(cache)==1036
  save(OUT/'final.json',{'selected':{k:c['id'] for k,c in final.items()},'states':[s for s in cache.values() if len(s['training_condition_ids'])==80]})
  save(OUT/'predictions.json',preds);save(OUT/'selections.json',selections);save(OUT/'timing-contexts.json',events)
  metrics=[]
  for method in sorted({p['method'] for p in preds}):
   pp=[p for p in preds if p['method']==method];assert len(pp)==80
   for scope,key in [('pooled',None),('family','family_group'),('model','model')]:
    for group in ['pooled'] if key is None else sorted({p[key] for p in pp}):
     rr=pp if key is None else [p for p in pp if p[key]==group]
     metrics.append(dict(method=method,scope=scope,group=group,**v.scores(rr)))
  save(OUT/'metrics.json',metrics)
  print(json.dumps([m for m in metrics if m['scope']=='pooled' and not m['method'].startswith('B_preset')],indent=2))
 finally:log.close()
if __name__=='__main__':main()
