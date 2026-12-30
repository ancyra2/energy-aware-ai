"""Freeze20-train/6-test forecasts; no fit, target access or device work."""
import gzip,json,hashlib
from pathlib import Path
from energy_benchmark.benchmark import v6_timing as v
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
TRAIN=ROOT/'artifacts/analysis/gpu-g-modeling-v1-20261105'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def main():
 seal=read(ROOT/'research/gpu-g-modeling-v1-20261105/seal.json')
 for n,h in seal['files'].items():assert sha(ROOT/n)==h,n
 prep=ROOT/'artifacts/analysis/v6-prospective-preparation-v1-20261104'
 for n,h in read(prep/'seal.json')['files'].items():assert sha(prep/n)==h,n
 identities={x['model']:x for x in read(prep/'model-identities.json')['models']}
 train=read(TRAIN/'rows.json');trainids={x['condition_id'] for x in train};trainmodels={x['model'] for x in train}
 assert len(trainmodels)==20 and not trainmodels&set(identities)
 rows=[]
 for f in read(prep/'batch-features.json')['rows']:
  b=f['features']['batch_size'];model=f['model']
  if b not in [8,16,32,64]:continue
  assert f['checkpoint_sha256']==identities[model]['checkpoint_sha256']
  rows.append(dict(condition_id=f'gpu_g_six::{model}:batch={b}',model=model,batch_size=b,
    family_group=identities[model]['family_group'],features=f['features'],checkpoint_sha256=f['checkpoint_sha256']))
 assert len(rows)==24
 predictions=[];selected={};hashes={}
 for target in read(TRAIN/'registration.json')['targets']:
  folder=TRAIN/'gpu_g_large'/target;final=read(folder/'final.json');selected[target]=final['selected']
  with gzip.open(folder/'fits.jsonl.gz','rt') as f:states={s['fit_id']:s for s in map(json.loads,f)}
  for alias,cid in {**{k:k for k in final['candidate_fit_ids']},**final['selected']}.items():
   state=states[final['candidate_fit_ids'][cid]];assert set(state['training_condition_ids'])==trainids
   result=v.predict(state,rows)
   for i,r in enumerate(rows):predictions.append(dict(target=target,method=alias,candidate=cid,condition_id=r['condition_id'],model=r['model'],batch_size=r['batch_size'],predicted=result['values'][i],actual=None,range_violations=result['range_violations'][i]))
  hashes[str((folder/'fits.jsonl.gz').relative_to(ROOT))]=sha(folder/'fits.jsonl.gz')
 save(HERE/'test-features.json',rows);save(HERE/'frozen-predictions.json',predictions)
 save(HERE/'forecast-seal.json',dict(training_models=sorted(trainmodels),test_models=sorted(identities),test_conditions=24,
  targets=list(selected),selected_from_training_only=selected,model_archives=hashes,
  files={str(p.relative_to(ROOT)):sha(p) for p in [HERE/'forecast.py',HERE/'test-features.json',HERE/'frozen-predictions.json',TRAIN/'rows.json',ROOT/'research/gpu-g-modeling-v1-20261105/seal.json',prep/'batch-features.json']},
  no_refit=True,actuals_null=True,qualification='Held-out architectures with known historical outcomes and prior ConvMixer diagnostics; not blind novel-architecture validation'))
 print({'conditions':24,'forecasts':len(predictions),'targets':len(selected),'new_fits':0})
if __name__=='__main__':main()
