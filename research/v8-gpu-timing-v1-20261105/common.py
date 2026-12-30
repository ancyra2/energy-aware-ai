from pathlib import Path
import json,hashlib,importlib.util,sys
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
FEATURE=ROOT/'artifacts/analysis/v8-operator-aware-v1-20261105'
PRIOR=ROOT/'research/v8-operator-aware-v1-20261105'
OUT=ROOT/'artifacts/analysis/v8-gpu-timing-v1-20261105'
BASE=ROOT/'artifacts/analysis/v6-gpu-timing-v1-20261103'
spec=importlib.util.spec_from_file_location('v8_primitives',PRIOR/'modeling.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
from energy_benchmark.benchmark import v6_timing as v
DATASETS=('gpu_short','gpu_long','gpu_large');TARGETS=('forward_ms_per_image','pipeline_ms_per_image')
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def verify(mapping):
 for n,h in mapping.items():
  if sha(ROOT/n)!=h:raise ValueError('Source changed: '+n)
def feature_pool():return {(r['model'],r['batch_size']):r for r in read(FEATURE/'model-batch.json')}
def load_rows():
 pool=feature_pool();rows=[]
 for c in read(ROOT/'artifacts/analysis/v6-static-features-v1-20261103/condition_targets.json')['conditions']:
  if c['dataset_id'] not in DATASETS:continue
  f=pool[c['model'],c['batch_size']];assert f['checkpoint_sha256']==c['checkpoint_sha256'] and f['role']=='development20'
  rows.append({**f,**{k:c[k] for k in ['condition_id','dataset_id','repeat_run_ids','processed_images_per_repeat']},'targets':{k:c['targets'][k] for k in TARGETS}})
 return sorted(rows,key=lambda r:r['condition_id'])
def assert_split(tr,te):
 assert not {r['model'] for r in tr}&{r['model'] for r in te}
 assert not {r['family_group'] for r in tr}&{r['family_group'] for r in te}
 assert not {r['condition_id'] for r in tr}&{r['condition_id'] for r in te}
def metrics(preds):
 out=[]
 for method in sorted({p['method'] for p in preds}):
  pp=[p for p in preds if p['method']==method]
  for scope,key in [('pooled',None),('family','family_group'),('model','model'),('batch','batch_size')]:
   for name in ['pooled'] if key is None else sorted({p[key] for p in pp}):
    rr=pp if key is None else [p for p in pp if p[key]==name]
    out.append(dict(method=method,scope=scope,group=name,**v.scores(rr)))
 return out
