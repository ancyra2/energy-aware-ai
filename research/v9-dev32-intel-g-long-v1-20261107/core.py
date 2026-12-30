"""Bounded reused NumPy procedures for protocol-separated known32 development."""
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace
import importlib.util,json,math,sys,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
VERSION=HERE.name;REG=ROOT/'artifacts/registrations'/VERSION;OUT=ROOT/'artifacts/analysis'/VERSION
FEATURE=ROOT/'artifacts/analysis/v8-static-coverage-v2-20261107'
PLAN=ROOT/'artifacts/analysis/v8-40cnn-expansion-v1-20261106/modeling32-plan.json'
DATASETS=('intel','g_long');ENERGY='energy_j_per_image';TIME='pipeline_ms_per_image';QUOTIENT='counter_pipeline_quotient_j_per_s'
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from prospective_v6_input_adapter_v2 import bind
from energy_benchmark.benchmark import v6_timing as timing
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def save(p,x):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def require(ok,why):
    if not ok:raise ValueError(why)
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
feature_math=load('dev32_frozen_feature_math',ROOT/'research/v8-operator-aware-v1-20261105/modeling.py')
def train_guard(rows,y):
    require(rows and len(rows)==len(y),'Empty/mismatched training')
    plan=read(PLAN);require(all(r['role']=='development32' and r['model'] in plan['development_models'] and r['model'] not in plan['holdout_models'] for r in rows),'Only fixed32 DEV can train')
    require(len({r['dataset_id'] for r in rows})==1 and rows[0]['dataset_id'] in DATASETS,'No protocol pooling')
    batches=(1,2,4) if rows[0]['dataset_id']=='intel' else (8,16,32,64)
    require(all(r['batch_size'] in batches for r in rows),'Wrong batch protocol')
    require(np.isfinite(y).all() and (np.asarray(y)>0).all(),'Positive finite target required')

previous=sys.modules.get('common');sys.modules['common']=SimpleNamespace(feature_math=feature_math,timing=timing,train_guard=train_guard)
try:v8=load('dev32_frozen_v8_math',ROOT/'research/v8-energy-v1-20261106/models.py')
finally:
    if previous is None:sys.modules.pop('common',None)
    else:sys.modules['common']=previous
fit_v8=bind(v8.fit,train_guard=train_guard)

def candidates():return v8.matrix()
def references():
    allc=timing.matrix();ridges=[c for c in allc if c['method']=='ridge']
    bases=[dict(c,id='v7_'+c['id']) for c in allc if c['id'] in ('physics_proxy_2','physics_proxy_4')]
    time=next(dict(c,id='time_'+c['id']) for c in allc if c['id']=='physics_proxy_3')
    return ridges,bases,time
def folds(rows):
    for family in sorted({r['family_group'] for r in rows}):
        yield family,[r for r in rows if r['family_group']!=family],[r for r in rows if r['family_group']==family]
def feature_columns(candidate):
    if candidate['kind']=='C':return ['ln1p_conv_kernel_area_mac_weighted']
    common=['ln_total_macs','ln_weight_bytes','ln_batch','inverse_batch']
    return {'F0':list(timing.FEATURE_SETS['operator_mix']),
        'F1':common+['depthwise_mac_fraction','pointwise_mac_fraction','linear_mac_fraction','ln1p_eligible_calls'],
        'F2':common+['ln1p_conv_kernel_area_mac_weighted','ln1p_conv_output_channels_mac_weighted','ln1p_conv_output_spatial_area_mac_weighted','large_kernel_depthwise_mac_fraction'],
        'F3':common+['ln1p_tensor_path_call_depth','ln1p_extra_tensor_consumer_edges','residual_like_add_per_eligible_call','ln1p_abstract_out_of_place_live_bytes_batch1'],
        'F4':['spatial_plus_grouped_conv_macs','depthwise_conv_macs','pointwise_conv_macs','linear_macs','legacy_other_tensor_visit_bytes','weight_bytes_per_batch_plus_legacy_visit_bytes','inverse_batch']}[candidate['group']]
def split_guard(tr,te):
    for key in ('condition_id','model','family_group'):
        require(not ({r[key] for r in tr}&{r[key] for r in te}),'Split leakage: '+key)
    require(not ({x for r in tr for x in r['repeat_run_ids']}&{x for r in te for x in r['repeat_run_ids']}),'Repeat leakage')
def architecture_mae(records,actual='actual',predicted='predicted'):
    require(records and all(type(r[predicted]) in (int,float) and math.isfinite(r[predicted]) for r in records),'Missing/nonfinite prediction')
    names=sorted({r['model'] for r in records})
    return float(np.mean([np.mean([abs(r[predicted]-r[actual]) for r in records if r['model']==name]) for name in names]))
def choose(scores,cs):
    valid=[c for c in cs if scores.get(c['id']) is not None]
    return min(valid,key=lambda c:(scores[c['id']],cs.index(c))) if valid else None
def verify_hashes(mapping):
    for name,digest in mapping.items():require(sha(ROOT/name)==digest,'Changed pinned file: '+name)
