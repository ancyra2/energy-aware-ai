"""Portable Pi-only assets/identities;never bind this laptop as a Pi."""
from pathlib import Path
import hashlib,importlib.util,json,math
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;VERSION=HERE.name
ASSETS=ROOT/'artifacts/analysis/v9-pi-direct-preparation-v1-20261107'
REG=ROOT/'artifacts/registrations'/VERSION;RESULTS=ROOT/'artifacts/results'/VERSION;OUT=ROOT/'artifacts/analysis'/VERSION
BASE=ROOT/'research/v8-40cnn-expansion-v1-20261106'
DEV=('convnext_nano','dpn68','rexnet_100','hrnet_w18','ese_vovnet19b_dw','repvit_m0_9')
HOLD=('convnext_atto','mobilenetv4_conv_small','resnet34','regnety_008','dla34','cspresnet50','res2net50_48w_2s','repvit_m1_1')
MVERSION='v9-pi32-modeling-v1-20261107';MREG=ROOT/'artifacts/registrations'/MVERSION;MOUT=ROOT/'artifacts/analysis'/MVERSION
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def require(ok,why):
    if not ok:raise ValueError(why)
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def verify(mapping):
    for n,h in mapping.items():require(sha(ROOT/n)==h,'Pinned Pi file changed:'+n)
def close(x,y):return math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-12)
def check_assets():
    seal=read(ASSETS/'seal.json');require(seal['version']==VERSION,'Wrong portable assets');verify(seal['files'])
    for stage,names,count in [('main',DEV,54),('test',HOLD,72)]:
        p=read(ASSETS/'plans'/f'{stage}.json');w=p['workload'];jobs=p['schedule']
        require(p['version']==VERSION and p['dataset']=='pi' and p['stage']==stage and tuple(p['models'])==names and len(jobs)==count,'Exact six-development/eight-test roles')
        require(w['batch_sizes']==[1,2,4] and w['repeats']==3 and w['warmup_images']==40 and w['measured_images']==300 and w['panel_images']==100 and w['panel_cycles']==3 and w['threads']==4,'Preserve Pi workload')
        require(w['start_temp_max']==58 and w['cooldown_seconds']==10 and w['settling_seconds']==10 and w['timing_mode']=='nominal_write_time' and w['thermal_admission'] is True,'Preserve original Pi thermal/estimator protocol')
        require({(r['model'],r['batch_size'],r['repeat_index']) for r in jobs}=={(m,b,k) for m in names for b in (1,2,4) for k in (1,2,3)},'Exact genuine process-repeat schedule')
    return dict(status='verified_portable_pi_files_only',development_runs=54,test_runs=72,hardware_runs=0,weights_verified=False)
