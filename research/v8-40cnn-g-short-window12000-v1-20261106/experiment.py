"""Owner-only qualification of a separate 12000-image small-batch protocol."""
from copy import deepcopy
from pathlib import Path
import argparse, importlib.util, json, sys

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
BASE=ROOT/'research/v8-40cnn-expansion-v1-20261106'
sys.path[:0]=[str(BASE),str(ROOT/'src'),str(ROOT/'scripts')]
import campaign as expansion
from common import BRIDGE,DEV,HOLD,PREP,read,save,sha,require,verify_files
from prospective_v6_input_adapter_v2 import bind
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
SOURCE_DIR=ROOT/'research/v8-40cnn-g-short-duration-v1-20261106'
source=load('window12000_frozen_controller',SOURCE_DIR/'experiment.py')
scheduler=load('window12000_frozen_scheduler',BASE/'prepare.py')
VERSION=HERE.name;MODULE='research.'+VERSION+'.experiment'
REG=ROOT/'artifacts/registrations'/VERSION;RESULTS=ROOT/'artifacts/results'/VERSION
DURATION=ROOT/'artifacts/analysis'/SOURCE_DIR.name
PARITY=source.PARITY
CELLS=tuple((model,b) for model in BRIDGE for b in [1,2,4]);LENGTHS=(12000,)
source_plan=source.source_plan
prerequisite_paths=source.prerequisite_paths

def acquisition_plan():
    p=deepcopy(expansion.check('g_short','bridge'))
    p['workload'].update(measured_images=12000,panel_cycles=120,batch_sizes=[1,2,4])
    # The original acquisition stage/namespace remain for its strict bridge
    # allowlist and identity binding. Canonical jobs have the new protocol ID.
    return p

def schedule(base):
    w=base['workload'];require(w['measured_images']==12000 and w['panel_cycles']==120 and w['batch_sizes']==[1,2,4],'Wrong long-window workload')
    rows=scheduler.bridge_schedule(BRIDGE,[1,2,4],w)
    return [{**e,'id':f"qualification-{e['sequence_index']:03d}",'measured_images':12000,
             'checkpoint_sha256':base['checkpoints'][e['model']]['sha256']} for e in rows]

def validate_schedule(rows,base):
    require(rows==schedule(base),'Exact 27-job three-model/three-batch/three-repeat control grid required')
    require(not {r['model'] for r in rows}&set(DEV+HOLD),'New DEV and holdout execution excluded')

def check_gates():
    source.check_gates()
    require(read(DURATION/'audit.json')['status']=='verified_duration_diagnostic_only_main_remains_blocked','Reviewed duration diagnostic required')
    require(not (REG/'claims/main.json').exists(),'This registration cannot enable new-model main acquisition')

def register():
    require(not REG.exists(),'Preserve registration; no replacement')
    source.check();check_gates();base=acquisition_plan();rows=schedule(base);validate_schedule(rows,base)
    inputs={**read(PREP/'inputs.json'),**read(source.REG/'inputs.json')};protection={**read(source.REG/'protection.json')}
    for d in [DURATION,PARITY,ROOT/'artifacts/analysis/v8-40cnn-g-short-stability-review-v1-20261106',ROOT/'artifacts/analysis/v8-40cnn-intel-main-review-v1-20261106']:
        verify_files(read(d/'seal.json')['files']);protection.update(read(d/'seal.json')['files'])
        inputs[str((d/'seal.json').relative_to(ROOT))]=sha(d/'seal.json')
    for path in [*prerequisite_paths().values(),PREP/'seal.json',PREP/'plans/g_short-bridge.json',SOURCE_DIR/'experiment.py',SOURCE_DIR/'audit.py',BASE/'prepare.py',*HERE.glob('*.py'),*HERE.glob('*.md')]:
        inputs[str(path.relative_to(ROOT))]=sha(path)
    references=[c for c in read(DURATION/'audit.json')['conditions'] if c['measured_images']==12000]
    require(len(references)==3 and {(r['model'],r['batch_size']) for r in references}==set(source.CELLS),'Three exact-length reference cells required')
    p=dict(version=VERSION,dataset='g_short_window12000',stage='qualification',models=list(BRIDGE),
        workload=base['workload'],expansion_acquisition_plan=base,schedule=rows,result_directory=str(RESULTS.relative_to(ROOT)),
        **{k:sha(v) for k,v in prerequisite_paths().items()},duration_reference_sha256=sha(DURATION/'audit.json'),
        same_length_reference_conditions=references,automatic_main_acceptance=False,owner_terminal_only=True,
        new_dev_execution_allowed=False,holdout_execution_allowed=False,physical_validation=False,
        precision_review_cv_percent=10,precision_rule='Any cell sample energy CV >10% requires review; practical descriptive criterion, not sensor accuracy or significance',
        reference_review_rule='Only three exact model/batch/12000-image reference cells: unchanged original compare_bridge (10% or three-SE energy,10% mean timing) and cohort mean-energy ratio [2/3,1.5]. Six remaining cells have no same-length historical reference.',
        scope='27 old-model controls only. Original300-image SHORT labels and flagged bridge remain. No pooled targets, replacement, correction, fit or new-model main launch.')
    verify_files(inputs);verify_files(protection);REG.mkdir(parents=True)
    save(REG/'plan.json',p);save(REG/'inputs.json',inputs);save(REG/'protection.json',protection)
    save(REG/'seal.json',dict(version=VERSION,files={str(f.relative_to(REG)):sha(f) for f in REG.iterdir() if f.is_file()}))
    return check()

def check():
    expansion.check();check_gates();seal=read(REG/'seal.json');require(seal['version']==VERSION,'Wrong protocol version')
    for n,h in seal['files'].items():require(sha(REG/n)==h,'Registration changed: '+n)
    verify_files(read(REG/'inputs.json'));verify_files(read(REG/'protection.json'));p=read(REG/'plan.json')
    require(p['version']==VERSION and p['dataset']=='g_short_window12000' and p['stage']=='qualification','Wrong qualification identity')
    require(p['expansion_acquisition_plan']==acquisition_plan(),'Derived acquisition plan differs')
    validate_schedule(p['schedule'],p['expansion_acquisition_plan'])
    for k,v in prerequisite_paths().items():require(p[k]==sha(v),'Prerequisite drift: '+k)
    require(p['duration_reference_sha256']==sha(DURATION/'audit.json'),'Duration reference changed')
    return p

def controller(fn):
    """Reuse tested controller code objects; never rewrite measured execution."""
    return bind(fn,ROOT=ROOT,HERE=HERE,REG=REG,RESULTS=RESULTS,VERSION=VERSION,MODULE=MODULE,
                check=check,execute=execute,source_plan=source_plan,prerequisite_paths=prerequisite_paths,expansion=expansion)
def execute(*args,**kwargs):return controller(source.execute)(*args,**kwargs)
def run(**kwargs):return controller(source.run)(**kwargs)
def worker(*args,**kwargs):return controller(source.worker)(*args,**kwargs)

def cli(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--register',action='store_true');mode.add_argument('--run',action='store_true');mode.add_argument('--audit',action='store_true');mode.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--applications-closed',action='store_true');a=parser.parse_args(argv)
    if a.run and not a.applications_closed:parser.error('Owner --run requires --applications-closed')
    if a.applications_closed and not a.run:parser.error('Acknowledgement applies only to --run')
    if a.register:p=register();r=dict(status='registered_files_only',jobs=len(p['schedule']),real_workloads_launched=0)
    elif a.run:r=run(applications_closed=True)
    elif a.worker:r=worker(a.worker)
    elif a.audit:r=load('window12000_saved_audit',HERE/'audit.py').audit()
    else:p=check();r=dict(status='verified_files_only',jobs=len(p['schedule']),real_workloads_launched=0)
    print(json.dumps(r,indent=2));return 1 if a.run and r['status']!='completed' else 0
if __name__=='__main__':raise SystemExit(cli())
