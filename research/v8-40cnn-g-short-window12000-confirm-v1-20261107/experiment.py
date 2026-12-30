"""One owner-requested fixed confirmation block; prior failures stay preserved."""
from pathlib import Path
import argparse,importlib.util,json,sys
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
BASE=ROOT/'research/v8-40cnn-expansion-v1-20261106';sys.path[:0]=[str(BASE),str(ROOT/'src'),str(ROOT/'scripts')]
import campaign as expansion
from common import BRIDGE,DEV,HOLD,PREP,read,save,sha,require,verify_files
from prospective_v6_input_adapter_v2 import bind
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
PARENT_DIR=ROOT/'research/v8-40cnn-g-short-window12000-v1-20261106'
parent=load('short_confirm_frozen_qualification',PARENT_DIR/'experiment.py')
SOURCE_DIR=parent.SOURCE_DIR;source=parent.source;PARITY=parent.PARITY
OLD=ROOT/'artifacts/analysis'/PARENT_DIR.name
DURATION=parent.DURATION
VERSION=HERE.name;MODULE='research.'+VERSION+'.experiment'
REG=ROOT/'artifacts/registrations'/VERSION;RESULTS=ROOT/'artifacts/results'/VERSION
CELLS=parent.CELLS;LENGTHS=(12000,)
acquisition_plan=parent.acquisition_plan;schedule=parent.schedule;validate_schedule=parent.validate_schedule
source_plan=parent.source_plan;prerequisite_paths=parent.prerequisite_paths

def check_gates():
    parent.check_gates()
    require(read(OLD/'qualification-review.json')['status']=='review_required','Preserve the prior flagged qualification')
    require(not (REG/'claims/main.json').exists(),'Confirmation cannot enable main')

def register():
    require(not REG.exists(),'Preserve confirmation registration');parent.check();check_gates()
    oldseal=read(OLD/'seal.json');verify_files(oldseal['files']);verify_files(read(OLD/'qualification-seal.json')['files'])
    base=acquisition_plan();rows=schedule(base);validate_schedule(rows,base)
    inputs=dict(read(parent.REG/'inputs.json'));protection={**read(parent.REG/'protection.json'),**oldseal['files']}
    for path in [OLD/'seal.json',OLD/'qualification-seal.json',OLD/'audit.json',OLD/'qualification-review.json',PARENT_DIR/'experiment.py',PARENT_DIR/'audit.py',SOURCE_DIR/'experiment.py',SOURCE_DIR/'audit.py',*HERE.glob('*.py'),*HERE.glob('*.md')]:
        inputs[str(path.relative_to(ROOT))]=sha(path)
    # Completed32 modeling is protected as a separate, unchanged prior study.
    modeldir=ROOT/'artifacts/analysis/v9-dev32-intel-g-long-v1-20261107'
    for path in [modeldir/'seal.json',modeldir/'model-seal.json',modeldir/'final-models.json']:
        protection[str(path.relative_to(ROOT))]=sha(path)
    refs=read(OLD/'audit.json')['conditions'];require(len(refs)==9,'Nine same-length first-block references required')
    p=dict(version=VERSION,dataset='g_short_window12000_confirmation',stage='confirmation',models=list(BRIDGE),schedule=rows,
        workload=base['workload'],expansion_acquisition_plan=base,result_directory=str(RESULTS.relative_to(ROOT)),
        **{k:sha(v) for k,v in prerequisite_paths().items()},same_length_reference_conditions=refs,
        prior_audit_sha256=sha(OLD/'audit.json'),prior_qualification_sha256=sha(OLD/'qualification-review.json'),
        owner_request='Bir dha deneyelim belki kararlı çıkar gpu sohrt',additional_blocks_allowed=1,
        precision_review_cv_percent=10,automatic_main_acceptance=False,new_dev_execution_allowed=False,holdout_execution_allowed=False,
        analysis='Report all27 new controls,nine old/new contrasts and all54 balanced first+confirmation observations (six/cell). Also show all63 available12000-image controls including the nine original duration-study observations (nine or six/cell). Do not replace any earlier failed flag or select a favorable block.',
        physical_validation=False,owner_terminal_only=True)
    verify_files(inputs);verify_files(protection);REG.mkdir(parents=True)
    save(REG/'plan.json',p);save(REG/'inputs.json',inputs);save(REG/'protection.json',protection)
    save(REG/'seal.json',dict(version=VERSION,files={x.name:sha(x) for x in REG.iterdir() if x.is_file()}));return check()

def check():
    expansion.check();check_gates();s=read(REG/'seal.json');require(s['version']==VERSION,'Wrong confirmation version')
    for n,h in s['files'].items():require(sha(REG/n)==h,'Confirmation registration differs')
    verify_files(read(REG/'inputs.json'));verify_files(read(REG/'protection.json'));p=read(REG/'plan.json')
    require(p['version']==VERSION and p['dataset']=='g_short_window12000_confirmation' and p['stage']=='confirmation','Wrong study identity')
    require(p['expansion_acquisition_plan']==acquisition_plan(),'Acquisition plan changed');validate_schedule(p['schedule'],p['expansion_acquisition_plan'])
    require(p['prior_audit_sha256']==sha(OLD/'audit.json') and p['prior_qualification_sha256']==sha(OLD/'qualification-review.json'),'Old qualification changed')
    for k,v in prerequisite_paths().items():require(p[k]==sha(v),'Prerequisite drift')
    return p

def controller(fn):
    return bind(fn,ROOT=ROOT,HERE=HERE,REG=REG,RESULTS=RESULTS,VERSION=VERSION,MODULE=MODULE,
                check=check,execute=execute,source_plan=source_plan,prerequisite_paths=prerequisite_paths,expansion=expansion)
def execute(*args,**kwargs):return controller(source.execute)(*args,**kwargs)
def run(**kwargs):return controller(source.run)(**kwargs)
def worker(*args,**kwargs):return controller(source.worker)(*args,**kwargs)

def cli(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);mode=p.add_mutually_exclusive_group()
    mode.add_argument('--register',action='store_true');mode.add_argument('--run',action='store_true');mode.add_argument('--audit',action='store_true');mode.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--applications-closed',action='store_true');a=p.parse_args(argv)
    if a.run and not a.applications_closed:p.error('Owner --run requires --applications-closed')
    if a.applications_closed and not a.run:p.error('Acknowledgement only applies to --run')
    if a.register:r=register();r=dict(status='registered_files_only',jobs=len(r['schedule']),real_workloads_launched=0)
    elif a.run:r=run(applications_closed=True)
    elif a.worker:r=worker(a.worker)
    elif a.audit:r=load('confirmation_saved_review',HERE/'audit.py').audit()
    else:r=check();r=dict(status='verified_files_only',jobs=len(r['schedule']),real_workloads_launched=0)
    print(json.dumps(r,indent=2));return 1 if a.run and r['status']!='completed' else 0
if __name__=='__main__':raise SystemExit(cli())
