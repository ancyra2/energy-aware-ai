"""Owner-terminal paired comparison of the two saved G acquisition paths.

Defaults to file verification. Registration/audit do not access a device or model.
"""
from copy import deepcopy
from datetime import datetime,UTC
import argparse,importlib.util,json,signal,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
BASE=ROOT/'research/v8-40cnn-expansion-v1-20261106'
sys.path[:0]=[str(BASE),str(ROOT/'src'),str(ROOT/'scripts')]
import campaign as expansion
from common import BRIDGE,HOLD,DEV,PREP,read,save,sha,require,verify_files
from prospective_v6_input_adapter_v2 import bind

VERSION='v8-40cnn-g-short-source-parity-v1-20261106'
MODULE='research.'+VERSION+'.experiment'
REG=ROOT/'artifacts/registrations'/VERSION
RESULTS=ROOT/'artifacts/results'/VERSION
PROPOSAL=ROOT/'artifacts/analysis/v8-40cnn-local-execution-v1-20261106/g-short-source-parity-diagnostic-proposal.json'
OLD=ROOT/'research/gpu-g-short-twenty-v1-20261106'
ARMS=('historical_G_worker','expansion_G_adapter')

def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def validate_schedule(rows):
 from collections import Counter
 require(len(rows)==36 and [r['sequence_index'] for r in rows]==list(range(1,37)),'Exactly 36 ordered diagnostic jobs required')
 counts=Counter((r['model'],r['batch_size'],r['arm']) for r in rows)
 require(counts==Counter({(m,b,a):3 for m in BRIDGE for b in [1,4] for a in ARMS}),'Fixed three old CNNs/two batches/two paths only')
 require(not {r['model'] for r in rows}&set(DEV+HOLD),'New DEV/holdout costs excluded from diagnostic')
 for i in range(0,36,2):
  a,b=rows[i:i+2]
  require(a['pair_id']==b['pair_id']==i//2+1 and {a['arm'],b['arm']}==set(ARMS),'Adjacent complete pair required')
  require(all(a[k]==b[k] for k in ['model','batch_size','repeat_index','warmup','iterations','checkpoint_sha256']),'Paired workloads differ')
 require(Counter(r['arm'] for r in rows[::2])==Counter({a:9 for a in ARMS}),'First-arm balance differs')
 for m,b,a in counts:
  require({r['repeat_index'] for r in rows if (r['model'],r['batch_size'],r['arm'])==(m,b,a)}=={1,2,3},'Duplicate/missing repeats')
 require(all(r['warmup']*r['batch_size']==40 and r['iterations']*r['batch_size']==r['measured_images']==r['processed_images']==300 for r in rows),'SHORT work changed')

def register():
 require(not REG.exists(),'Preserve existing registration')
 expansion.check();ready=expansion.receipt('readiness','g_short')
 trigger=PREP/'receipts/g_short-bridge.json';flagged=read(trigger)
 require(flagged['status']=='review_required' and flagged['review_flags'],'Diagnostic requires the retained flagged bridge')
 verify_files(flagged['raw_hashes'])
 require(not (PREP/'claims/g_short-main.json').exists(),'Main must remain unstarted')
 proposal=read(PROPOSAL);base=expansion.check('g_short','bridge');oldplan=read(OLD/'plan.json');schedule=[];references={}
 files=dict(read(PREP/'inputs.json'))
 for row in proposal['schedule']:
  e={**row,'id':f"parity-{row['sequence_index']:03d}-{row['arm']}",'processed_images':300,'checkpoint_sha256':base['checkpoints'][row['model']]['sha256']};schedule.append(e)
  reference=next(r for r in oldplan['references'].values() if r['model']==e['model'] and r['config']['batch_size']==e['batch_size'])
  require(reference['checkpoint']['sha256']==e['checkpoint_sha256'] and reference['panel_sample_ids']==base['panel_sample_ids'] and reference['config']['warmup']==e['warmup'] and reference['config']['iterations']==e['iterations'],'Historical worker reference differs')
  if e['arm']==ARMS[0]:references[e['id']]=reference
  for p in [Path(reference['reference_inference']),ROOT/reference['checkpoint_audit']]:files[str(p.relative_to(ROOT))]=sha(p)
 validate_schedule(schedule)
 paths=[PROPOSAL,OLD/'plan.json',OLD/'isolation.py',OLD/'worker_impl.py',ROOT/'research/gpu-query-isolation-v1-20261105/isolation.py',ROOT/'research/gpu-query-isolation-v1-20261105/review_results.py',ROOT/'research/v8-40cnn-local-review-v1-20261106/review_g_short_bridge.py',ROOT/'research/v8-40cnn-local-review-v1-20261106/audit_intel_main.py',PREP/'seal.json',PREP/'plans/g_short-bridge.json',PREP/'bindings/g_short.json',PREP/'receipts/g_short-readiness.json',trigger,*HERE.glob('*.py'),*HERE.glob('*.md')]
 files.update({str(p.relative_to(ROOT)):sha(p) for p in paths})
 protection={**ready['raw_hashes'],**flagged['raw_hashes']}
 for p in [ROOT/'artifacts/analysis/v8-40cnn-intel-main-review-v1-20261106/seal.json',ROOT/'artifacts/analysis/v8-40cnn-g-short-bridge-review-v1-20261106/seal.json']:
  protection.update(read(p)['files']);protection[str(p.relative_to(ROOT))]=sha(p)
 verify_files(files);verify_files(protection)
 p={'version':VERSION,'dataset':'g_short_source_parity','stage':'diagnostic','models':list(BRIDGE),'schedule':schedule,'workload':base['workload'],'expansion_acquisition_plan':base,'historical_worker_plan':{'gpu_uuid':oldplan['gpu_uuid'],'driver':oldplan['driver'],'references':references},'result_directory':str(RESULTS.relative_to(ROOT)),'source_bridge_receipt_sha256':sha(trigger),'runtime_readiness_receipt_sha256':sha(PREP/'receipts/g_short-readiness.json'),'target_binding_sha256':sha(PREP/'bindings/g_short.json'),'source_measurement_contract':'G in both arms: 8 fields at requested100ms, 2 total-energy endpoints, no interval energy polling, 1.2s tail; SHORT300/40, panel100x3, FP32/4threads','first_arm_balance':'9 historical-first/9 adapter-first; per condition2:1 due3 repeats','automatic_main_acceptance':False,'holdout_or_new_dev_enabled':False,'owner_terminal_only':True}
 REG.mkdir(parents=True);save(REG/'plan.json',p);save(REG/'inputs.json',files);save(REG/'protection.json',protection)
 save(REG/'seal.json',{'version':VERSION,'files':{str(p.relative_to(REG)):sha(p) for p in REG.rglob('*') if p.is_file()},'role':'diagnostic_only_no_bridge_waiver'})
 return check()

def check():
 expansion.check();seal=read(REG/'seal.json');require(seal['version']==VERSION,'Diagnostic seal version differs')
 for n,h in seal['files'].items():require(sha(REG/n)==h,'Diagnostic payload changed: '+n)
 verify_files(read(REG/'inputs.json'));verify_files(read(REG/'protection.json'))
 p=read(REG/'plan.json');validate_schedule(p['schedule'])
 require(p['source_bridge_receipt_sha256']==sha(PREP/'receipts/g_short-bridge.json') and read(PREP/'receipts/g_short-bridge.json')['status']=='review_required','Flagged bridge was changed or waived')
 require(p['runtime_readiness_receipt_sha256']==sha(PREP/'receipts/g_short-readiness.json') and p['target_binding_sha256']==sha(PREP/'bindings/g_short.json'),'Prerequisite evidence changed')
 require(not (PREP/'claims/g_short-main.json').exists(),'Main must remain blocked throughout diagnostic')
 return p

def historical_acquisition(plan,entry,folder,*,source=None):
 """The original worker code object, with only its outcome filename redirected."""
 if source is None:source=load('parity_frozen_historical_G',OLD/'isolation.py').worker
 target=folder/'source-historical-outcome.json'
 def output(path,value):
  path=Path(path);save(target if path==folder/'outcome.json' else path,value)
 job={'id':entry['id'],'block':entry['repeat_index'],'position':entry['sequence_index'],'arm':'G','stage':'source_parity','entry':entry}
 cloned=bind(source,save=output)
 cloned(plan['historical_worker_plan'],job,folder)
 o=read(target);require(o['job']==job,'Historical worker returned wrong job')
 return {'entry':entry,'status':o['status'],'inference_json':o['inference_json'],'inference_csv':o['inference_csv'],'statistics':o['statistics'],'energy':o['energy'],'pipeline_anchors_ns':o['pipeline_anchors_ns'],'gpu_identity':o['gpu_identity'],'source_historical_outcome':str(target.relative_to(ROOT))}

def adapter_acquisition(plan,entry,folder,*,source=None):
 if source is None:
  from runtime import acquire
  source=acquire
 return source(plan['expansion_acquisition_plan'],entry,folder,ROOT)

def execute(plan,entry,folder,*,historical=None,adapter=None):
 require(entry in plan['schedule'] and entry['arm'] in ARMS and entry['model'] in BRIDGE,'Unregistered diagnostic source/job')
 if entry['arm']==ARMS[0]:outcome=(historical or historical_acquisition)(plan,entry,folder)
 else:outcome=(adapter or adapter_acquisition)(plan,entry,folder)
 require(outcome['entry']==entry,'Wrong source outcome')
 return {**outcome,'diagnostic_version':VERSION,'source_arm':entry['arm'],'pair_id':entry['pair_id'],'no_main_acceptance':True}

def run(*,applications_closed=False,capture=None,launch=None):
 require(applications_closed is True,'Owner --run --applications-closed required')
 p=check();claimpath=REG/'claims/source-parity.json'
 require(not claimpath.exists() and not RESULTS.exists(),'Diagnostic already claimed; preserve evidence, no repeat/resume')
 if capture is None:expansion.bound('g_short')
 else:expansion.bound('g_short',capture=capture)
 save(claimpath,{'version':VERSION,'dataset':p['dataset'],'stage':'diagnostic','plan_sha256':sha(REG/'plan.json'),'registration_seal_sha256':sha(REG/'seal.json'),'target_binding_sha256':p['target_binding_sha256'],'source_bridge_receipt_sha256':p['source_bridge_receipt_sha256'],'runtime_readiness_receipt_sha256':p['runtime_readiness_receipt_sha256'],'applications_closed':True,'claimed_at_utc':datetime.now(UTC).isoformat()})
 if launch is None:
  from energy_benchmark.benchmark.observer_pilot import launch_worker
  launch=launch_worker
 dispatch=bind(expansion.dispatch,VERSION=VERSION,MODULE=MODULE)
 def interrupted(signum,frame):raise KeyboardInterrupt('Parent termination; stop owned worker and preserve partial diagnostic')
 previous=signal.signal(signal.SIGTERM,interrupted)
 try:return dispatch(p,RESULTS,sha(claimpath),launch=launch)
 finally:signal.signal(signal.SIGTERM,previous)

def worker(path,*,capture=None,acquisition=None):
 path=Path(path).resolve();job=read(path);p=check();entry=job['entry'];claimpath=REG/'claims/source-parity.json';claim=read(claimpath)
 require(job['dataset']==p['dataset'] and job['stage']=='diagnostic' and entry in p['schedule'],'Wrong diagnostic worker identity')
 require(claim['version']==VERSION and claim['dataset']==p['dataset'] and claim['stage']=='diagnostic' and claim['applications_closed'] is True,'Missing explicit owner diagnostic claim')
 require(path==(RESULTS/f"attempt_{entry['sequence_index']:03d}"/'job.json').resolve(),'Worker path outside exclusive job')
 require(job['claim_sha256']==sha(claimpath) and claim['plan_sha256']==sha(REG/'plan.json') and claim['registration_seal_sha256']==sha(REG/'seal.json') and claim['target_binding_sha256']==sha(PREP/'bindings/g_short.json') and claim['source_bridge_receipt_sha256']==sha(PREP/'receipts/g_short-bridge.json') and claim['runtime_readiness_receipt_sha256']==sha(PREP/'receipts/g_short-readiness.json'),'Worker/parent/prerequisite linkage differs')
 bound=expansion.bound('g_short') if capture is None else expansion.bound('g_short',capture=capture)
 require(Path(sys.prefix).resolve()==(ROOT/'.venv-cuda').resolve(),'Both paths require the existing native .venv-cuda')
 save(path.parent/'worker-claim.json',{'entry':entry,'claim_sha256':sha(claimpath),'registration_seal_sha256':sha(REG/'seal.json')})
 save(path.parent/'environment.json',{'outside_measured_interval':True,'environment':bound['environment'],'target_binding_sha256':p['target_binding_sha256']})
 try:
  o=(acquisition or execute)(p,entry,path.parent);save(path.parent/'outcome.json',o);return o
 except BaseException as error:
  save(path.parent/'failure.json',{'entry':entry,'reason':f'{type(error).__name__}: {error}','status':'aborted'});raise

def cli(argv=None):
 parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);mode=parser.add_mutually_exclusive_group()
 mode.add_argument('--register',action='store_true');mode.add_argument('--run',action='store_true');mode.add_argument('--audit',action='store_true');mode.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
 parser.add_argument('--applications-closed',action='store_true');a=parser.parse_args(argv)
 if a.run and not a.applications_closed:parser.error('Owner --run requires --applications-closed')
 if a.applications_closed and not a.run:parser.error('Acknowledgement applies only to --run')
 if a.register:r=register()
 elif a.run:r=run(applications_closed=True)
 elif a.worker:r=worker(a.worker)
 elif a.audit:
  module=load('parity_file_only_audit',HERE/'audit.py');r=module.audit()
 else:
  p=check();r={'status':'verified_files_only','jobs':len(p['schedule']),'pairs':18,'real_workloads_launched':0,'main_still_blocked':True}
 print(json.dumps(r if not a.register else {'status':'registered_files_only','jobs':len(r['schedule']),'pairs':18,'real_workloads_launched':0,'main_still_blocked':True},indent=2))
 return 1 if a.run and r['status']!='completed' else 0
if __name__=='__main__':raise SystemExit(cli())
