"""Owner-terminal GPU runtime readiness, using the original V6 diagnostic code.

File-only by default. No worker energy label; source API checked before workers.
The sealed G bridge/main workers and failed v1 evidence stay unchanged.
"""
import argparse,json,math,sys
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime,UTC
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
BASE=ROOT/'research/v8-40cnn-expansion-v1-20261106'
sys.path[:0]=[str(BASE),str(ROOT/'src'),str(ROOT/'scripts')]
import campaign as original
from common import DEV,HOLD,PREP,read,save,sha,require,verify_files
from prospective_v6_input_adapter_v2 import bind

VERSION='v8-40cnn-gpu-readiness-v2-20261106'
MODULE='research.'+VERSION+'.readiness'
REG=ROOT/'artifacts/registrations'/VERSION
DATASETS=('g_short','g_long')

def prepare():
 require(not REG.exists(),'Preserve existing readiness registration')
 original.check()
 paths=[*HERE.glob('*.py'),*HERE.glob('*.md'),ROOT/'scripts/prospective_v6_local_readiness_v2.py',ROOT/'scripts/prospective_v6_input_adapter_v2.py',PREP/'seal.json']
 paths += [PREP/'bindings'/f'{ds}.json' for ds in DATASETS]
 failed=ROOT/'artifacts/results/v8-40cnn-expansion-v1-20261106/g_short/readiness'
 require(read(failed/'summary.json')['status']=='aborted','Retain documented v1 failure')
 protection={str(p.relative_to(ROOT)):sha(p) for p in failed.rglob('*') if p.is_file()}
 cp=PREP/'claims/g_short-readiness.json';protection[str(cp.relative_to(ROOT))]=sha(cp)
 plans={}
 for ds in DATASETS:
  p=deepcopy(original.check(ds,'readiness'))
  p.update(version=VERSION,group=ds,base_dataset=ds,panel_images=p['workload']['panel_images'],measured_images=p['workload']['measured_images'],energy_in_measured_interval=False,energy_labels_produced=False,source_capability_scope='One endpoint before workers, not a short-window delta',parent_preparation_seal_sha256=sha(PREP/'seal.json'),base_readiness_plan_sha256=sha(PREP/'plans'/f'{ds}-readiness.json'),binding_sha256=sha(PREP/'bindings'/f'{ds}.json'),result_directory=str(Path('artifacts/results')/VERSION/ds),oom_policy='Stop on first failed cell; no fallback, reduction or retry',supersedes='Runtime readiness only; failed G SHORT v1 stays aborted; unused G LONG v1 plan is preserved')
  require(tuple(p['models'])==DEV and not set(p['models'])&set(HOLD),'Fixed six-DEV scope only')
  plans[ds]=p
 REG.mkdir(parents=True)
 for ds,p in plans.items():save(REG/'plans'/f'{ds}.json',p)
 save(REG/'protection.json',protection)
 save(REG/'inputs.json',{str(p.relative_to(ROOT)):sha(p) for p in paths})
 save(REG/'seal.json',{'version':VERSION,'files':{str(p.relative_to(REG)):sha(p) for p in REG.rglob('*') if p.is_file()},'measurement_code_modified':False,'hardware_runs':0})
 return check()

def check(dataset=None):
 original.check();seal=read(REG/'seal.json');require(seal['version']==VERSION,'Readiness version differs')
 for n,h in seal['files'].items():require(sha(REG/n)==h,'Readiness payload changed: '+n)
 verify_files(read(REG/'inputs.json'));verify_files(read(REG/'protection.json'))
 for ds in DATASETS:
  p=read(REG/'plans'/f'{ds}.json');base=original.check(ds,'readiness')
  require(p['schedule']==base['schedule'] and p['workload']==base['workload'] and p['models']==base['models'],'Readiness work/order changed')
  require(tuple(p['models'])==DEV and p['energy_in_measured_interval'] is False,'Invalid readiness scope')
  require(p['binding_sha256']==sha(PREP/'bindings'/f'{ds}.json') and p['parent_preparation_seal_sha256']==sha(PREP/'seal.json') and p['base_readiness_plan_sha256']==sha(PREP/'plans'/f'{ds}-readiness.json'),'Readiness parent linkage changed')
 if dataset:
  require(dataset in DATASETS,'Only GPU DEV readiness allowed');return read(REG/'plans'/f'{dataset}.json')
 return {'status':'verified_files_only','runtime_cells':{'g_short':18,'g_long':24},'worker_energy_labels':False,'actual_workloads_launched':0}

def adapted_acquire(plan):
 """Clone original acquire code object, binding only identities/paths/loader."""
 import prospective_v6_local_readiness_v2 as legacy
 from energy_benchmark.benchmark.prospective_v6_campaign import fp32_policy
 from runtime import load_checkpoint
 ds=plan['dataset']
 def base_check(root,dataset):
  require(Path(root).resolve()==ROOT and dataset==ds,'Wrong source target')
  return original.check(dataset,'readiness')
 def bound_read(path):
  require(Path(path)==PREP/'target_bindings'/f'{ds}.json','Unexpected legacy binding path')
  return read(PREP/'bindings'/f'{ds}.json')
 proxy=SimpleNamespace(check=base_check,REGISTRATION=PREP.relative_to(ROOT),fp32_policy=fp32_policy)
 def loader(path,*,device,root):
  require(Path(root).resolve()==ROOT,'Wrong checkpoint root')
  return load_checkpoint(path,device=device,allowed=DEV)
 return bind(legacy.acquire,main=proxy,read=bound_read,load_checkpoint=loader,VERSION=VERSION)

def run(dataset,*,applications_closed=False,launch=None,capture=None,capability=None):
 require(applications_closed is True,'Owner --run --applications-closed required')
 p=check(dataset)
 if capture is None:original.bound(dataset)
 else:original.bound(dataset,capture=capture)
 claimpath=REG/'claims'/f'{dataset}.json';folder=ROOT/p['result_directory']
 require(not claimpath.exists() and not folder.exists(),'Readiness already claimed; no automatic retry or replacement')
 if capability is None:
  from energy_benchmark.benchmark.prospective_v6_campaign import source_capability_check
  capability=lambda plan:source_capability_check(plan,ROOT)
 endpoint=capability(original.check(dataset,'main'))
 endpoint=asdict(endpoint) if hasattr(endpoint,'__dataclass_fields__') else endpoint
 capfile=REG/'capabilities'/f'{dataset}.json'
 save(capfile,{'version':VERSION,'dataset':dataset,'status':'available','source':'nvidia_nvml_total_energy_consumption','outside_workload':True,'binding_sha256':p['binding_sha256'],'raw_endpoint':endpoint,'energy_delta_or_label':None})
 claim={'version':VERSION,'dataset':dataset,'stage':'readiness','applications_closed':True,'claimed_at_utc':datetime.now(UTC).isoformat(),'plan_sha256':sha(REG/'plans'/f'{dataset}.json'),'readiness_seal_sha256':sha(REG/'seal.json'),'binding_sha256':p['binding_sha256'],'source_capability_file':str(capfile.relative_to(ROOT)),'source_capability_sha256':sha(capfile)}
 save(claimpath,claim)
 if launch is None:
  from energy_benchmark.benchmark.observer_pilot import launch_worker
  launch=launch_worker
 dispatch=bind(original.dispatch,VERSION=VERSION,MODULE=MODULE)
 return dispatch(p,folder,sha(claimpath),launch=launch)

def worker(path,*,capture=None,acquisition=None):
 path=Path(path).resolve();j=read(path);p=check(j['dataset']);e=j['entry'];ds=j['dataset'];claimpath=REG/'claims'/f'{ds}.json';claim=read(claimpath)
 require(j['stage']=='readiness' and e in p['schedule'] and path==(ROOT/p['result_directory']/f"attempt_{e['sequence_index']:03d}"/'job.json').resolve(),'Unregistered worker/job/path')
 require(j['claim_sha256']==sha(claimpath) and claim['plan_sha256']==sha(REG/'plans'/f'{ds}.json') and claim['readiness_seal_sha256']==sha(REG/'seal.json') and claim['binding_sha256']==sha(PREP/'bindings'/f'{ds}.json'),'Worker linkage changed')
 require(sha(ROOT/claim['source_capability_file'])==claim['source_capability_sha256'],'Preload capability record changed')
 bound=original.bound(ds) if capture is None else original.bound(ds,capture=capture)
 save(path.parent/'worker-claim.json',{'entry':e,'claim_sha256':sha(claimpath),'readiness_seal_sha256':sha(REG/'seal.json')})
 save(path.parent/'environment.json',{'outside_measured_interval':True,'environment':bound['environment'],'binding_sha256':p['binding_sha256']})
 if acquisition is None:acquisition=adapted_acquire(p)
 return acquisition(p,e,path.parent,ROOT)

def verify_capability(cap,binding,expected_binding_sha):
 require(cap['status']=='available' and cap['source']=='nvidia_nvml_total_energy_consumption' and cap['outside_workload'] is True and cap['energy_delta_or_label'] is None and cap['binding_sha256']==expected_binding_sha,'Wrong source capability scope/linkage')
 e=cap['raw_endpoint'];identity=binding['environment']['gpu_identity']
 require(type(e['energy_mj']) is int and 0<=e['energy_mj']<2**64 and e['read_before_ns']<=e['read_after_ns'] and e['device_uuid']==identity['uuid'] and e['driver_version']==identity['driver'],'Invalid source capability endpoint/identity')

def verify_cell(p,e,outcome,raw):
 from runtime import validate_result
 validate_result(p,e,raw)
 require(outcome['status']=='completed' and outcome['entry']==e,'Incomplete runtime cell')
 require('energy' not in outcome and 'energy' not in raw,'Readiness must not produce short-window energy labels')
 cfg=raw['runtime_metadata']['config']
 require(cfg=={'batch_size':e['batch_size'],'warmup':e['warmup'],'iterations':e['iterations'],'threads':4,'device':'cuda','environment_label':VERSION+'-'+p['dataset']},'Runtime diagnostic configuration changed')
 require(raw['dataset']['manifest_sha256']==sha(ROOT/p['runtime']['manifest']),'Runtime manifest differs')
 for key in ['peak_tensor_allocated_bytes','peak_allocator_reserved_bytes']:
  v=outcome['memory_after'][key];require(type(v) is int and v>0,'Missing/invalid readiness peak')
 require(outcome['memory_after']['peak_allocator_reserved_bytes']>=outcome['memory_after']['peak_tensor_allocated_bytes'],'Invalid allocator peaks')

def audit(dataset):
 p=check(dataset);folder=ROOT/p['result_directory'];s=read(folder/'summary.json');claimpath=REG/'claims'/f'{dataset}.json';claim=read(claimpath);binding=read(PREP/'bindings'/f'{dataset}.json')
 require(s['version']==VERSION and s['dataset']==dataset and s['stage']=='readiness' and s['status']=='completed','Readiness incomplete/failed')
 require(s['completed_count']==len(p['schedule'])==len(s['attempts']) and s['failed_count']==s['not_attempted_count']==0,'Complete runtime grid required')
 require(s['claim_sha256']==sha(claimpath) and claim['plan_sha256']==sha(REG/'plans'/f'{dataset}.json') and claim['readiness_seal_sha256']==sha(REG/'seal.json') and claim['binding_sha256']==p['binding_sha256'],'Readiness claim linkage differs')
 capfile=ROOT/claim['source_capability_file'];require(sha(capfile)==claim['source_capability_sha256'],'Source capability evidence changed');verify_capability(read(capfile),binding,p['binding_sha256'])
 cells=[];ids=set()
 for stored,e in zip(s['attempts'],p['schedule'],strict=True):
  directory=folder/f"attempt_{e['sequence_index']:03d}";outcome=read(directory/'outcome.json')
  require(stored['status']=='completed' and all(stored[k]==v for k,v in e.items()) and stored['outcome']==outcome,'Recorded runtime order/outcome differs')
  require(read(directory/'job.json')=={'dataset':dataset,'stage':'readiness','entry':e,'claim_sha256':sha(claimpath)},'Runtime job differs')
  require(read(directory/'worker-claim.json')=={'entry':e,'claim_sha256':sha(claimpath),'readiness_seal_sha256':sha(REG/'seal.json')},'Runtime worker claim differs')
  require(read(directory/'environment.json')=={'outside_measured_interval':True,'environment':binding['environment'],'binding_sha256':p['binding_sha256']},'Runtime environment differs')
  verify_files(outcome['raw_files'],ROOT);jp=(ROOT/outcome['inference_json']).resolve()
  require(jp.parent==directory and str(jp.relative_to(ROOT)) in outcome['raw_files'],'Inference not retained in registered worker')
  raw=read(jp);verify_cell(p,e,outcome,raw)
  require(raw['run_id'] not in ids and datetime.fromisoformat(raw['started_at_utc'])>=datetime.fromisoformat(claim['claimed_at_utc']),'Duplicate/preclaim inference');ids.add(raw['run_id'])
  cells.append({'model':e['model'],'batch_size':e['batch_size'],'checkpoint_sha256':e['checkpoint_sha256'],'status':'completed','inference_json':outcome['inference_json'],'memory_after':outcome['memory_after']})
 hashes={str(f.relative_to(ROOT)):sha(f) for f in folder.rglob('*') if f.is_file()}
 for file in [*REG.rglob('*.json'),*HERE.glob('*.py'),*HERE.glob('*.md')]:
  if file.is_file():hashes[str(file.relative_to(ROOT))]=sha(file)
 value={'version':original.VERSION,'dataset':dataset,'stage':'readiness','status':'accepted','preparation_seal_sha256':sha(PREP/'seal.json'),'binding_sha256':p['binding_sha256'],'raw_hashes':hashes,'conditions':cells,'review_flags':[],'bridge_comparisons':[],'physical_validation':False,'readiness_version':VERSION,'readiness_scope':'Runtime/memory compatibility only, no short-window energy requirement or label','source_capability_verified_outside_workload':True,'readiness_registration_seal_sha256':sha(REG/'seal.json'),'failed_g_short_v1_preserved':True,'G_bridge_and_main_energy_validation_still_mandatory':True}
 target=PREP/'receipts'/f'{dataset}-readiness.json'
 require(not target.exists(),'Never replace a prior receipt')
 save(target,value);original.receipt('readiness',dataset)
 return {'status':'accepted_runtime_readiness_only','dataset':dataset,'conditions':len(cells),'worker_energy_labels':False,'bridge_not_started':True,'receipt':str(target)}

def cli(argv=None):
 parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);mode=parser.add_mutually_exclusive_group()
 mode.add_argument('--register',action='store_true');mode.add_argument('--run',action='store_true');mode.add_argument('--audit',action='store_true');mode.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
 parser.add_argument('--dataset',choices=DATASETS);parser.add_argument('--applications-closed',action='store_true');a=parser.parse_args(argv)
 if (a.run or a.audit) and not a.dataset:parser.error('Select --dataset')
 if a.run and not a.applications_closed:parser.error('Owner --run requires --applications-closed')
 if a.applications_closed and not a.run:parser.error('Acknowledgement applies only to --run')
 if a.worker and (a.dataset or a.applications_closed):parser.error('Worker identity is in its claimed job')
 if a.register:r=prepare()
 elif a.run:r=run(a.dataset,applications_closed=True)
 elif a.audit:r=audit(a.dataset)
 elif a.worker:r=worker(a.worker)
 else:r=check(a.dataset)
 print(json.dumps(r,indent=2));return 0
if __name__=='__main__':raise SystemExit(cli())
