"""Fake-only coverage for runtime readiness repair and legacy acquisition reuse."""
import io,json,sys,tempfile,unittest
from contextlib import ExitStack,redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import readiness as local

class Guards(unittest.TestCase):
 def test_cli_requires_explicit_owner_launch_and_excludes_pi(self):
  for args in [['--run'],['--run','--dataset','g_short'],['--run','--dataset','pi','--applications-closed']]:
   with patch('sys.stderr',new=io.StringIO()),self.assertRaises(SystemExit):local.cli(args)
 def test_default_only_checks_files(self):
  with patch.object(local,'check',return_value={}) as check,patch.object(local,'run',side_effect=AssertionError('No workload')),patch('builtins.print'):local.cli([])
  check.assert_called_once_with(None)
 def test_source_capability_does_not_need_a_delta(self):
  binding={'environment':{'gpu_identity':{'uuid':'GPU-fixture','driver':'driver'}}}
  cap={'status':'available','source':'nvidia_nvml_total_energy_consumption','outside_workload':True,'energy_delta_or_label':None,'binding_sha256':'binding','raw_endpoint':{'energy_mj':0,'read_before_ns':1,'read_after_ns':2,'device_uuid':'GPU-fixture','driver_version':'driver'}}
  local.verify_capability(cap,binding,'binding')
  cap['raw_endpoint']['device_uuid']='wrong'
  with self.assertRaises(ValueError):local.verify_capability(cap,binding,'binding')
 def test_nonpositive_memory_peak_fails(self):
  p={'dataset':'g_short','runtime':{'manifest':'fixture'}};e={};raw={'runtime_metadata':{'config':{}},'dataset':{}}
  out={'status':'completed','entry':e,'memory_after':{'peak_tensor_allocated_bytes':0,'peak_allocator_reserved_bytes':0}}
  # Exercise the actual peak gate with the preceding runtime metadata fixed.
  e.update(batch_size=1,warmup=40,iterations=8)
  raw['runtime_metadata']['config']={'batch_size':1,'warmup':40,'iterations':8,'threads':4,'device':'cuda','environment_label':local.VERSION+'-g_short'}
  raw['dataset']['manifest_sha256']='manifest'
  with patch('runtime.validate_result'),patch.object(local,'sha',return_value='manifest'),self.assertRaisesRegex(ValueError,'readiness peak'):local.verify_cell(p,e,out,raw)
 def test_readiness_rejects_energy_label(self):
  with patch('runtime.validate_result'),self.assertRaisesRegex(ValueError,'must not produce'):
   local.verify_cell({}, {}, {'status':'completed','entry':{},'energy':{}}, {})
 def test_dispatch_is_same_code_and_stops_after_oom(self):
  with tempfile.TemporaryDirectory() as tmp:
   plan={'dataset':'g_short','stage':'readiness','schedule':[{'sequence_index':i,'model':'fixture','batch_size':1,'repeat_index':1} for i in [1,2,3]],'workload':{'worker_timeout_seconds':1}}
   seen=[]
   def launch(path,timeout,*,module):
    e=local.read(path)['entry'];seen.append(e['sequence_index'])
    local.save(path.parent/'outcome.json',{'entry':e,'status':'completed' if e['sequence_index']==1 else 'out_of_memory'})
   dispatch=local.bind(local.original.dispatch,VERSION=local.VERSION,MODULE=local.MODULE)
   self.assertIs(dispatch.__code__,local.original.dispatch.__code__)
   with redirect_stdout(io.StringIO()):r=dispatch(plan,Path(tmp)/'raw','claim',launch=launch)
   self.assertEqual(seen,[1,2]);self.assertEqual(r['not_attempted_count'],1);self.assertEqual(r['failed_count'],1)

class Acquisition(unittest.TestCase):
 def test_original_acquire_code_and_global_bindings_stay_unchanged(self):
  import prospective_v6_local_readiness_v2 as legacy
  old=legacy.acquire.__globals__['main'];adapted=local.adapted_acquire({'dataset':'g_short'})
  self.assertIs(adapted.__code__,legacy.acquire.__code__);self.assertIs(legacy.acquire.__globals__['main'],old)
 def test_actual_legacy_gpu_acquire_never_reads_worker_energy(self):
  import torch
  from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter
  calls=[]
  class Counter:
   name='fixture-gpu';uuid='GPU-fixture';driver='driver'
   def __init__(self,*a):pass
   def read(self):raise AssertionError('Worker energy read is forbidden')
   def temperature(self):calls.append('temperature');return 45
   def close(self):calls.append('closed')
  with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
   root=Path(tmp);directory=root/'raw';directory.mkdir();e={'model':'fixture','batch_size':2,'warmup':20,'iterations':4}
   p={'dataset':'g_short','group':'g_short','base_dataset':'g_short','panel_images':100,'measured_images':8}
   binding=root/'binding.json';local.save(binding,{'environment':{'gpu_identity':{'name':'fixture-gpu','uuid':'GPU-fixture','driver':'driver'}}})
   base={'workload':{'expected_gpu_name':'fixture-gpu'},'runtime':{k:'fixture' for k in ['checkpoint_audit','manifest','binding','dataset_root']},'checkpoints':{'fixture':{'path':'fixture'}}}
   panel=[f'id-{i}' for i in range(100)]
   raw={'statistics':{'measured_images':8,'measured_batches':4},'dataset':{'panel_sample_ids':panel},'batches':[{'sample_ids':panel[i:i+2],'batch_size_actual':2} for i in range(0,8,2)]}
   def run(*args,**kwargs):
    telemetry=args[6]
    self.assertFalse(telemetry.enabled)
    for _ in range(3):telemetry.sample()
    self.assertIsNone(kwargs.get('before_measured'))
    return raw
   def writer(document,folder):
    jp=folder/'inference.json';cp=folder/'inference.csv';local.save(jp,document);cp.write_text('fixture\n');return jp,cp
   import prospective_v6_local_readiness_v2 as legacy
   proxy=SimpleNamespace(check=lambda *a:base,REGISTRATION=Path('registration'),fp32_policy=legacy.main.fp32_policy)
   adapted=local.bind(legacy.acquire,main=proxy,read=lambda path:local.read(binding),real_data_adapter=lambda loader:run,VERSION=local.VERSION)
   stack.enter_context(patch('energy_benchmark.measurement.nvidia_nvml.NvidiaCounter',Counter))
   stack.enter_context(patch('torch.cuda.is_available',return_value=True));stack.enter_context(patch('torch.cuda.device_count',return_value=1));stack.enter_context(patch('torch.cuda.get_device_name',return_value='fixture-gpu'))
   stack.enter_context(patch('torch.cuda.reset_peak_memory_stats'))
   stack.enter_context(patch('energy_benchmark.benchmark.nvidia_gpu_feasibility.memory_snapshot',return_value={'peak_tensor_allocated_bytes':100,'peak_allocator_reserved_bytes':200,'global_free_total_bytes':[300,400]}))
   stack.enter_context(patch('energy_benchmark.results.real_data.write_real_result',side_effect=writer))
   stack.enter_context(patch('energy_benchmark.telemetry.system_info.SystemInfoCollector.collect',return_value=None))
   out=adapted(p,e,directory,root)
   self.assertEqual(out['status'],'completed');self.assertNotIn('energy',out);self.assertEqual(calls,['temperature']*3+['closed']);self.assertTrue((directory/'outcome.json').exists())
 def test_actual_loader_wrapper_rejects_holdout(self):
  adapted=local.adapted_acquire({'dataset':'g_short'});loader=adapted.__globals__['load_checkpoint']
  rows=local.read(local.original.DATA/'model-identities.json')['models'];r=next(r for r in rows if r['model'] in local.HOLD)
  with self.assertRaisesRegex(ValueError,'Holdout execution is forbidden'):loader(local.ROOT/r['checkpoint_path'],device='meta',root=local.ROOT)

class ReceiptTests(unittest.TestCase):
 def fixture(self,root):
  from test_expansion import InferenceValidationTests
  p,e,raw=InferenceValidationTests().fixture();e['repeat_index']=1
  reg=root/'registration';prep=root/'parent';folder=root/'results';directory=folder/'attempt_001';directory.mkdir(parents=True)
  manifest=root/'manifest.json';local.save(manifest,{})
  p.update(dataset='g_short',stage='readiness',schedule=[e],models=list(local.DEV),result_directory='results',runtime={'manifest':'manifest.json'})
  raw['runtime_metadata']['config']={'batch_size':4,'warmup':10,'iterations':2,'threads':4,'device':'cuda','environment_label':local.VERSION+'-g_short'}
  raw.update(run_id='unique',started_at_utc='2026-11-06T10:01:00+00:00');raw['dataset']['manifest_sha256']=local.sha(manifest)
  binding={'environment':{'gpu_identity':{'name':'fixture','uuid':'GPU-fixture','driver':'driver'}}}
  local.save(prep/'bindings/g_short.json',binding);local.save(prep/'seal.json',{});p['binding_sha256']=local.sha(prep/'bindings/g_short.json')
  local.save(reg/'plans/g_short.json',p);local.save(reg/'seal.json',{})
  cap={'status':'available','source':'nvidia_nvml_total_energy_consumption','outside_workload':True,'energy_delta_or_label':None,'binding_sha256':p['binding_sha256'],'raw_endpoint':{'energy_mj':0,'read_before_ns':1,'read_after_ns':2,'device_uuid':'GPU-fixture','driver_version':'driver'}}
  capfile=reg/'capabilities/g_short.json';local.save(capfile,cap)
  claim={'plan_sha256':local.sha(reg/'plans/g_short.json'),'readiness_seal_sha256':local.sha(reg/'seal.json'),'binding_sha256':p['binding_sha256'],'source_capability_file':str(capfile.relative_to(root)),'source_capability_sha256':local.sha(capfile),'claimed_at_utc':'2026-11-06T10:00:00+00:00'}
  cp=reg/'claims/g_short.json';local.save(cp,claim)
  local.save(directory/'job.json',{'dataset':'g_short','stage':'readiness','entry':e,'claim_sha256':local.sha(cp)})
  local.save(directory/'worker-claim.json',{'entry':e,'claim_sha256':local.sha(cp),'readiness_seal_sha256':local.sha(reg/'seal.json')})
  local.save(directory/'environment.json',{'outside_measured_interval':True,'environment':binding['environment'],'binding_sha256':p['binding_sha256']})
  jp=directory/'raw.json';local.save(jp,raw)
  outcome={'status':'completed','entry':e,'inference_json':str(jp.relative_to(root)),'raw_files':{str(jp.relative_to(root)):local.sha(jp)},'memory_after':{'peak_tensor_allocated_bytes':100,'peak_allocator_reserved_bytes':200}}
  local.save(directory/'outcome.json',outcome)
  summary={'version':local.VERSION,'dataset':'g_short','stage':'readiness','status':'completed','completed_count':1,'failed_count':0,'not_attempted_count':0,'claim_sha256':local.sha(cp),'attempts':[{**e,'status':'completed','outcome':outcome}]}
  local.save(folder/'summary.json',summary)
  return p,reg,prep,folder
 def test_full_raw_audit_exports_receipt_checked_by_unchanged_main_gate(self):
  with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
   root=Path(tmp);p,reg,prep,folder=self.fixture(root)
   verify=lambda files:local.verify_files(files,root)
   for obj,key,value in [(local,'ROOT',root),(local,'REG',reg),(local,'PREP',prep),(local,'HERE',root/'source'),(local.original,'PREP',prep)]:stack.enter_context(patch.object(obj,key,value))
   stack.enter_context(patch.object(local,'check',return_value=p));stack.enter_context(patch.object(local.original,'verify_files',side_effect=verify))
   r=local.audit('g_short');self.assertEqual(r['status'],'accepted_runtime_readiness_only')
   receipt=local.original.receipt('readiness','g_short');self.assertEqual(receipt['readiness_version'],local.VERSION)
   raw=folder/'attempt_001/raw.json';raw.write_text('{}')
   with self.assertRaisesRegex(ValueError,'Pinned file changed'):local.original.receipt('readiness','g_short')
 def test_incomplete_grid_cannot_export_a_receipt(self):
  with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
   root=Path(tmp);p,reg,prep,folder=self.fixture(root);path=folder/'summary.json';s=local.read(path);s['completed_count']=0;path.write_text(json.dumps(s))
   for key,value in [('ROOT',root),('REG',reg),('PREP',prep)]:stack.enter_context(patch.object(local,key,value))
   stack.enter_context(patch.object(local,'check',return_value=p))
   with self.assertRaisesRegex(ValueError,'Complete runtime grid'):local.audit('g_short')
   self.assertFalse((prep/'receipts/g_short-readiness.json').exists())

if __name__=='__main__':unittest.main()
