"""New strict loader and G adapter; retain historical inference and CPU/Pi code."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import importlib.util,math,signal,sys
from common import *
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from prospective_v6_input_adapter_v2 import bind,real_data_adapter

def load_checkpoint(path,*,device='cpu',allowed=DEV):
 """Execution allowlist deliberately excludes every independent holdout."""
 path=Path(path).resolve();require(device in ('meta','cpu','cuda'),'Invalid device')
 records=read(DATA/'model-identities.json')['models'];matches=[r for r in records if (ROOT/r['checkpoint_path']).resolve()==path]
 if not matches:
  old=read(PREP/'plans/pi-bridge.json')['checkpoints'];names=[n for n,r in old.items() if (ROOT/r['path']).resolve()==path]
  require(len(names)==1 and names[0] in allowed and names[0] in BRIDGE,'Checkpoint outside the active execution grid')
  from energy_benchmark.models.checkpoint import load_checkpoint as old_loader
  return old_loader(path,device=device)
 require(len(matches)==1 and matches[0]['model'] in allowed and matches[0]['model'] in DEV,'Holdout execution is forbidden in this preparation')
 r=matches[0];require(sha(path)==r['checkpoint_sha256'],'Checkpoint bytes changed')
 import torch
 from energy_benchmark.models.prospective_v6 import timm_library,topology
 from energy_benchmark.models.checkpoint import LoadedCheckpoint
 library=timm_library(ROOT)
 with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):cp=torch.load(path,weights_only=True,mmap=True,map_location='meta' if device=='meta' else 'cpu')
 require(cp['model_name']==r['model'] and cp['timm_model_id']==r['timm_id'] and cp['training_contract_sha256']==r['training_contract_sha256'],'Checkpoint identity differs')
 require(cp['model_builder_kwargs']=={'pretrained':False,'num_classes':10,'in_chans':3},'Builder changed')
 with torch.device('meta'):model=library.create_model(r['timm_id'],**cp['model_builder_kwargs'])
 require(topology(model)==r['topology'],'Registered topology differs; no fusion/reparameterization')
 state=model.state_dict();require(set(state)==set(cp['state_dict']),'State keys differ')
 require(all(state[k].shape==v.shape and state[k].dtype==v.dtype for k,v in cp['state_dict'].items()),'State shape/dtype differs')
 model.load_state_dict(cp['state_dict'],strict=True,assign=True)
 require(sum(p.numel() for p in model.parameters())==r['parameter_count'],'Parameter count changed')
 if device!='meta':
  require(all(t.device.type!='meta' for t in list(model.parameters())+list(model.buffers())),'Unrestored meta state')
  model.to(device)
 metadata={k:v for k,v in cp.items() if k!='state_dict'};metadata['parameter_count']=r['parameter_count']
 for k in ['torch_version','torchvision_version']:metadata[k]=str(metadata[k])
 return LoadedCheckpoint(model.eval(),metadata,r['checkpoint_sha256'],device)

def validate_result(plan,entry,result):
 w=plan['workload'];b=entry['batch_size'];m=result['runtime_metadata'];s=result['statistics'];d=result['dataset']
 require(result.get('status')=='completed','Inference incomplete')
 require(m['checkpoint_sha256']==entry['checkpoint_sha256'] and m['model_name']==entry['model'],'Result identity differs')
 require(m['dtype']=='float32' and m['device']==('cuda' if plan['dataset'].startswith('g_') else 'cpu') and m['torch_num_threads']==4,'FP32/thread/backend differs')
 require(all(m[k] is False for k in ['autocast','cuda_matmul_allow_tf32','cudnn_allow_tf32','cudnn_benchmark','cudnn_deterministic']),'Backend policy differs')
 if plan['dataset'].startswith('g_'):
  require(all(m[k]==v for k,v in plan['gpu_backend_reference'].items()),'CUDA/cuDNN/matmul backend differs')
 require(s['measured_images']==w['measured_images'] and s['measured_batches']==entry['iterations'],'Measured denominator differs')
 require(len(result['batches'])==entry['iterations'],'Batch count differs')
 for key in ('wall_clock_measured_duration_s','summed_inference_duration_s'):
  v=s[key];require(type(v) in (int,float) and math.isfinite(v) and v>0,'Invalid measured duration')
 require(m['config']['warmup']==entry['warmup'] and m['config']['batch_size']==b,'Warmup/batch changed')
 require(d['panel_images']==w['panel_images'] and all(r['batch_size_actual']==b for r in result['batches']),'Panel or partial batch differs')
 actual=[i for row in result['batches'] for i in row['sample_ids']];panel=d['panel_sample_ids']
 require(panel==plan['panel_sample_ids'],'Registered panel IDs/order differ')
 expected=(panel*((w['measured_images']+len(panel)-1)//len(panel)))[:w['measured_images']]
 require(actual==expected and len(set(actual))==min(w['measured_images'],w['panel_images']),'Image order/coverage differs')
 require(d['unique_measured_images']==len(set(actual)),'Unique image count differs')
 require(d['completed_panel_cycles']==w['measured_images']//w['panel_images'],'Panel cycles differ')

def acquire(plan,entry,directory,root=ROOT):
 from energy_benchmark.benchmark import prospective_v6_campaign as original
 allowed=BRIDGE if plan['stage']=='bridge' else DEV;validate_roles(plan['models'],plan['stage'])
 adapter=real_data_adapter(lambda path,*,device:load_checkpoint(path,device=device,allowed=allowed))
 if not plan['dataset'].startswith('g_'):
  # Original CPU/package and Pi/PowerJoular acquisition code objects unchanged.
  cpu=bind(original.acquire,real_data_adapter=lambda loader:adapter,VERSION=VERSION,validate_result=validate_result)
  return cpu(plan,entry,directory,root)
 return acquire_g(plan,entry,Path(directory),adapter)

def audited_counter_class(base):
 """Reuse the exact call logger used by accepted G campaigns; no new query."""
 spec=importlib.util.spec_from_file_location('expansion_frozen_query_logger',ROOT/'research/gpu-query-isolation-v1-20261105/isolation.py')
 legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
 from energy_benchmark.measurement.nvidia_interval import Utilization
 return bind(legacy.audited_counter_class,Utilization=Utilization)(base)

def acquire_g(plan,entry,directory,adapter):
 """Versioned adapter around the unchanged loop and production G collector."""
 import torch
 from energy_benchmark.benchmark.real_data import RealDataConfig
 from energy_benchmark.benchmark.prospective_v6_campaign import fp32_policy
 from energy_benchmark.benchmark.nvidia_collector import CollectorTelemetry
 from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter,account_gpu_energy
 from energy_benchmark.benchmark.nvidia_counter_diagnostic import boundary_state
 from energy_benchmark.results.real_data import write_real_result
 from energy_benchmark.telemetry.system_info import SystemInfoCollector
 require(str(torch.__version__)=='2.14.0+cu126' and torch.version.cuda=='12.6' and torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==plan['workload']['expected_gpu_name'],'Pinned CUDA target unavailable; no fallback')
 backend={'cudnn_version':torch.backends.cudnn.version(),'float32_matmul_precision':torch.get_float32_matmul_precision(),'cuda_version':torch.version.cuda}
 require(backend==plan['gpu_backend_reference'],'Historical CUDA/cuDNN/matmul policy differs')
 w=plan['workload'];cp=plan['checkpoints'][entry['model']];r=plan['runtime'];counter=telemetry=None;anchors=[];stopped=False
 def interrupt(signum,frame):raise InterruptedError('Worker terminated; retain partial observer and raw files')
 old_handler=signal.signal(signal.SIGTERM,interrupt)
 try:
  counter=audited_counter_class(NvidiaCounter)(w['expected_gpu_name'])
  require({'name':counter.name,'uuid':counter.uuid,'driver':counter.driver}==read(PREP/'bindings'/f"{plan['dataset']}.json")['environment']['gpu_identity'],'GPU identity changed')
  save(directory/'boundary-before.json',boundary_state(True,{'uuid':counter.uuid}))
  telemetry=CollectorTelemetry(counter)
  config=RealDataConfig(entry['batch_size'],entry['warmup'],entry['iterations'],4,'cuda',VERSION+'-'+plan['dataset'])
  if plan['stage']=='readiness':torch.cuda.reset_peak_memory_stats()
  with fp32_policy('cuda'):
   result=adapter(config,ROOT/cp['path'],ROOT/r['checkpoint_audit'],ROOT/r['manifest'],ROOT/r['binding'],ROOT/r['dataset_root'],telemetry,SystemInfoCollector().collect(),panel_images=w['panel_images'],before_measured=telemetry.start_energy,after_measured=lambda a,b:anchors.extend([a,b]))
  jp,csvp=write_real_result(result,directory)
  save(directory/'boundary-after.json',boundary_state(True,{'uuid':counter.uuid}))
  counter.phase='post_pipeline_tail';telemetry.finish();stopped=True;trace=telemetry.record()
  require(trace['arm']=='G' and trace['interval_energy_queries'] is False and trace['period_requested_s']==.1 and trace['post_pipeline_tail_s']==1.2 and len(trace['query_order'])==8,'G query contract differs')
  validate_result(plan,entry,result)
  require(len(telemetry.endpoint_calls)==2 and len(anchors)==2,'Exactly two energy endpoints required')
  energy=account_gpu_energy(telemetry.start,telemetry.end,*anchors,w['measured_images']) if telemetry.start and telemetry.end else {'status':'unavailable','energy_j':None,'reason':telemetry.energy_error}
  ok=isinstance(energy.get('energy_j'),(int,float)) and energy['energy_j']>0
  return {'status':'completed' if ok else 'energy_unavailable','entry':entry,'inference_json':str(jp),'inference_csv':str(csvp),'statistics':result['statistics'],'energy':energy,'pipeline_anchors_ns':anchors,'gpu_identity':{'name':counter.name,'uuid':counter.uuid,'driver':counter.driver},'local_physical_validation':False,'collector_protocol':trace['protocol'],
   'peak_allocated_bytes':torch.cuda.max_memory_allocated() if plan['stage']=='readiness' else None,'peak_reserved_bytes':torch.cuda.max_memory_reserved() if plan['stage']=='readiness' else None,'memory_probe_scope':'readiness only, outside measured loop' if plan['stage']=='readiness' else None}
 finally:
  try:
   if telemetry:
    if not stopped:telemetry.close()
    save(directory/'observer.json',telemetry.record())
    save(directory/'instrument-boundaries.json',{'pipeline_anchors_ns':anchors,'start':asdict(telemetry.start) if telemetry.start else None,'end':asdict(telemetry.end) if telemetry.end else None,'energy_error':telemetry.energy_error,'endpoint_call_envelopes_ns':telemetry.endpoint_calls,'temperature_boundaries':telemetry.boundaries})
  finally:
   # close() above must succeed before shutting down the shared NVML handle.
   try:
    if counter and (telemetry is None or telemetry.collector.thread is None or not telemetry.collector.thread.is_alive()):
     counter.phase='shutdown';counter.close()
     save(directory/'api-calls.json',{'calls':sorted(counter.api_calls,key=lambda row:row['call_id']),'same_NVML_session_and_device_handle':True,'serialization_lock':False,'new_NVML_queries':False})
   finally:signal.signal(signal.SIGTERM,old_handler)
