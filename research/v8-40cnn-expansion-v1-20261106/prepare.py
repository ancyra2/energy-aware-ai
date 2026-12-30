"""Prepare sealed development/readiness/bridge plans using saved records only."""
from pathlib import Path
from types import SimpleNamespace
from statistics import mean,stdev
import json,sys
from common import *
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
def schedule(models,batches,w,repeats):
 """Unchanged short scheduler; the same four-wave formula for G long."""
 if list(batches)==[1,2,4]:
  from energy_benchmark.benchmark.batch_pilot import MultiModelBatchScenario
  rows=MultiModelBatchScenario((1,2,4),w['warmup_images']).plan(SimpleNamespace(models=tuple(models),repeats=3,panel_images=100,panel_cycles=3,order_strategy='rotate'))
  rows=[r for r in rows if r['repeat_index']<=repeats]
 else:
  rows=[]
  for r in range(repeats):
   for wave in range(len(batches)):
    for pos in range(len(models)):
     i=(pos+len(batches)*r+wave)%len(models);b=batches[(i+r+wave)%len(batches)]
     rows.append(dict(sequence_index=len(rows)+1,round=r+1,wave=wave+1,position_in_wave=pos+1,model=models[i],batch_size=b,repeat_index=r+1,warmup=w['warmup_images']//b,iterations=w['measured_images']//b))
 for i,row in enumerate(rows):
  row.update(sequence_index=i+1,warmup=w['warmup_images']//row['batch_size'],iterations=w['measured_images']//row['batch_size'],processed_images=w['measured_images'])
 return rows
def bridge_schedule(models,batches,w):
 rows=[]
 for r in range(3):
  for wave in range(len(batches)):
   for pos in range(len(models)):
    i=(pos+len(batches)*r+wave)%len(models);b=batches[(i+r+wave)%len(batches)]
    rows.append(dict(sequence_index=len(rows)+1,round=r+1,wave=wave+1,position_in_wave=pos+1,model=models[i],batch_size=b,repeat_index=r+1,warmup=w['warmup_images']//b,iterations=w['measured_images']//b,processed_images=w['measured_images']))
 return rows
def bridge_references(ds):
 if ds in ('pi','intel'):
  source=ROOT/'artifacts/analysis/v7-energy-v1-20261104/conditions.json';rows=[r for r in read(source) if r['dataset_id']==ds];ek,tk='energy_j_per_image','pipeline_s_per_image';factor=1000
 else:
  source=DATA.parent/('v8-g-long-energy-v1-20261106/historical-rows.json' if ds=='g_long' else 'v8-g-short-energy-v1-20261106/recovery-v2/historical-rows.json');rows=read(source);ek,tk='gpu_device_counter_j_per_image','pipeline_ms_per_image';factor=1
 batches=[8,64] if ds=='g_long' else [1,4];out=[]
 for name in BRIDGE:
  for b in batches:
   row=next(r for r in rows if r['model']==name and r['batch_size']==b)
   e=row['targets'][ek]['values'];t=[v*factor for v in row['targets'][tk]['values']]
   out.append({'model':name,'batch_size':b,'checkpoint_sha256':row['checkpoint_sha256'],'energy_values_j_per_image':e,'pipeline_values_ms_per_image':t,'energy_mean':mean(e),'energy_sd':stdev(e),'pipeline_mean':mean(t),'pipeline_sd':stdev(t),'source_path':str(source.relative_to(ROOT)),'source_sha256':sha(source),'source_condition':row['condition_id']})
 return out
def main():
 require(not PREP.exists(),'Preserve existing preparation; use another version');PREP.mkdir()
 reg=read(DATA/'registration.json');verify_files(reg['source_hashes']);verify_files(reg['timm_source_hashes'])
 audit=read(DATA/'checkpoint-audit.json');require(len(audit)==14 and all(not r['errors'] for r in audit),'Checkpoint audit incomplete')
 ids={r['model']:r for r in read(DATA/'model-identities.json')['models']}
 old=read(ROOT/'artifacts/registrations/nvidia-large-batch-device-campaign-v1/plan.json')['checkpoints']
 checkpoint_reference={'schema_version':'1.0','split':{'sha256':read(DATA/'training-provenance.json')['split_sha256']},'checkpoints':[]}
 for name in DEV+BRIDGE:
  cp=ids[name] if name in ids else {'checkpoint_path':old[name]['path'],'checkpoint_sha256':old[name]['sha256']}
  checkpoint_reference['checkpoints'].append({'sha256':cp['checkpoint_sha256'],'training_metadata':{'model_name':name}})
 save(PREP/'checkpoint-reference.json',checkpoint_reference)
 plans={};pinned=dict(reg['source_hashes']);pinned.update(reg['timm_source_hashes'])
 for p in (DATA/'model-identities.json',DATA/'checkpoint-audit.json',DATA/'completion.json',DATA/'registration.json',DATA/'historical-training-comparison.json',PREP/'checkpoint-reference.json'):pinned[str(p.relative_to(ROOT))]=sha(p)
 for ds in DATASETS:
  source=ROOT/f'artifacts/registrations/v6-prospective-hardware-v1-20261104/plans/{LEGACY[ds]}.json';base=read(source);pinned[str(source.relative_to(ROOT))]=sha(source)
  runtime={**base['runtime'],'checkpoint_audit':str((PREP/'checkpoint-reference.json').relative_to(ROOT))}
  w={**base['workload'],'models':list(DEV)}
  manifest=read(ROOT/runtime['manifest']);samples=sorted((s for s in manifest['samples'] if s['split']=='test'),key=lambda s:s['split_position'])
  require(len(samples)==4050,'Saved test manifest differs')
  panel_ids=[s['sample_id'] for s in samples[:w['panel_images']]]
  if ds.startswith('g_'):w.update(collector='nvml-g-collector-v1',period_s=.1,post_pipeline_tail_s=1.2,interval_energy_calls=0,measured_energy_endpoints=2)
  backend=None
  if ds.startswith('g_'):
   g_source=ROOT/('research/gpu-g-large-batch-v1-20261105/plan.json' if ds=='g_long' else 'research/gpu-g-short-twenty-v1-20261106/plan.json')
   pinned[str(g_source.relative_to(ROOT))]=sha(g_source)
   historical_inference=Path(next(iter(read(g_source)['references'].values()))['reference_inference'])
   pinned[str(historical_inference.relative_to(ROOT))]=sha(historical_inference)
   meta=read(historical_inference)['runtime_metadata']
   backend={k:meta[k] for k in ['cudnn_version','float32_matmul_precision','cuda_version']}
  cps={n:{'path':ids[n]['checkpoint_path'],'sha256':ids[n]['checkpoint_sha256']} for n in DEV}
  for name in BRIDGE:cps[name]={'path':old[name]['path'],'sha256':old[name]['sha256']}
  for cp in cps.values():pinned[cp['path']]=cp['sha256']
  refs=bridge_references(ds)
  for r in refs:pinned[r['source_path']]=r['source_sha256']
  for stage in ['readiness','bridge','main']:
   sw=dict(w);models=BRIDGE if stage=='bridge' else DEV
   if stage=='readiness':
    sw['repeats']=1
    if ds.startswith('g_'):sw['measured_images']=128 if ds=='g_long' else 8
   if stage=='bridge':sw['models']=list(BRIDGE);sw['batch_sizes']=[8,64] if ds=='g_long' else [1,4]
   jobs=bridge_schedule(models,sw['batch_sizes'],sw) if stage=='bridge' else schedule(models,sw['batch_sizes'],sw,sw['repeats'])
   for j in jobs:j['checkpoint_sha256']=cps[j['model']]['sha256']
   key=f'{ds}-{stage}'
   plan={'version':VERSION,'dataset':ds,'stage':stage,'models':list(models),'workload':sw,'schedule':jobs,'runtime':runtime,'panel_sample_ids':panel_ids,'checkpoints':{n:cps[n] for n in models},'historical_environment_reference':base['historical_environment_reference'],'legacy_plan':str(source.relative_to(ROOT)),'result_directory':str(RESULTS/ds/stage),'holdout_execution_allowed':False,'energy_physical_validation':False,'bridge_references':refs if stage=='bridge' else [],'source_qualification':'Pi conditional software estimate; Intel package; G NVML source labels; no common physical target'}
   plan['gpu_backend_reference']=backend
   plans[key]=plan;save(PREP/'plans'/f'{key}.json',plan)
  for k in ['manifest','binding']:
   path=ROOT/runtime[k];pinned[str(path.relative_to(ROOT))]=sha(path)
  for s in samples[:w['panel_images']]:
   path=ROOT/runtime['dataset_root']/s['relative_path'];require(sha(path)==s['file_sha256'],'Panel image changed');pinned[str(path.relative_to(ROOT))]=s['file_sha256']
 lock_path=ROOT/'configs/powerjoular.lock.json';lock=read(lock_path);binary=(lock_path.parent/lock['binary_path']).resolve()
 require(sha(binary)==lock['binary_sha256'],'PowerJoular binary changed')
 for path in list((ROOT/'src').rglob('*.py'))+[ROOT/'scripts/prospective_v6_input_adapter_v2.py',ROOT/'scripts/pi_v6_prospective.py',ROOT/'research/gpu-query-isolation-v1-20261105/isolation.py',lock_path,binary]+list(HERE.glob('*.py')):
  pinned[str(path.relative_to(ROOT))]=sha(path)
 save(PREP/'inputs.json',pinned)
 save(PREP/'bridge-policy.json',{'models':BRIDGE,'batches':{'pi':[1,4],'intel':[1,4],'g_short':[1,4],'g_long':[8,64]},'repeats':3,'runs_per_protocol':18,
  'timing_absolute_mean_shift_flag_percent':10,'energy_shift_flag':'abs(new-old) > max(0.10*old_mean, 3*sqrt(old_sample_sd^2/3 + new_sample_sd^2/3))',
  'unconditional_cohort_energy_ratio_bounds':[2/3,1.5],'decision':'Any flag, unavailable label, changed environment/checkpoint/panel or invalid G query mask blocks main. No scaling or replacement; investigate in a separate version. Unflagged comparisons are descriptive acceptance, not proof of equivalence or physical accuracy.'})
 files={str(p.relative_to(PREP)):sha(p) for p in PREP.rglob('*') if p.is_file()};save(PREP/'seal.json',{'version':VERSION,'files':files,'payload_role':'prepared_only_no_hardware_results','mutable_sidecars':['bindings','claims','receipts']})
 print(json.dumps({'status':'prepared_only','main_jobs':{ds:len(plans[f'{ds}-main']['schedule']) for ds in DATASETS},'readiness_jobs':{ds:len(plans[f'{ds}-readiness']['schedule']) for ds in DATASETS},'bridge_jobs':{ds:18 for ds in DATASETS},'holdout_jobs':0,'real_benchmarks':0},indent=2))
if __name__=='__main__':main()
