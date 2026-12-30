"""Audit saved owner-run Intel expansion data; no model/counter execution or fit."""
import csv,json,math,sys
from dataclasses import asdict
from datetime import datetime,UTC
from pathlib import Path
from statistics import mean,stdev

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
BASE=ROOT/'research/v8-40cnn-expansion-v1-20261106'
sys.path[:0]=[str(BASE),str(ROOT/'src'),str(ROOT/'scripts')]
import campaign
from common import DEV,HOLD,PREP,require,read,save,sha,verify_files
from runtime import validate_result
from audit_v6_intel_prospective_v1 import close,group_runs
from energy_benchmark.benchmark.statistics import summarize
from energy_benchmark.measurement.intel_rapl import CounterEndpoint,account_package_energy

VERSION='v8-40cnn-intel-main-review-v1-20261106'
OUTPUT=ROOT/'artifacts/analysis'/VERSION

def check_csv(raw,path):
 m=raw['runtime_metadata']
 expected={'schema_version':raw['schema_version'],'result_type':raw['result_type'],'run_id':raw['run_id'],'started_at_utc':raw['started_at_utc'],'model_name':m['model_name'],'device':m['device'],'dtype':m['dtype'],'checkpoint_sha256':m['checkpoint_sha256'],'manifest_sha256':raw['dataset']['manifest_sha256'],**m['config'],**raw['statistics']}
 with Path(path).open(newline='') as f:rows=list(csv.DictReader(f))
 require(len(rows)==1 and set(rows[0])==set(expected),'CSV schema/count mismatch')
 for k,v in expected.items():
  if type(v) in (int,float):close(float(rows[0][k]),v,'CSV value mismatch: '+k)
  else:require(rows[0][k]==str(v),'CSV text mismatch: '+k)

def check_statistics(raw,anchors):
 start,end=anchors;batches=raw['batches'];s=raw['statistics']
 require(all(type(v) is int for v in anchors) and end>start,'Invalid timing anchors')
 require(all(type(b[k]) is int and b[k]>=0 for b in batches for k in ['preparation_ns','transfer_ns']),'Invalid input timing')
 expected=asdict(summarize(tuple(b['forward_latency_ns'] for b in batches),end-start,1))
 expected.pop('throughput_samples_per_s');expected.pop('throughput_inferences_per_s')
 count=sum(b['batch_size_actual'] for b in batches);wall=(end-start)/1e9;forward=sum(b['forward_latency_ns'] for b in batches)/1e9
 expected.update(measured_images=count,measured_batches=len(batches),pipeline_batches_per_s=len(batches)/wall,pipeline_images_per_s=count/wall,forward_batches_per_s=len(batches)/forward,forward_images_per_s=count/forward,preparation_duration_s=sum(b['preparation_ns'] for b in batches)/1e9,transfer_duration_s=sum(b['transfer_ns'] for b in batches)/1e9)
 require(set(expected)==set(s),'Statistics schema mismatch')
 for k,v in expected.items():close(v,s[k],'Raw batch timing mismatch: '+k)

def audit():
 plan=campaign.check('intel','main');folder=ROOT/plan['result_directory'];summary=read(folder/'summary.json')
 require(summary['version']==campaign.VERSION and summary['dataset']=='intel' and summary['stage']=='main' and summary['status']=='completed','Wrong/incomplete main stage')
 require([summary[k] for k in ['completed_count','failed_count','not_attempted_count']]==[54,0,0] and len(summary['attempts'])==len(plan['schedule'])==54,'Incomplete main grid')
 claimpath=PREP/'claims/intel-main.json';claim=read(claimpath);bindingpath=PREP/'bindings/intel.json';binding=read(bindingpath)
 require(claim['version']==campaign.VERSION and claim['dataset']=='intel' and claim['stage']=='main' and claim['applications_closed'] is True,'Main claim identity/owner acknowledgement differs')
 require(summary['claim_sha256']==sha(claimpath) and claim['plan_sha256']==sha(PREP/'plans/intel-main.json') and claim['binding_sha256']==sha(bindingpath) and claim['preparation_seal_sha256']==sha(PREP/'seal.json'),'Claim/plan/binding linkage differs')
 links=[claimpath,bindingpath,PREP/'seal.json',PREP/'plans/intel-main.json']
 for stage in ['readiness','bridge']:
  r=campaign.receipt(stage,'intel');rp=PREP/'receipts'/f'intel-{stage}.json';links.append(rp)
  require(claim['prerequisite_receipts'][stage]==sha(rp),'Prerequisite receipt changed after main launch')
  require(not r['review_flags'],'Prerequisite review flag')
 claimed=datetime.fromisoformat(claim['claimed_at_utc']);identities={r['model']:r for r in read(campaign.DATA/'model-identities.json')['models']}
 manifestpath=ROOT/plan['runtime']['manifest'];manifest=read(manifestpath);imagebinding=read(ROOT/plan['runtime']['binding'])
 panel=[s['sample_id'] for s in sorted((s for s in manifest['samples'] if s['split']=='test'),key=lambda s:s['split_position'])[:100]]
 require(panel==plan['panel_sample_ids'] and not set(plan['models'])&set(HOLD),'Panel or development roles differ')
 runs=[];run_ids=set();temperatures=[];missing_temperature=0
 for stored,e in zip(summary['attempts'],plan['schedule'],strict=True):
  directory=folder/f"attempt_{e['sequence_index']:03d}";outcome=read(directory/'outcome.json')
  require(stored['status']=='completed' and all(stored[k]==v for k,v in e.items()) and stored['outcome']==outcome,'Ordered summary/outcome differs')
  require(outcome['entry']==e and outcome['status']=='completed','Wrong/incomplete outcome')
  require(read(directory/'job.json')=={'dataset':'intel','stage':'main','entry':e,'claim_sha256':sha(claimpath)},'Job linkage differs')
  require(read(directory/'worker-claim.json')=={'entry':e,'claim_sha256':sha(claimpath),'preparation_seal_sha256':sha(PREP/'seal.json')},'Worker claim differs')
  require(read(directory/'environment.json')=={'outside_measured_interval':True,'environment':binding['environment'],'binding_sha256':sha(bindingpath)},'Worker environment differs')
  jp,cp=[Path(outcome[k]).resolve() for k in ['inference_json','inference_csv']]
  require(jp.parent==directory and cp==jp.with_suffix('.csv'),'Raw paths outside registered attempt')
  raw=read(jp);validate_result(plan,e,raw);m=raw['runtime_metadata'];s=raw['statistics'];cfg=m['config'];batches=raw['batches']
  require(raw['run_id']==outcome['run_id'] and raw['run_id'] not in run_ids and s==outcome['statistics'],'Duplicate run or summary statistics differ');run_ids.add(raw['run_id'])
  require(datetime.fromisoformat(raw['started_at_utc'])>=claimed,'Inference predates owner claim')
  require(cfg=={'batch_size':e['batch_size'],'warmup':e['warmup'],'iterations':e['iterations'],'threads':4,'device':'cpu','environment_label':campaign.VERSION+'-intel'},'Full runtime config differs')
  require(m['parameter_count']==identities[e['model']]['parameter_count'] and m['input_shape_requested']==[e['batch_size'],3,224,224],'Model size/input shape differs')
  for package,key in [('torch','torch_version'),('torchvision','torchvision_version'),('Pillow','pillow_version')]:require(m[key]==binding['environment']['packages'][package],'Runtime package drift: '+package)
  for key in ['kernel','architecture','cpu_model']:require(m['system'][key]==binding['environment'][key],'Runtime host drift: '+key)
  require(raw['dataset']['manifest_sha256']==sha(manifestpath) and raw['dataset']['assignment_sha256']==imagebinding['assignment_sha256'] and raw['dataset']['split_sha256']==imagebinding['split_sha256'] and raw['dataset']['test_images']==4050,'Manifest/split/classification test identity differs')
  require(raw['preprocessing']=={'resize':[224,224],'interpolation':'bilinear','antialias':True,'crop':None,'mean':[.485,.456,.406],'std':[.229,.224,.225],'input':'PIL RGB -> float32 CHW / 255'},'Preprocessing differs')
  require([b['iteration'] for b in batches]==list(range(1,e['iterations']+1)) and [b['test_start_position'] for b in batches]==[(i*e['batch_size'])%100 for i in range(e['iterations'])],'Batch index/position order differs')
  check_statistics(raw,outcome['pipeline_anchors_ns']);check_csv(raw,cp)
  boundaries=read(directory/'instrument-boundaries.json')
  require(boundaries['energy_error'] is None and boundaries['pipeline_anchors_ns']==outcome['pipeline_anchors_ns'],'Boundary anchors/error differs')
  a,b=boundaries['pipeline_anchors_ns'];energy=account_package_energy(CounterEndpoint(**boundaries['start']),CounterEndpoint(**boundaries['end']),a,b,300)
  require(energy==outcome['energy'] and type(energy['energy_j']) in (int,float) and energy['energy_j']>0,'Raw RAPL recomputation differs')
  require(boundaries['endpoint_call_envelopes_ns']==outcome['endpoint_call_envelopes_ns'] and len(boundaries['endpoint_call_envelopes_ns'])==2 and boundaries['temperature_boundaries']==outcome['temperature_boundaries'],'Instrument sidecars differ')
  require(len(raw['telemetry'])==len(boundaries['temperature_boundaries'])==3,'Boundary observation count differs')
  for t in raw['telemetry']:
   value=t['snapshot']['cpu_temperature_c']
   if value is None:missing_temperature+=1
   else:require(math.isfinite(value),'Invalid boundary temperature');temperatures.append(value)
  runs.append({'sequence_index':e['sequence_index'],'model':e['model'],'batch_size':e['batch_size'],'repeat_index':e['repeat_index'],'checkpoint_sha256':e['checkpoint_sha256'],'run_id':raw['run_id'],'inference_json':str(jp.relative_to(ROOT)),'processed_images':300,'forward_ms_per_image':s['summed_inference_duration_s']*1000/300,'pipeline_ms_per_image':s['wall_clock_measured_duration_s']*1000/300,'package_energy_j_per_image':energy['energy_j_per_processed_image'],'counter_boundary_gap_upper_s':energy['boundary_gap_upper_bound_s']})
 conditions=group_runs(runs)
 for c in conditions:
  rows=[r for r in runs if (r['model'],r['batch_size'])==(c['model'],c['batch_size'])]
  for metric in ['package_energy_j_per_image','forward_ms_per_image','pipeline_ms_per_image']:
   values=[r[metric] for r in rows];c[metric+'_values']=values;c[metric+'_sample_sd']=stdev(values);c[metric+'_cv_percent']=100*stdev(values)/mean(values)
 hashes={str(p.relative_to(ROOT)):sha(p) for p in folder.rglob('*') if p.is_file()}
 hashes.update({str(p.relative_to(ROOT)):sha(p) for p in links})
 return {'version':VERSION,'status':'verified_54_owner_run_intel_main','dataset':'intel','stage':'main','completed_runs':54,'condition_means':18,'architectures':6,'measured_image_occurrences':16200,'warmup_image_occurrences':2160,'raw_files':hashes,'runs':runs,'conditions':conditions,'temperature_boundary_range_c':[min(temperatures),max(temperatures)] if temperatures else None,'missing_temperature_boundaries':missing_temperature,'physical_validation':False,'model_fits':0,'holdout_costs_used':False,'qualification':'Six new DEV architectures; 54 repeats are not 54 independent architectures. RAPL package-0 source labels include background work; no idle subtraction or physical calibration. No energy regression R2 is produced.'}

def main():
 require(not OUTPUT.exists(),'Preserve the existing main audit; use a new version')
 result=audit();OUTPUT.mkdir(parents=True)
 save(OUTPUT/'audit.json',result)
 for name,rows in [('runs.csv',result['runs']),('conditions.csv',result['conditions'])]:
  with (OUTPUT/name).open('x',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));writer.writeheader();writer.writerows(rows)
 sourcepaths=[Path(__file__),ROOT/'scripts/audit_v6_intel_prospective_v1.py',ROOT/'src/energy_benchmark/benchmark/statistics.py',ROOT/'src/energy_benchmark/measurement/intel_rapl.py',BASE/'campaign.py',BASE/'runtime.py',BASE/'common.py']
 save(OUTPUT/'source-links.json',{str(p.relative_to(ROOT)):sha(p) for p in sourcepaths})
 lines=['# Intel expansion main acquisition review','', 'All 54 owner-run main jobs pass the saved-data audit: six DEV CNNs, batches 1/2/4, three repeats, 18 condition means, 16,200 measured image occurrences. Accepted readiness and bridge receipts remain linked. No actual workload or estimator fit was launched by this auditor.','', '| Model | Batch | Package J/image mean | Sample SD | CV % | Pipeline ms/image mean |','| --- | --- | --- | --- | --- | --- |']
 for c in result['conditions']:lines.append(f"| {c['model']} | {c['batch_size']} | {c['package_energy_j_per_image']:.6f} | {c['package_energy_j_per_image_sample_sd']:.6f} | {c['package_energy_j_per_image_cv_percent']:.3f} | {c['pipeline_ms_per_image']:.6f} |")
 lines.extend(['','All raw repeat values, IDs and sample SD/CV remain in audit.json/conditions.csv. Three repeats are not independent architectures. High variation is retained; no run exclusion or calibration is applied. RAPL package-0 is not whole-laptop/process-only/physically calibrated energy. These six are development data, not the eight independent holdouts. No new R2, feature repair, model fit, Pi/GPU run or V18 edit was performed.','',f"Observed boundary temperature range: {result['temperature_boundary_range_c']} °C; missing observations: {result['missing_temperature_boundaries']}. Temperatures are descriptive, with no added exclusion/admission threshold."])
 (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 files={**result['raw_files'],**read(OUTPUT/'source-links.json')}
 for p in OUTPUT.iterdir():
  if p.is_file():files[str(p.relative_to(ROOT))]=sha(p)
 verify_files(files);save(OUTPUT/'seal.json',{'version':VERSION,'files':files})
 print(json.dumps({'status':result['status'],'completed_runs':54,'conditions':18,'raw_and_link_files_checked':len(result['raw_files']),'energy_repeat_cv_percent_range':[min(c['package_energy_j_per_image_cv_percent'] for c in result['conditions']),max(c['package_energy_j_per_image_cv_percent'] for c in result['conditions'])],'report':str(OUTPUT/'REPORT.md')},indent=2))
if __name__=='__main__':main()
