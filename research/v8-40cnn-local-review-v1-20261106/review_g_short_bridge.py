"""Saved-record investigation of the flagged G SHORT bridge; no acquisition."""
import csv,importlib.util,io,json,math,statistics as st,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'research/v8-40cnn-expansion-v1-20261106'),str(ROOT/'src'),str(ROOT/'scripts')]
import campaign
from common import read,save,sha,require,verify_files,PREP
from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint,account_gpu_energy
from energy_benchmark.measurement.nvidia_interval import QUERIES

OUT=ROOT/'artifacts/analysis/v8-40cnn-g-short-bridge-review-v1-20261106'

def load_helpers():
 def load(name,path):
  spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
 old=load('bridge_original_G_namespace',ROOT/'research/gpu-g-short-twenty-v1-20261106/isolation.py')
 require('isolation' not in sys.modules,'Use isolated saved-record review process')
 sys.modules['isolation']=old
 return load('bridge_original_query_review',ROOT/'research/gpu-query-isolation-v1-20261105/review_results.py')

def boundary_csv(record):
 commands=record.get('commands',[]);gpu=[];apps=[]
 for c in commands:
  if c.get('returncode')!=0:continue
  rows=list(csv.DictReader(io.StringIO(c.get('stdout','')),skipinitialspace=True))
  if any(a.startswith('--query-gpu=') for a in c['argv']):gpu=rows
  elif any(a.startswith('--query-compute-apps=') for a in c['argv']):apps=rows
 return {'status':record['status'],'gpu_rows':gpu,'compute_app_rows':apps}

def fields_in_pipeline(rows,start,end,key):
 values=[]
 for r in rows:
  field=r['fields'][key];mid=(field['before_ns']+field['after_ns'])/2
  if start<=mid<=end and field['value'] is not None:values.append(field['value'])
 return values

def audit_one(folder,cohort,helpers,files):
 def load(path):
  path=Path(path);files[str(path.relative_to(ROOT))]=sha(path);return read(path)
 o=load(folder/'outcome.json');raw=load(Path(o['inference_json']));obs=load(folder/'observer.json');calls=load(folder/'api-calls.json')['calls']
 b=load(folder/('boundaries.json' if cohort=='historical_G' else 'instrument-boundaries.json'))
 before=load(folder/'boundary-before.json');after=load(folder/'boundary-after.json');e=o['energy'];lo,hi=o['pipeline_anchors_ns'];rows=obs['rows'];m=raw['runtime_metadata']
 entry=o['job']['entry'] if 'job' in o else o['entry']
 require(obs['protocol']=='nvml-g-collector-v1' and obs['arm']=='G' and obs['completed'] and obs['failure'] is None and obs['interval_energy_queries'] is False and obs['period_requested_s']==.1 and obs['post_pipeline_tail_s']==1.2,'G collector metadata changed')
 require(b['start']==e['start'] and b['end']==e['end'] and b['pipeline_anchors_ns']==[lo,hi],'Endpoint sidecar changed')
 require(raw['statistics']==o['statistics'] and raw['statistics']['measured_images']==300 and raw['dataset']['panel_images']==100 and raw['dataset']['completed_panel_cycles']==3,'Raw work/count mismatch')
 require(m['config']['warmup']*entry['batch_size']==40 and m['config']['iterations']*entry['batch_size']==300,'Warmup/iteration mismatch')
 require(m['device']=='cuda' and m['dtype']=='float32' and m['torch_num_threads']==4 and all(m[k] is False for k in ['autocast','cuda_matmul_allow_tf32','cudnn_allow_tf32','cudnn_benchmark','cudnn_deterministic']),'Precision policy differs')
 require([i for bb in raw['batches'] for i in bb['sample_ids']]==raw['dataset']['panel_sample_ids']*3,'Actual panel traversal differs')
 require(math.isclose((hi-lo)/1e9,raw['statistics']['wall_clock_measured_duration_s'],rel_tol=1e-12),'Pipeline timing mismatch')
 recalculated=account_gpu_energy(GpuCounterEndpoint(**e['start']),GpuCounterEndpoint(**e['end']),lo,hi,300)
 require(recalculated==e and e['energy_j']>0,'Raw energy/window reconstruction failed')
 api=helpers.audit_calls(calls,rows,'G',lo,hi)
 endpoints=[c for c in calls if c['role']=='main_endpoint'];require([c['raw_value'] for c in endpoints]==[e['start']['energy_mj'],e['end']['energy_mj']],'Raw API/endpoint mismatch')
 interval=[c for c in calls if c['role']=='interval_observer'];expected=[(r['fields'][q[0]],q) for r in rows for q in QUERIES]
 require(all(list(r['fields'])==[q[0] for q in QUERIES] for r in rows),'G fields changed')
 for c,(f,q) in zip(interval,expected,strict=True):
  require(c['raw_value']==f['value'] and c['scalar_arguments']==list(q[3]) and f['before_ns']<=c['before_ns']<=c['after_ns']<=f['after_ns'],'Per-field API/order/argument/envelope mismatch')
 require(sum(c['api']=='nvmlDeviceGetTotalEnergyConsumption' for c in calls)==2,'Extra total-energy query found')
 power=helpers.power_integral(rows,lo,hi);duration=(hi-lo)/1e9;power_values=fields_in_pipeline(rows,lo,hi,'power_mw');temps=fields_in_pipeline(rows,lo,hi,'temperature_c')
 identity={k:m[k] for k in ['checkpoint_sha256','dtype','device','torch_version','torchvision_version','pillow_version','cudnn_version','cuda_version','float32_matmul_precision','input_shape_requested']}
 identity.update(panel_sample_ids=raw['dataset']['panel_sample_ids'],manifest_sha256=raw['dataset']['manifest_sha256'],preprocessing=raw['preprocessing'],gpu_identity=o['gpu_identity'],warmup=m['config']['warmup'],iterations=m['config']['iterations'],torch_num_threads=m['torch_num_threads'])
 files[str(Path(o['inference_csv']).relative_to(ROOT))]=sha(Path(o['inference_csv']))
 return {'cohort':cohort,'model':entry['model'],'batch_size':entry['batch_size'],'repeat_index':entry['repeat_index'],'folder':str(folder.relative_to(ROOT)),'started_at_utc':raw['started_at_utc'],'energy_j':e['energy_j'],'energy_j_per_image':e['energy_j']/300,'pipeline_s':duration,'pipeline_ms_per_image':duration*1000/300,'counter_quotient_j_per_s':e['energy_j']/duration,'boundary_gap_upper_s':e['boundary_gap_upper_bound_s'],'boundary_gap_percent_of_pipeline':100*e['boundary_gap_upper_bound_s']/duration,'api_audit':api,'interval_energy_calls':sum(c['api']=='nvmlDeviceGetTotalEnergyConsumption' and c['role']=='interval_observer' for c in calls),'power_integral':power,'counter_to_power_integral_ratio':e['energy_j']/power['energy_j'] if power.get('energy_j') else None,'pipeline_power_api_w_mean':st.mean(power_values)/1000 if power_values else None,'pipeline_temperature_c_range':[min(temps),max(temps)] if temps else None,'before':boundary_csv(before),'after':boundary_csv(after),'identity':identity}

def main():
 require(not OUT.exists(),'Preserve prior review; create a new version')
 campaign.check();receipt=read(PREP/'receipts/g_short-bridge.json');require(receipt['status']=='review_required','Expected bridge to remain flagged');verify_files(receipt['raw_hashes'])
 plan=read(PREP/'plans/g_short-bridge.json');oldrows=read(ROOT/plan['bridge_references'][0]['source_path']);folders=[];oldids=[];files={}
 for ref in plan['bridge_references']:
  row=next(r for r in oldrows if (r['model'],r['batch_size'])==(ref['model'],ref['batch_size']))
  oldids.extend(row['repeat_run_ids'])
  folders.extend((ROOT/'artifacts/diagnostics/gpu-g-short-twenty-v1-20261106'/j,'historical_G') for j in row['repeat_run_ids'])
 require(len(set(oldids))==18,'Exact three-repeat historical reference grid required')
 folders.extend((ROOT/plan['result_directory']/f"attempt_{j['sequence_index']:03d}",'new_bridge') for j in plan['schedule'])
 helpers=load_helpers();runs=[audit_one(folder,cohort,helpers,files) for folder,cohort in folders];comparisons=[]
 for ref in plan['bridge_references']:
  old=[r for r in runs if r['cohort']=='historical_G' and (r['model'],r['batch_size'])==(ref['model'],ref['batch_size'])];new=[r for r in runs if r['cohort']=='new_bridge' and (r['model'],r['batch_size'])==(ref['model'],ref['batch_size'])]
  require(len(old)==len(new)==3,'Missing bridge/reference repeats')
  require([r['energy_j_per_image'] for r in old]==ref['energy_values_j_per_image'],'Reference table not equal to original counter labels')
  require(all(r['identity']==old[0]['identity'] for r in old+new),'Hardware/model/library/input/precision/work drift found')
  comparison=campaign.compare_bridge(ref,[r['energy_j_per_image'] for r in new],[r['pipeline_ms_per_image'] for r in new])
  comparison.update(old_energy_mean=ref['energy_mean'],old_pipeline_mean=ref['pipeline_mean'],old_energy_values=[r['energy_j_per_image'] for r in old],new_energy_values=[r['energy_j_per_image'] for r in new],old_energy_sample_cv_percent=100*st.stdev(r['energy_j_per_image'] for r in old)/ref['energy_mean'],new_energy_sample_cv_percent=100*st.stdev(r['energy_j_per_image'] for r in new)/comparison['energy_mean'])
  comparisons.append(comparison)
 ratio=st.median(c['energy_ratio'] for c in comparisons);require(not 2/3<=ratio<=1.5,'Expected cohort drift flag retained')
 require(not (PREP/'claims/g_short-main.json').exists(),'Do not start main on a flagged bridge')
 cohorts={}
 for cohort in ['historical_G','new_bridge']:
  rs=[r for r in runs if r['cohort']==cohort];before_states=Counter(row.get('pstate','missing') for r in rs for row in r['before']['gpu_rows'])
  ratios=[r['counter_to_power_integral_ratio'] for r in rs if r['counter_to_power_integral_ratio'] is not None]
  cohorts[cohort]={'runs':len(rs),'interval_energy_calls':sum(r['interval_energy_calls'] for r in rs),'energy_endpoint_calls':36,'initial_GPU_pstates':dict(before_states),'counter_to_power_integral_ratio_range':[min(ratios),max(ratios)] if ratios else None,'counter_to_power_integral_ratio_median':st.median(ratios) if ratios else None,'counter_window_extra_percent_range':[min(r['boundary_gap_percent_of_pipeline'] for r in rs),max(r['boundary_gap_percent_of_pipeline'] for r in rs)],'before_compute_app_records':sum(len(r['before']['compute_app_rows']) for r in rs)}
 OUT.mkdir(parents=True)
 result={'status':'review_required_main_blocked','review_flags':receipt['review_flags'],'conditions_compared':6,'old_runs':18,'new_runs':18,'energy_ratio_median':ratio,'all_identity_comparisons_equal':True,'cohorts':cohorts,'comparisons':comparisons,'runs':runs,'source_hashes':files,'conclusion':'Current and historical application G query masks and exact source-label arithmetic pass. Energy shifts exceed the predeclared gate despite similar pipeline times. Initial GPU state observations differ, but neither this nor source/internal update behavior is established as the cause. No correction, equivalence, physical calibration or automatic rerun is justified.','main_started':False,'hardware_runs_launched_by_review':0,'model_fits':0}
 save(OUT/'review.json',result)
 lines=['# G SHORT bridge drift investigation — main remains blocked','','18/18 new bridge jobs are valid raw acquisitions, but the registered comparison is review_required. Two model/batch energy shifts and the cohort-median ratio flag remain. All six pipeline mean changes are below the 10% timing threshold.','','| Model | Batch | Old J/image | New J/image | Energy change % | Pipeline change % | Flag |','| --- | --- | --- | --- | --- | --- | --- |']
 for c in comparisons:lines.append(f"| {c['model']} | {c['batch_size']} | {c['old_energy_mean']:.6f} | {c['energy_mean']:.6f} | {100*(c['energy_ratio']-1):+.2f} | {100*(c['pipeline_ratio']-1):+.2f} | {'energy review' if c['energy_review_flag'] else 'none individually'} |")
 lines.extend(['',f'Cohort median new/old energy ratio: {ratio:.6f}. Fixed acceptable descriptive interval: [2/3, 1.5]. The individual-repeat scatter threshold does not override this cohort gate.','', 'The exact 18 historical reference raw runs were rejoined from the registered G-short study. Checkpoint hashes, GPU UUID/driver, torch/torchvision/Pillow/cuDNN/CUDA versions, FP32/highest matmul, input dimensions/preprocessing, exact panel IDs/manifest, warm-up and denominators all match across matched conditions. Energy values in the reference table equal the recomputed original endpoint deltas; there is no discovered wrong long/short reference or image normalization error.','', 'Existing original query-review helpers were reused to validate all 36 runs: exactly two main-thread energy calls and three main-thread temperatures per run, the eight G interval fields/order/selectors, per-field/API raw values/time envelopes, distinct observer thread, positive bracketing counter arithmetic and pipeline durations. Both cohorts have zero application interval total-energy polling. The current trace therefore does not demonstrate recurrence of the earlier polling-associated twofold mechanism. This does not prove either cohort is physically calibrated.','',f'Historical before-work P-state observations: {cohorts["historical_G"]["initial_GPU_pstates"]}; new bridge: {cohorts["new_bridge"]["initial_GPU_pstates"]}. These are boundary observations, not proof of a fixed state throughout measurement or a causal explanation. No pre-work compute-app entry was observed in either matched cohort; this does not exclude all background/display/OS activity.','',f'Counter / nominal NVML power-integral ratio ranges: old {cohorts["historical_G"]["counter_to_power_integral_ratio_range"]}; new {cohorts["new_bridge"]["counter_to_power_integral_ratio_range"]}. This recomputes the existing nominal trapezoid diagnostic on saved G power samples only. Both channels share NVML provenance; neither agreement nor disagreement is independent physical validation. No integral replaces the counter label, and no sensor delay/shift/update interval or energy correction was estimated.','', 'Do not launch G SHORT main, replace the review_required receipt, loosen thresholds, delete/repeat selected jobs, scale new labels to old means or refit the estimator to hide drift. Preserve the 18 runs and every old study unchanged. Intel main remains verified; G LONG/Pi/holdout measurements remain unstarted in this stage.','', 'Next bounded investigation, if pursued, should separately register a balanced paired comparison of the exact historical G worker path and the new G bridge adapter on the same old checkpoints and original SHORT workload. Keep G in both arms (no full-energy-polling arm), match model/batch/FP32/panel, rotate A/B order, retain all endpoints/API/boundary context, and make no post-hoc correction. This is a proposed diagnostic, not an enabled or launched experiment. It could isolate adapter-path sensitivity under the current environment; it cannot by itself establish the cause of a historical/current source shift.'])
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 files.update({str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'research/gpu-g-short-twenty-v1-20261106/isolation.py',ROOT/'research/gpu-query-isolation-v1-20261105/review_results.py',PREP/'receipts/g_short-bridge.json',PREP/'plans/g_short-bridge.json']})
 files.update({str(p.relative_to(ROOT)):sha(p) for p in OUT.iterdir() if p.is_file()});verify_files(files);save(OUT/'seal.json',{'version':'v8-40cnn-g-short-bridge-review-v1-20261106','files':files})
 print(json.dumps({k:result[k] for k in ['status','energy_ratio_median','all_identity_comparisons_equal','cohorts','main_started']},indent=2))
if __name__=='__main__':main()
