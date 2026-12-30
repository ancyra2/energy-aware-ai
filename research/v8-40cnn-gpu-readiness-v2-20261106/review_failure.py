"""Retain and verify the failed v1 short diagnostic using existing raw files."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import readiness as local

OUT=local.ROOT/'artifacts/analysis/v8-40cnn-gpu-readiness-v2-20261106'
def main():
 from runtime import validate_result
 from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint,account_gpu_energy
 from energy_benchmark.measurement.nvidia_interval import QUERIES
 require=local.require;source=local.ROOT/'artifacts/results/v8-40cnn-expansion-v1-20261106/g_short/readiness';summary=local.read(source/'summary.json');p=local.original.check('g_short','readiness')
 require([summary[k] for k in ['completed_count','failed_count','not_attempted_count']]==[1,1,16] and summary['status']=='aborted','Expected retained failure counts')
 checks=[]
 for i in [1,2]:
  directory=source/f'attempt_{i:03d}';outcome=local.read(directory/'outcome.json');raw=local.read(Path(outcome['inference_json']));e=p['schedule'][i-1]
  require(outcome['entry']==e,'Wrong failed-stage job');validate_result(p,e,raw)
  instrument=local.read(directory/'instrument-boundaries.json');obs=local.read(directory/'observer.json');calls=local.read(directory/'api-calls.json')['calls']
  require(obs['completed'] and obs['failure'] is None and obs['interval_energy_queries'] is False and obs['query_order']==[q[0] for q in QUERIES],'G collector changed or failed')
  total=[c for c in calls if c['api']=='nvmlDeviceGetTotalEnergyConsumption'];polls=[c for c in total if c['role']=='interval_observer']
  require(len(total)==2 and not polls,'Unexpected interval polling or endpoint count')
  a,b=outcome['pipeline_anchors_ns'];energy=account_gpu_energy(GpuCounterEndpoint(**instrument['start']),GpuCounterEndpoint(**instrument['end']),a,b,8)
  require(energy==outcome['energy'],'Energy/null-reason reconstruction differs')
  checks.append({'model':e['model'],'batch_size':e['batch_size'],'inference_status':raw['status'],'measured_images':raw['statistics']['measured_images'],'pipeline_ms':1000*raw['statistics']['wall_clock_measured_duration_s'],'outcome_status':outcome['status'],'energy_status':energy['status'],'energy_reason':energy['reason'],'start_energy_mj':energy['start']['energy_mj'],'end_energy_mj':energy['end']['energy_mj'],'energy_j':energy['energy_j'],'total_energy_calls':len(total),'interval_energy_calls':len(polls),'G_collector_completed':obs['completed'],'peak_reserved_bytes':outcome['peak_reserved_bytes']})
 require(checks[1]['model']=='dpn68' and checks[1]['outcome_status']=='energy_unavailable' and checks[1]['start_energy_mj']==checks[1]['end_energy_mj'],'Failed cell reason differs')
 require(not OUT.exists(),'Preserve previous failure review');OUT.mkdir(parents=True)
 hashes={str(f.relative_to(local.ROOT)):local.sha(f) for f in source.rglob('*') if f.is_file()}
 claim=local.PREP/'claims/g_short-readiness.json';hashes[str(claim.relative_to(local.ROOT))]=local.sha(claim)
 local.save(OUT/'failed-v1-review.json',{'status':'verified_failed_v1_preserved_not_accepted','raw_hashes':hashes,'counts':{'completed':1,'failed':1,'not_attempted':16},'attempted_cells':checks,'cause':'Positive energy delta was incorrectly required for an eight-image runtime readiness gate. DPN inference completed but its source counter did not advance.','twofold_regime_recurrence_established':False,'OOM_established':False,'v2_scope':'Restore historical runtime-only readiness; separate pre-load source API availability; unchanged G bridge/main energy requirements','actual_workloads_launched_by_review':0})
 print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
