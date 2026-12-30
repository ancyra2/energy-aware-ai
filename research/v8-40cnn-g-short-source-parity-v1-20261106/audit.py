"""File-only paired diagnostic audit; never clears the original bridge flag."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import csv,json,math,statistics as st,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import experiment as exp

OUT=exp.ROOT/'artifacts/analysis'/exp.VERSION

def pair_results(runs):
 require=exp.require;require(len(runs)==36,'All 36 diagnostic runs required')
 pairs=[]
 for pair_id in range(1,19):
  rows=[r for r in runs if r['pair_id']==pair_id]
  require(len(rows)==2 and {r['arm'] for r in rows}==set(exp.ARMS),'Incomplete or duplicate source pair')
  rows=sorted(rows,key=lambda r:r['sequence_index']);a=next(r for r in rows if r['arm']==exp.ARMS[0]);b=next(r for r in rows if r['arm']==exp.ARMS[1])
  require(all(a[k]==b[k] for k in ['model','batch_size','repeat_index','identity']),'Paired runtime identity differs')
  require(all(type(r[k]) in (int,float) and math.isfinite(r[k]) and r[k]>0 for r in rows for k in ['energy_j','pipeline_s']),'Invalid paired source label')
  pairs.append({'pair_id':pair_id,'model':a['model'],'batch_size':a['batch_size'],'repeat_index':a['repeat_index'],'first_arm':rows[0]['arm'],'historical_path_energy_j':a['energy_j'],'adapter_path_energy_j':b['energy_j'],'adapter_over_historical_energy_ratio':b['energy_j']/a['energy_j'],'energy_difference_j':b['energy_j']-a['energy_j'],'historical_path_pipeline_s':a['pipeline_s'],'adapter_path_pipeline_s':b['pipeline_s'],'adapter_over_historical_pipeline_ratio':b['pipeline_s']/a['pipeline_s']})
 conditions=[]
 for model in exp.BRIDGE:
  for batch in [1,4]:
   ps=[p for p in pairs if (p['model'],p['batch_size'])==(model,batch)]
   require(len(ps)==3 and {p['repeat_index'] for p in ps}=={1,2,3},'Three independent fresh-process pair repeats required')
   av=[p['historical_path_energy_j']/300 for p in ps];bv=[p['adapter_path_energy_j']/300 for p in ps]
   times_a=[p['historical_path_pipeline_s'] for p in ps];times_b=[p['adapter_path_pipeline_s'] for p in ps]
   threshold=max(.1*st.mean(av),3*math.sqrt(st.stdev(av)**2/3+st.stdev(bv)**2/3));eratio=st.mean(bv)/st.mean(av);tratio=st.mean(times_b)/st.mean(times_a)
   conditions.append({'model':model,'batch_size':batch,'pairs':3,'historical_path_mean_j_per_image':st.mean(av),'adapter_path_mean_j_per_image':st.mean(bv),'historical_path_sample_sd_j_per_image':st.stdev(av),'adapter_path_sample_sd_j_per_image':st.stdev(bv),'mean_energy_ratio':eratio,'median_pair_energy_ratio':st.median(p['adapter_over_historical_energy_ratio'] for p in ps),'mean_pipeline_ratio':tratio,'descriptive_energy_difference_threshold_j_per_image':threshold,'path_energy_review_flag':abs(st.mean(bv)-st.mean(av))>threshold,'path_timing_review_flag':abs(tratio-1)>.1,'interpretation':'Descriptive path contrast only; no equivalence or main bridge waiver'})
 return pairs,conditions

def audit():
 require=exp.require;read=exp.read;sha=exp.sha;save=exp.save
 require(not OUT.exists(),'Preserve existing diagnostic analysis; use a new version')
 p=exp.check();summary=read(exp.RESULTS/'summary.json');claimpath=exp.REG/'claims/source-parity.json';claim=read(claimpath)
 require(summary['version']==exp.VERSION and summary['dataset']==p['dataset'] and summary['stage']=='diagnostic' and summary['status']=='completed','Diagnostic incomplete')
 require(summary['completed_count']==len(summary['attempts'])==36 and summary['failed_count']==summary['not_attempted_count']==0,'Full paired grid required without exclusions')
 require(summary['claim_sha256']==sha(claimpath) and claim['version']==exp.VERSION and claim['applications_closed'] is True and claim['plan_sha256']==sha(exp.REG/'plan.json') and claim['registration_seal_sha256']==sha(exp.REG/'seal.json'),'Diagnostic claim/source linkage differs')
 binding=read(exp.PREP/'bindings/g_short.json');trigger=exp.PREP/'receipts/g_short-bridge.json';trigger_hash=sha(trigger)
 require(claim['target_binding_sha256']==sha(exp.PREP/'bindings/g_short.json') and claim['source_bridge_receipt_sha256']==trigger_hash and claim['runtime_readiness_receipt_sha256']==sha(exp.PREP/'receipts/g_short-readiness.json'),'Diagnostic prerequisite linkage differs')
 review=exp.load('parity_saved_G_review',exp.ROOT/'research/v8-40cnn-local-review-v1-20261106/review_g_short_bridge.py');helpers=review.load_helpers()
 numeric=exp.load('parity_saved_numeric_audit',exp.ROOT/'research/v8-40cnn-local-review-v1-20261106/audit_intel_main.py')
 sources={};runs=[];ids=set()
 for stored,e in zip(summary['attempts'],p['schedule'],strict=True):
  folder=exp.RESULTS/f"attempt_{e['sequence_index']:03d}";o=read(folder/'outcome.json')
  require(stored['status']=='completed' and all(stored[k]==v for k,v in e.items()) and stored['outcome']==o and o['entry']==e and o['status']=='completed','Ordered diagnostic result differs')
  require(o['diagnostic_version']==exp.VERSION and o['source_arm']==e['arm'] and o['pair_id']==e['pair_id'] and o['no_main_acceptance'] is True,'Diagnostic source tag differs')
  require(read(folder/'job.json')=={'dataset':p['dataset'],'stage':'diagnostic','entry':e,'claim_sha256':sha(claimpath)},'Diagnostic job differs')
  require(read(folder/'worker-claim.json')=={'entry':e,'claim_sha256':sha(claimpath),'registration_seal_sha256':sha(exp.REG/'seal.json')},'Diagnostic worker claim differs')
  require(read(folder/'environment.json')=={'outside_measured_interval':True,'environment':binding['environment'],'target_binding_sha256':p['target_binding_sha256']},'Diagnostic target drift')
  jp,cp=[Path(o[k]).resolve() for k in ['inference_json','inference_csv']]
  require(jp.parent==folder and cp==jp.with_suffix('.csv'),'Inference outside exclusive worker folder')
  raw=read(jp);require(raw['run_id'] not in ids and datetime.fromisoformat(raw['started_at_utc'])>=datetime.fromisoformat(claim['claimed_at_utc']),'Duplicate or preclaim inference');ids.add(raw['run_id'])
  if e['arm']==exp.ARMS[0]:
   sourcefile=folder/'source-historical-outcome.json';source=read(sourcefile)
   require(o['source_historical_outcome']==str(sourcefile.relative_to(exp.ROOT)) and source['job']['entry']==e and source['job']['arm']=='G' and source['observer_arm']=='G','Historical source evidence differs')
   require(all(source[k]==o[k] for k in ['status','statistics','energy','pipeline_anchors_ns','inference_json','inference_csv','gpu_identity']),'Historical/canonical view differs')
   require(raw['runtime_metadata']['config']['environment_label']=='gpu-g-short-twenty-v1-20261106','Historical path environment label changed')
   one=review.audit_one(folder,'historical_G',helpers,sources)
  else:
   require(raw['runtime_metadata']['config']['environment_label']=='v8-40cnn-expansion-v1-20261106-g_short','Adapter path environment label changed')
   one=review.audit_one(folder,'new_bridge',helpers,sources)
  numeric.check_statistics(raw,o['pipeline_anchors_ns']);numeric.check_csv(raw,cp)
  expected=p['expansion_acquisition_plan']
  require(raw['runtime_metadata']['checkpoint_sha256']==e['checkpoint_sha256'] and raw['dataset']['panel_sample_ids']==expected['panel_sample_ids'],'Registered checkpoint/panel changed')
  for key,expected_value in expected['gpu_backend_reference'].items():require(raw['runtime_metadata'][key]==expected_value,'Backend changed: '+key)
  one.update(sequence_index=e['sequence_index'],pair_id=e['pair_id'],arm=e['arm']);runs.append(one)
  for file in folder.rglob('*'):
   if file.is_file():sources[str(file.relative_to(exp.ROOT))]=sha(file)
 pairs,conditions=pair_results(runs)
 require(sha(trigger)==trigger_hash and read(trigger)['status']=='review_required' and not (exp.PREP/'claims/g_short-main.json').exists(),'Diagnostic cannot waive/launch main')
 result={'version':exp.VERSION,'status':'verified_diagnostic_only_main_remains_blocked','runs':runs,'pairs':pairs,'conditions':conditions,'completed_runs':36,'complete_pairs':18,'mean_ratio_median_across_conditions':st.median(c['mean_energy_ratio'] for c in conditions),'source_hashes':sources,'original_flagged_bridge_sha256':trigger_hash,'main_accepted':False,'old_labels_corrected':False,'model_fits':0,'physical_validation':False,'interpretation':'Current source-path sensitivity diagnostic. Even close paired agreement cannot prove source accuracy/equivalence, explain the historical shift or retrospectively clear the bridge.'}
 OUT.mkdir(parents=True);save(OUT/'audit.json',result)
 for name,rows in [('pairs.csv',pairs),('conditions.csv',conditions)]:
  with (OUT/name).open('x',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 lines=['# Paired G source-path diagnostic — saved-data review','','All36 jobs/18 adjacent pairs pass raw source/runtime/counter/query audits. The original G SHORT bridge remains review_required; this audit grants no main acceptance.','','| Model | Batch | Historical-path J/image | Adapter-path J/image | Mean energy ratio B/A | Mean time ratio B/A |','| --- | --- | --- | --- | --- | --- |']
 for c in conditions:lines.append(f"| {c['model']} | {c['batch_size']} | {c['historical_path_mean_j_per_image']:.6f} | {c['adapter_path_mean_j_per_image']:.6f} | {c['mean_energy_ratio']:.6f} | {c['mean_pipeline_ratio']:.6f} |")
 lines.extend(['','The A label denotes the historical worker **code path executed now**, not historical measured data. All paired repeats/differences, order, API traces, nominal power integrals and boundary context are retained. Descriptive flags use the previously stated10%/sample-scatter review rules; an unflagged result is not formal equivalence. Pairs are adjacent and overall first-arm order is9/9, with unavoidable per-condition2:1 balance over3 repeats. No source-label correction, selected-repeat replacement, waveform shift, physical calibration, estimator fit or automatic follow-up is performed. No code-path result alone establishes the cause of a historical/current regime shift.'])
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 files={**sources,**read(exp.REG/'inputs.json')}
 for directory in [OUT,exp.REG]:
  files.update({str(f.relative_to(exp.ROOT)):sha(f) for f in directory.rglob('*') if f.is_file()})
 exp.verify_files(files);save(OUT/'seal.json',{'version':exp.VERSION,'files':files})
 return {'status':result['status'],'completed_runs':36,'pairs':18,'condition_energy_ratio_median':result['mean_ratio_median_across_conditions'],'main_accepted':False,'report':str(OUT/'REPORT.md')}
if __name__=='__main__':print(json.dumps(audit(),indent=2))
