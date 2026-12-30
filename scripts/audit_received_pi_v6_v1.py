"""Re-audit transferred Pi evidence offline with a portable in-memory reader."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import pi_v6_prospective as pi
import pi_v6_results_transfer as transfer
from audit_pi_v6_v2 import read_audit_view, provenance
from prospective_v6_input_adapter_v2 import bind
from energy_benchmark.benchmark import prospective_v6_campaign as original
from energy_benchmark.measurement.estimation import EstimationPolicy
from energy_benchmark.measurement.powerjoular_adapter import adapt_estimate, TimingQualification

OUTPUT=Path('artifacts/analysis/v6-pi-received-audit-v1-20261104')


class PiReader:
    def __init__(self,root,original_root):
        self.root=Path(root).resolve();self.original_root=str(Path(original_root))

    def map_value(self,value):
        if isinstance(value,str) and (value==self.original_root or value.startswith(self.original_root+'/')):
            path=self.root/Path(value).relative_to(self.original_root)
            # Metadata may legitimately name .venv/bin/python, a symlink to
            # /usr/bin. Enforce lexical containment here; actual file reads
            # additionally enforce resolved containment in path().
            pi.require(Path(os.path.normpath(path)).is_relative_to(self.root),'Mapped Pi path escapes checkout')
            return str(path)
        if isinstance(value,list):return [self.map_value(x) for x in value]
        if isinstance(value,dict):return {k:self.map_value(v) for k,v in value.items()}
        return value

    def path(self,value):
        p=Path(self.map_value(str(value)))
        if not p.is_absolute():p=self.root/p
        p=p.resolve()
        pi.require(p.is_relative_to(self.root),'Pi reader only accepts checkout paths')
        return p

    def read(self,path):
        # The canonical bytes always stay intact. Only old cooldown schema and
        # exact old-root references are exposed as a compatible in-memory view.
        return self.map_value(read_audit_view(self.path(path)))


def close(actual,expected,label):
    pi.require(math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-12),label)


def recompute_metrics(actual,predicted):
    y=np.asarray(actual,dtype=float);p=np.asarray(predicted,dtype=float)
    pi.require(y.shape==p.shape and y.ndim==1 and len(y)==18 and np.isfinite(y).all()
               and np.isfinite(p).all() and (y>0).all(),'Incomplete/nonfinite Pi condition grid')
    error=p-y;denom=np.sum((y-y.mean())**2)
    return {'n_conditions':len(y),'mae_ms_per_image':float(np.abs(error).mean()),
            'rmse_ms_per_image':float(np.sqrt(np.mean(error**2))),
            'mape_percent':float(np.mean(np.abs(error)/y)*100),
            'mean_signed_error_ms_per_image':float(error.mean()),
            'mean_signed_percentage_error':float(np.mean(error/y)*100),
            'r2':float(1-np.sum(error**2)/denom) if denom>0 else None}


def audit(root=pi.ROOT):
    root=Path(root).resolve();packet=pi.read(root/transfer.DIRECTORY/'manifest.json')
    transfer.transfer('verify',root)
    view=PiReader(root,packet['original_root'])
    saved_target=pi.read(root/pi.BINDING)
    # Compare saved native identity to its historical reference; do not query
    # or bind this laptop as a Pi target.
    original.validate_target(pi.plans(root)['main'],saved_target['environment'],root)
    stages={};grouped={};admissions=[];measured_temperatures=[];estimate_count=0;ids=set()
    repair=provenance(root)
    for stage,count in (('readiness',18),('main',54)):
        folder=root/pi.RESULTS/stage
        proof=pi.read(folder/'audit-v2-provenance.json')
        pi.require(all(proof[k]==v for k,v in repair.items()),'Original Pi audit repair provenance changed')
        pi.require(proof['stage']==stage and pi.digest(root/proof['audit_output'])==proof['audit_output_sha256'],'Pi audit output hash changed')
        rows=bind(pi.audit_stage,read=view.read)(stage,root)
        pi.require(len(rows)==count,'Incomplete re-audited Pi stage')
        summary=pi.read(folder/'summary.json')
        for row,attempt in zip(rows,summary['attempts'],strict=True):
            pi.require(row['run_id'] not in ids,'Duplicate run ID across Pi stages');ids.add(row['run_id'])
            raw=pi.read(root/row['inference_json']);stats=raw['statistics'];batches=raw['batches']
            n=sum(len(b['sample_ids']) for b in batches);pi.require(n==300,'Actual denominator must be 300')
            energy_path=view.path(attempt['outcome']['energy_summary']);energy=pi.read(energy_path)
            window=pi.read(energy_path.parent/'window.json')
            close((window['window_end_ns']-window['window_start_ns'])/1e9,stats['wall_clock_measured_duration_s'],'Pi pipeline clock mismatch')
            forward=sum(b['forward_latency_ns'] for b in batches)/n/1e6
            pipeline=(window['window_end_ns']-window['window_start_ns'])/n/1e6
            close(forward,row['forward_ms_per_image'],'Pi forward raw sum mismatch');close(pipeline,row['pipeline_ms_per_image'],'Pi pipeline raw duration mismatch')
            config=energy['config'];admission=energy['cooldown_admission']['record']
            pi.require(admission['cooldown_threshold_c']==58 and admission['cooldown_threshold_met'] is True
                       and admission['timed_out'] is False,'Pi admission failure')
            if attempt['sequence_index']!=1:
                pi.require(admission['cooldown_duration_actual_s']>=10,'Pi minimum cooldown violated')
            temp=energy['thermal_boundaries']['post_settling_telemetry']['snapshot']['cpu_temperature_c']
            pi.require(temp is not None and temp<=58,'Pi post-settling temperature violates 58 C')
            admissions.append(temp)
            measured_temperatures.extend(t['snapshot']['cpu_temperature_c'] for t in raw['telemetry']
                                         if t['snapshot']['cpu_temperature_c'] is not None)
            observer=pi.read(energy_path.parent/'observer.json');energy_plan=pi.read(energy_path.parent/'plan.json')
            source={'run_id':raw['run_id'],'status':'completed','version':energy_plan['lock']['version'],
                    'binary_sha256':energy_plan['lock']['binary_sha256'],'raw_csv_sha256':observer['raw_files']['raw.csv']['sha256'],
                    'model_id':energy_plan['lock']['model_id'],'timezone':'UTC'}
            estimate=adapt_estimate(energy_path.parent/'observer/raw.csv',run=window,observer=source,
                     policy=EstimationPolicy(config['max_sample_gap_s'],config['allow_approximate_alignment'],config['timing_mode']),
                     timing=TimingQualification(None,None),max_clock_disagreement_s=config['max_clock_disagreement_s'])
            recorded=pi.read(view.path(energy['files']['estimate_json']))
            pi.require(estimate==recorded and estimate['metrics']==energy['metrics'],'PowerJoular replay differs')
            with view.path(attempt['outcome']['inference_csv']).open(newline='') as f:flat=list(csv.DictReader(f))
            pi.require(len(flat)==1 and flat[0]['run_id']==raw['run_id'],'Pi CSV identity mismatch')
            for key,value in stats.items():close(float(flat[0][key]),value,'Pi raw CSV statistics mismatch: '+key)
            estimate_count+=1
            if stage=='main':
                grouped.setdefault((row['model'],row['batch_size']),[]).append({**row,
                    'forward_ms_per_image':forward,'pipeline_ms_per_image':pipeline})
        stages[stage]={'completed_count':count,'reaudited_rows':rows}
    pi.validate_receipt(root)
    evaluation_path=root/pi.RESULTS/'main/evaluation.json';saved=pi.read(evaluation_path)
    pi.require(stages['main']['reaudited_rows']==saved['runs'],'Transferred Pi run table differs from re-audit')
    forecasts=pi.read(root/pi.PREDICTIONS/'predictions.json')['rows']
    pi.require(all(all(f[k] is None for k in ('actual_ms_per_image','actual_ms_per_batch','actual_energy_j','actual_run_ids')) for f in forecasts),'Original forecast actual fields changed')
    forecasts=[f for f in forecasts if f['dataset']=='pi'];pi.require(len(forecasts)==108,'Pi forecast grid incomplete')
    means=[]
    for (model,batch),runs in grouped.items():
        pi.require(len(runs)==3 and {r['repeat_index'] for r in runs}=={1,2,3},'Incomplete Pi repeats')
        row={'model':model,'batch_size':batch,'repeat_count':3,'run_ids':[r['run_id'] for r in runs]}
        for target in ('forward_ms_per_image','pipeline_ms_per_image'):
            values=np.array([r[target] for r in runs]);row[target]=float(values.mean())
            row[target+'_sample_sd']=float(values.std(ddof=1));row[target+'_cv_percent']=float(values.std(ddof=1)/values.mean()*100)
        means.append(row)
    comparisons=[]
    for f in forecasts:
        rows=grouped[(f['model'],f['batch_size'])];actual=float(np.mean([r[f['target']] for r in rows]))
        recorded=next(c for c in saved['comparisons'] if c['prediction_id']==f['prediction_id'])
        pi.require({k:recorded[k] for k in f}==f,'Forecast fields changed in received comparison')
        close(recorded['observed_ms_per_image'],actual,'Observed Pi comparison mismatch')
        pi.require(recorded['observed_run_ids']==[r['run_id'] for r in rows],'Comparison run IDs differ')
        comparisons.append({**f,'observed_ms_per_image':actual,'observed_run_ids':recorded['observed_run_ids'],
                            'absolute_percentage_error':abs(f['predicted_ms_per_image']-actual)/actual*100})
    scores=[]
    for score in saved['scores']:
        cells=[c for c in comparisons if c['target']==score['target'] and c['variant']==score['variant']]
        recomputed=recompute_metrics([c['observed_ms_per_image'] for c in cells],[c['predicted_ms_per_image'] for c in cells])
        for key,value in recomputed.items():close(value,score[key],'Independent Pi metric mismatch: '+key)
        scores.append({**score,'independently_verified':True})
    transfer.transfer('verify',root)  # all 1,309 source bytes still match
    return {'status':'verified_received_pi_prospective_evidence','original_root':packet['original_root'],
            'stages':stages,'condition_means':means,'comparisons':comparisons,'scores':scores,
            'packet_manifest_sha256':pi.digest(root/transfer.DIRECTORY/'manifest.json'),
            'forecast_seal_sha256':pi.PREDICTION_SEAL,'original_evaluation_sha256':pi.digest(evaluation_path),
            'source_rows_replayed':estimate_count,'independent_metric_checks':len(scores)*7,
            'post_settling_admission_temperature_range_c':[min(admissions),max(admissions)],
            'recorded_boundary_temperature_range_c':[min(measured_temperatures),max(measured_temperatures)],
            'raw_bytes_modified':False,'hardware_workloads_launched':False,'refit_performed':False,
            'source_hashes':{str(p.relative_to(root)):pi.digest(p) for p in [Path(__file__).resolve(),root/'scripts/audit_pi_v6_v2.py',
                             root/'scripts/pi_v6_prospective.py',root/'scripts/pi_v6_results_transfer.py']}}


def cli():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args();folder=(pi.ROOT/args.output).resolve()
    pi.require(folder.is_relative_to(pi.ROOT/'artifacts/analysis') and not folder.exists(),'Use a new analysis folder')
    value=audit();folder.mkdir(parents=True,exist_ok=False);pi.save(folder/'verification.json',value)
    print(json.dumps({'status':value['status'],'output':str(folder),'scores':value['scores']},indent=2))


if __name__=='__main__':cli()
