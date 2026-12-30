"""File-only audit/scoring of the six-CNN GPU large test; never fit or acquire."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import mean, stdev

import prospective_v6_main_v2 as entrypoint
from energy_benchmark.benchmark import prospective_v6_campaign as campaign
from energy_benchmark.models.prospective_v6 import ROOT, PREDICTIONS, PREDICTION_SEAL, digest, read, require
from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint, account_gpu_energy
import prospective_v6_progress_v1 as progress

OUTPUT = Path('artifacts/analysis/v6-gpu-large-prospective-evaluation-v1-20261104')
TARGETS = ('forward_ms_per_image', 'pipeline_ms_per_image')


def validate_gpu_identity(metadata,outcome,bound_identity):
    require(metadata['device_name']==bound_identity['name'] and outcome['gpu_identity']==bound_identity,
            'GPU name/UUID/driver mismatch')
    require(metadata['cuda_matmul_allow_tf32'] is False and metadata['cudnn_allow_tf32'] is False
            and metadata['cudnn_benchmark'] is False and metadata['cudnn_deterministic'] is False,
            'GPU FP32 policy mismatch')


def close(a, b, label):
    require(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10), label)


def metrics(actual, predicted):
    require(len(actual) == len(predicted) and len(actual) > 0, 'Metrics need paired observations')
    require(all(math.isfinite(x) and x > 0 for x in actual+predicted), 'Nonpositive/nonfinite score data')
    errors = [p-a for a,p in zip(actual,predicted)]
    sse = sum(e*e for e in errors); sst = sum((a-mean(actual))**2 for a in actual)
    return {'n_conditions': len(actual), 'mae_ms_per_image': mean(abs(e) for e in errors),
            'rmse_ms_per_image': math.sqrt(sse/len(actual)),
            'mape_percent': mean(abs(e)/a*100 for e,a in zip(errors,actual)),
            'mean_signed_error_ms_per_image': mean(errors),
            'mean_signed_percentage_error': mean(e/a*100 for e,a in zip(errors,actual)),
            'r2': 1-sse/sst if sst else None}


def group_runs(runs):
    grouped = {}
    for r in runs:
        grouped.setdefault((r['model'], r['batch_size']), []).append(r)
    require(len(grouped) == 24, 'Need all 24 model/batch conditions')
    result = []
    for (model, batch), rows in grouped.items():
        require(len(rows) == 3 and {r['repeat_index'] for r in rows} == {1,2,3}, 'Need three unique repeats')
        row = {'model': model, 'batch_size': batch, 'repeat_count': 3,
               'run_ids': [r['run_id'] for r in rows], 'checkpoint_sha256': rows[0]['checkpoint_sha256']}
        for target in TARGETS:
            values = [r[target] for r in rows]
            row[target] = mean(values)
            row[target+'_sample_sd'] = stdev(values)
            row[target+'_cv_percent'] = stdev(values)/mean(values)*100
        row['device_energy_j_per_image'] = mean(r['device_energy_j_per_image'] for r in rows)
        result.append(row)
    return result


def score(conditions, forecasts):
    require(len({(r['model'], r['batch_size'], r['target'], r['variant']) for r in forecasts}) == len(forecasts),
            'Duplicate forecast identity')
    joined = []
    for f in forecasts:
        matches = [c for c in conditions if (c['model'],c['batch_size']) == (f['model'],f['batch_size'])]
        require(len(matches) == 1, 'Forecast/actual join incomplete')
        c = matches[0]; actual = c[f['target']]; predicted = f['predicted_ms_per_image']
        require(f['checkpoint_sha256'] == c['checkpoint_sha256'], 'Forecast checkpoint mismatch')
        joined.append({'prediction_id': f['prediction_id'], 'model': f['model'], 'batch_size': f['batch_size'],
                       'target': f['target'], 'variant': f['variant'], 'is_primary': f['is_primary'],
                       'predicted_ms_per_image': predicted, 'actual_ms_per_image': actual,
                       'signed_error_ms_per_image': predicted-actual,
                       'absolute_percentage_error': abs(predicted-actual)/actual*100,
                       'run_ids': c['run_ids'], 'range_violations': f['range_violations']})
    scores = []
    for target in TARGETS:
        for variant in dict.fromkeys(r['variant'] for r in joined):
            rows = [r for r in joined if r['target'] == target and r['variant'] == variant]
            require(len(rows) == 24, 'Missing fixed forecast cells')
            require(len({r['is_primary'] for r in rows}) == 1, 'Primary route varies within task')
            scores.append({'target': target, 'variant': variant, 'is_primary': rows[0]['is_primary'],
                           **metrics([r['actual_ms_per_image'] for r in rows], [r['predicted_ms_per_image'] for r in rows])})
    return joined, scores


def audit(root=ROOT):
    root = Path(root).resolve(); plan = entrypoint.check(root, 'gpu_large')
    progress.check(root)
    folder = root/plan['result_directory']; summary = read(folder/'summary.json')
    require(summary['dataset'] == 'gpu_large' and summary['status'] == 'completed', 'Incomplete GPU large campaign')
    require([summary[k] for k in ('completed_count','failed_count','not_attempted_count')] == [72,0,0], 'Incomplete campaign counts')
    require(summary['forecast_seal_sha256'] == PREDICTION_SEAL, 'Summary forecast seal mismatch')
    progress_record=read(folder/'terminal-progress.json')
    require(progress_record['version']==progress.VERSION and progress_record['progress_registration_seal_sha256']==digest(root/progress.REGISTRATION/'seal.json')
            and progress_record['worker_module']==entrypoint.MODULE and progress_record['outside_measured_interval'] is True, 'Progress wrapper linkage differs')
    base = root/campaign.REGISTRATION; claim_path = base/'claims/gpu_large.json'; claim = read(claim_path)
    binding_path = base/'target_bindings/gpu_large.json'; bound = read(binding_path)
    require(claim['plan_sha256'] == digest(base/'plans/gpu_large.json') and claim['target_binding_sha256'] == digest(binding_path), 'Parent claim linkage mismatch')
    require(claim['dataset'] == 'gpu_large' and claim['output_directory'] == plan['result_directory'] and claim['forecast_seal_sha256'] == PREDICTION_SEAL,
            'Parent claim dataset/output/forecast mismatch')
    require(claim['applications_closed_acknowledged'] is True, 'Missing owner acknowledgement')
    receipt_path = root/claim['readiness_receipt']; require(digest(receipt_path) == claim['readiness_sha256'], 'Readiness changed after claim')
    campaign.validate_readiness(plan, read(receipt_path), binding_path, root)
    forecast_seal = read(root/PREDICTIONS/'seal.json')
    sealed_at = datetime.fromisoformat(forecast_seal['sealed_at_utc'])
    claimed_at = datetime.fromisoformat(claim['claimed_at_utc'])
    require(sealed_at < claimed_at, 'Forecast seal does not precede launch')
    manifest = read(root/plan['runtime']['manifest'])
    panel = sorted((r for r in manifest['samples'] if r['split'] == 'test'), key=lambda x:x['split_position'])[:128]
    expected_panel = [r['sample_id'] for r in panel]
    all_forecasts = read(root/PREDICTIONS/'predictions.json')['rows']
    require(all(all(f[k] is None for k in ('actual_ms_per_image','actual_ms_per_batch','actual_energy_j','actual_run_ids')) for f in all_forecasts),
            'Frozen forecast actual fields must remain null')
    forecasts = [f for f in all_forecasts if f['dataset'] == 'gpu_large']
    require(len(forecasts) == 96, 'Incomplete fixed GPU large forecast matrix')
    require(len(summary['attempts']) == len(plan['schedule']) == 72, 'Schedule length mismatch')
    runs=[]; run_ids=set(); temperatures=[]; missing_temperatures=0
    for row, entry in zip(summary['attempts'], plan['schedule'], strict=True):
        require(row['status'] == 'completed' and all(row[k] == v for k,v in entry.items()), 'Schedule/order mismatch')
        directory = folder/f"attempt_{entry['sequence_index']:03d}"
        outcome = read(directory/'outcome.json'); require(row['outcome'] == outcome and outcome['entry'] == entry, 'Outcome/summary mismatch')
        require(outcome['status'] == 'completed' and outcome['plan_sha256'] == claim['plan_sha256'] and outcome['forecast_seal_sha256'] == PREDICTION_SEAL,
                'Outcome seal/status mismatch')
        job = read(directory/'job.json'); worker = read(directory/'worker_claim.json')
        require(job == {'dataset':'gpu_large','entry':entry,'claim_sha256':digest(claim_path),'target_binding_sha256':digest(binding_path)}, 'Worker job linkage mismatch')
        require(worker['entry'] == entry and worker['plan_sha256'] == claim['plan_sha256'], 'Worker claim mismatch')
        env = read(directory/'environment.json')
        require(env['outside_measured_interval'] is True and env['environment'] == bound['environment'] and env['forecast_seal_sha256'] == PREDICTION_SEAL
                and env['target_binding_sha256'] == digest(binding_path), 'Worker environment drift')
        adapter = read(directory/'input-adapter-registration.json')
        require(adapter == {'version':entrypoint.VERSION, 'adapter_registration_seal_sha256':digest(root/entrypoint.REGISTRATION/'seal.json'),
                            'forecast_seal_sha256':PREDICTION_SEAL, 'base_registration_seal_sha256':digest(base/'seal.json'),
                            'outside_measured_interval':True}, 'Adapter seal mismatch')
        jp, cp = (Path(outcome[k]).resolve() for k in ('inference_json','inference_csv'))
        require(jp.parent == directory and cp == jp.with_suffix('.csv'), 'Inference paths outside worker')
        raw = read(jp); campaign.validate_result(plan, entry, raw)
        require(raw['statistics'] == outcome['statistics'] and raw['run_id'] == outcome['run_id'], 'Raw/outcome mismatch')
        require(raw['run_id'] not in run_ids, 'Duplicate run ID'); run_ids.add(raw['run_id'])
        require(datetime.fromisoformat(raw['started_at_utc']) >= claimed_at, 'Inference predates claim')
        meta=raw['runtime_metadata']; cfg=meta['config']; stats=raw['statistics']; batches=raw['batches']
        require(meta['device']=='cuda' and meta['dtype']=='float32' and meta['autocast'] is False, 'Precision/backend mismatch')
        validate_gpu_identity(meta,outcome,bound['environment']['gpu_identity'])
        require(cfg['threads']==meta['torch_num_threads']==4 and cfg['batch_size']==entry['batch_size'] and cfg['device']=='cuda'
                and cfg['warmup']==entry['warmup'] and cfg['iterations']==entry['iterations'], 'Runtime configuration mismatch')
        require(raw['dataset']['panel_sample_ids']==expected_panel and raw['dataset']['manifest_sha256']==digest(root/plan['runtime']['manifest']),
                'Bound image panel mismatch')
        require(len(batches)==entry['iterations'] and [b['iteration'] for b in batches]==list(range(1,len(batches)+1)), 'Batch count/order mismatch')
        start,end=outcome['pipeline_anchors_ns']; wall=(end-start)/1e9
        summed=sum(b['forward_latency_ns'] for b in batches)/1e9
        close(wall, stats['wall_clock_measured_duration_s'], 'Pipeline anchor duration mismatch')
        close(summed, stats['summed_inference_duration_s'], 'Raw batch forward duration mismatch')
        close(wall-summed,stats['overhead_duration_s'],'Overhead mismatch')
        for field, value in [('preparation_duration_s',sum(b['preparation_ns'] for b in batches)/1e9),
                             ('transfer_duration_s',sum(b['transfer_ns'] for b in batches)/1e9),
                             ('pipeline_images_per_s',12288/wall),('forward_images_per_s',12288/summed),
                             ('mean_latency_ms',summed*1000/len(batches))]:
            close(value,stats[field],field+' mismatch')
        with cp.open(newline='') as f: csv_rows=list(csv.DictReader(f))
        require(len(csv_rows)==1, 'CSV must contain one matching run')
        expected={'schema_version':raw['schema_version'],'result_type':raw['result_type'],'run_id':raw['run_id'],
                  'started_at_utc':raw['started_at_utc'],'model_name':meta['model_name'],'device':meta['device'],'dtype':meta['dtype'],
                  'checkpoint_sha256':meta['checkpoint_sha256'],'manifest_sha256':raw['dataset']['manifest_sha256'],**cfg,**stats}
        require(set(csv_rows[0])==set(expected), 'CSV schema mismatch')
        for k,v in expected.items():
            if type(v) in (int,float): close(float(csv_rows[0][k]), v, 'CSV value mismatch: '+k)
            else: require(csv_rows[0][k]==str(v), 'CSV text mismatch: '+k)
        boundary=read(directory/'instrument-boundaries.json')
        require(boundary['pipeline_anchors_ns']==[start,end] and boundary['energy_error'] is None, 'Instrument anchor/error mismatch')
        require(all(boundary[k]['device_uuid']==bound['environment']['gpu_identity']['uuid'] and
                    boundary[k]['driver_version']==bound['environment']['gpu_identity']['driver'] for k in ('start','end')), 'Counter target identity mismatch')
        recomputed=account_gpu_energy(GpuCounterEndpoint(**boundary['start']),GpuCounterEndpoint(**boundary['end']),start,end,12288)
        require(recomputed==outcome['energy'] and recomputed['energy_j']>0, 'Energy endpoint recomputation failed')
        require(boundary['endpoint_call_envelopes_ns']==outcome['endpoint_call_envelopes_ns'] and boundary['temperature_boundaries']==outcome['temperature_boundaries'],
                'Instrument/outcome mismatch')
        require(len(outcome['temperature_boundaries'])==len(raw['telemetry'])==3, 'Temperature boundary count mismatch')
        for t in outcome['temperature_boundaries']:
            temp=t['gpu_temperature_c']
            if temp is None: missing_temperatures+=1
            else: temperatures.append(temp)
        runs.append({'sequence_index':entry['sequence_index'],'model':entry['model'],'batch_size':entry['batch_size'],
                     'repeat_index':entry['repeat_index'],'checkpoint_sha256':entry['checkpoint_sha256'],'run_id':raw['run_id'],
                     'inference_json':str(jp.relative_to(root)),'processed_images':12288,
                     'forward_ms_per_image':summed*1000/12288,'pipeline_ms_per_image':wall*1000/12288,
                     'device_energy_j_per_image':recomputed['energy_j_per_processed_image']})
    conditions=group_runs(runs); joined,scores=score(conditions,forecasts)
    return {'status':'verified_72_run_gpu_large_prospective_test','runs':runs,'condition_means':conditions,
            'comparisons':joined,'scores':scores,'forecast_seal_sha256':PREDICTION_SEAL,
            'temperature_boundary_range_c':[min(temperatures),max(temperatures)],'missing_temperature_boundaries':missing_temperatures,
            'measured_image_occurrences':sum(r['processed_images'] for r in runs),
            'no_refit_or_selection':True,'forecast_fields_unchanged_null':True,
            'chronology':{'sealed_at_utc':forecast_seal['sealed_at_utc'],'claimed_at_utc':claim['claimed_at_utc']},
            'qualification':'24 condition means from six new architectures; three repeats are not 72 independent architectures',
            'raw_files':{str(p.relative_to(root)):digest(p) for p in sorted(folder.rglob('*')) if p.is_file()},
            'source_links':{str(p.relative_to(root)):digest(p) for p in [claim_path,binding_path,receipt_path,
                           base/'seal.json',root/entrypoint.REGISTRATION/'seal.json',root/PREDICTIONS/'seal.json',root/PREDICTIONS/'predictions.json',root/progress.REGISTRATION/'seal.json']}}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args(); output=(ROOT/args.output).resolve()
    require(output.is_relative_to(ROOT/'artifacts/analysis'), 'Keep audit under analysis')
    require(not output.exists(), 'Never overwrite an existing analysis')
    result=audit();output.mkdir(parents=True,exist_ok=False)
    campaign.save(output/'evaluation.json',result)
    print(json.dumps({'output':str(output),'status':result['status'],'scores':result['scores']},indent=2))


if __name__=='__main__':main()
