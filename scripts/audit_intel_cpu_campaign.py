"""Offline 180-run audit and source-qualified Pi/Intel timing comparison."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def close(a, b):
    require(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-9), f'Numerical mismatch: {a} / {b}')


def describe(values):
    mean, sd = statistics.mean(values), statistics.stdev(values)
    return {'values':values,'mean':mean,'sample_stddev':sd,'cv_percent':100*sd/mean}


def audit(folder, root=ROOT):
    folder = folder.resolve()
    summary_path = folder/'summary.json'
    summary = json.loads(summary_path.read_text())
    plan = json.loads((folder/'plan.json').read_text())
    registration = Path(summary['registration_plan'])
    seal = json.loads(registration.with_name('seal.json').read_text())
    require(sha(registration)==seal['plan_sha256']==summary['plan_sha256'],'Registration hash mismatch')
    require(json.loads(registration.read_text())==plan,'Campaign plan differs from registration')
    claim = json.loads(registration.with_name('claim.json').read_text())
    require(Path(claim['output_directory']).resolve()==folder and claim['plan_sha256']==summary['plan_sha256'],
            'Acquisition claim mismatch')
    require(summary['status']=='completed' and summary['completed_count']==180
            and summary['failed_count']==summary['not_attempted_count']==0,'Incomplete campaign')
    require(summary['schedule']==plan['schedule'] and len(summary['attempts'])==180,'Schedule mismatch')
    require(summary['thermal_admission'] is False and summary['cooldown_seconds']==0,'Unexpected thermal policy')
    for name, checksum in plan['input_hashes'].items():
        require(sha(registration.parent/'inputs'/name)==checksum,'Changed source snapshot: '+name)

    pi_path = root/'docs/analysis/pi5-reusable-dataset-20261014/dataset.json'
    pi_manifest_path = pi_path.with_name('manifest.json')
    pi_manifest = json.loads(pi_manifest_path.read_text())
    require(sha(pi_path)==pi_manifest['output_hashes'][str(pi_path.relative_to(root))], 'Pi table hash mismatch')
    pi = json.loads(pi_path.read_text())
    pi_conditions = {(r['model'],r['batch_size']):r for r in pi['conditions']}
    pi_runs = defaultdict(list)
    for row in pi['runs']:
        pi_runs[(row['model'],row['batch_size'])].append(row)
    require(len(pi_conditions)==60 and len(pi['runs'])==180,'Pi coverage mismatch')
    for key, rows in pi_runs.items():
        for target in ('pipeline_ms_per_image','amortized_forward_ms_per_image'):
            close(statistics.mean(r[target] for r in rows),pi_conditions[key][target])

    evidence = {str(p.relative_to(root)):sha(p) for p in
                (summary_path,folder/'plan.json',registration,registration.with_name('seal.json'),pi_path,pi_manifest_path)}
    cp_hashes = {model:sha(root/row['path']) for model,row in plan['checkpoints'].items()}
    for model, row in plan['checkpoints'].items():
        require(cp_hashes[model]==row['sha256'],'Checkpoint changed: '+model)
    runs, groups, pids, ids = [], defaultdict(list), [], []
    runtime_differences, power_states = Counter(), Counter()
    previous_end = None
    forward_count = image_count = 0
    for attempt, entry in zip(summary['attempts'],plan['schedule'],strict=True):
        require(attempt['status']=='completed' and all(attempt[k]==v for k,v in entry.items()), 'Attempt order differs')
        directory = folder/f"attempt_{entry['sequence_index']:03d}"
        job = json.loads((directory/'job.json').read_text())
        outcome = json.loads((directory/'outcome.json').read_text())
        worker_claim = json.loads((directory/'worker_claim.json').read_text())
        require(job['plan']==plan and job['entry']==entry and job['plan_sha256']==seal['plan_sha256'],'Job differs')
        require(worker_claim['entry']==entry and worker_claim['plan_sha256']==seal['plan_sha256'],'Worker claim differs')
        require(outcome==attempt['outcome'] and outcome['entry']==entry,'Outcome differs')
        require(outcome['input_hashes']==plan['input_hashes'],'Worker sources differ')
        raw_path = Path(outcome['inference_json'])
        raw = json.loads(raw_path.read_text())
        require(raw['status']=='completed' and raw['run_id']==outcome['run_id'],'Run link differs')
        require(raw['statistics']==outcome['statistics'],'Statistics link differs')
        runtime, stats, data, energy = raw['runtime_metadata'],raw['statistics'],raw['dataset'],outcome['energy']
        batch, key = entry['batch_size'],(entry['model'],entry['batch_size'])
        require(runtime['config']=={'batch_size':batch,'warmup':40//batch,'iterations':300//batch,
            'threads':4,'device':'cpu','environment_label':plan['protocol_id']+'-on'},'Actual config differs')
        require(runtime['device']=='cpu' and runtime['dtype']=='float32' and runtime['autocast'] is False
                and runtime['torch_num_threads']==4,'Incorrect device/precision/threads')
        for package, runtime_key in (('torch','torch_version'),('torchvision','torchvision_version'),('Pillow','pillow_version')):
            require(runtime[runtime_key]==plan['environment']['packages'][package],'Runtime package differs')
        for syskey, envkey in (('kernel','kernel'),('architecture','architecture'),('cpu_model','cpu_model'),('python_version','python')):
            require(runtime['system'][syskey]==plan['environment'][envkey],'Runtime host differs')
        cp = plan['checkpoints'][entry['model']]['sha256']
        require(runtime['checkpoint_sha256']==outcome['checkpoint_sha256']==cp==pi_conditions[key]['checkpoint_sha256'],
                'Pi/Intel checkpoint identity mismatch')
        reference = pi_runs[key][0]
        for old in pi_runs[key]:
            require(old['warmup_images']==40 and old['measured_images']==300 and old['torch_num_threads']==4,'Pi work differs')
            require(old['dataset_json']['panel_sample_ids']==data['panel_sample_ids'],'Pi ordered panel differs')
            for name in ('manifest_sha256','assignment_sha256','split_sha256'):
                require(old['dataset_json'][name]==data[name],'Pi dataset binding differs')
            require(old['preprocessing_json']==raw['preprocessing'],'Pi preprocessing differs')
        old_runtime = reference['runtime_metadata_json']
        for name in ('torch_num_interop_threads','cudnn_allow_tf32','cuda_matmul_allow_tf32'):
            if old_runtime[name]!=runtime[name]:
                runtime_differences[(name,str(old_runtime[name]),str(runtime[name]))]+=1
        actual = [sample for b in raw['batches'] for sample in b['sample_ids']]
        require(actual==data['panel_sample_ids']*3 and len(actual)==300 and len(set(actual))==100,'Ordered workload differs')
        require(data['completed_panel_cycles']==3 and stats['measured_images']==300,'Panel counts differ')
        require(len(raw['batches'])==stats['measured_batches']==300//batch,'Forward count differs')
        require(all(b['batch_size_actual']==batch and len(b['sample_ids'])==batch for b in raw['batches']),'Partial batch differs')
        durations = [b['forward_latency_ns'] for b in raw['batches']]
        require(all(v>0 for v in durations),'Nonpositive forward duration')
        close(sum(durations)/1e9,stats['summed_inference_duration_s'])
        close(statistics.mean(durations)/1e6,stats['mean_latency_ms'])
        close(sum(b['preparation_ns'] for b in raw['batches'])/1e9,stats['preparation_duration_s'])
        close(sum(b['transfer_ns'] for b in raw['batches'])/1e9,stats['transfer_duration_s'])
        close(300/stats['wall_clock_measured_duration_s'],stats['pipeline_images_per_s'])
        anchors = outcome['pipeline_anchors_ns']
        close((anchors[1]-anchors[0])/1e9,stats['wall_clock_measured_duration_s'])
        if previous_end is not None:
            require(previous_end<anchors[0],'Measured workers overlap')
        previous_end = anchors[1]
        a,b = energy['start'],energy['end']
        require(energy['source_kind']=='hardware_reported_counter' and energy['domain']=='package-0','Energy domain differs')
        require(a['domain']==b['domain']=='package-0' and a['max_energy_range_uj']==b['max_energy_range_uj'],'Counter identity differs')
        require(0<=a['energy_uj']<b['energy_uj']<a['max_energy_range_uj'],'Nonadvancing/decreasing counter')
        require(a['read_before_ns']<=a['read_after_ns']<=anchors[0]<anchors[1]<=b['read_before_ns']<=b['read_after_ns'],
                'Counter timing does not bracket pipeline')
        close((b['energy_uj']-a['energy_uj'])/1e6,energy['energy_j'])
        close(energy['energy_j']/300,energy['energy_j_per_processed_image'])
        close(((anchors[0]-a['read_before_ns'])+(b['read_after_ns']-anchors[1]))/1e9,energy['boundary_gap_upper_bound_s'])
        calls = outcome['endpoint_call_envelopes_ns']
        require(len(calls)==2 and calls[0]['after_ns']<=anchors[0] and anchors[1]<=calls[1]['before_ns'],
                'Counter calls inside timed loop')
        require(all(c['counter_read_requested'] for c in calls),'Missing requested counter')
        temperature = [r['snapshot']['cpu_temperature_c'] for r in raw['telemetry']]
        require(temperature==outcome['temperatures_c'] and len(temperature)==3,'Temperature links differ')
        for context in (outcome['power_context_before'],outcome['power_context_after']):
            ac = next((r.get('online') for r in context if r['device']=='AC0'),None)
            battery = next((r for r in context if r['device']=='BAT0'),{})
            power_states[(str(ac),str(battery.get('status')),str(battery.get('capacity')))]+=1
        with Path(outcome['inference_csv']).open(newline='') as stream:
            exported = list(csv.DictReader(stream))
        require(len(exported)==1 and exported[0]['run_id']==raw['run_id'],'CSV link differs')
        for name,value in stats.items():
            close(float(exported[0][name]),value)
        row = {**entry,'run_id':raw['run_id'],'worker_pid':outcome['worker_pid'],
            'pipeline_ms_per_image':stats['wall_clock_measured_duration_s']*1000/300,
            'forward_ms_per_image':stats['summed_inference_duration_s']*1000/300,
            'package_counter_j_per_image':energy['energy_j']/300,'package_counter_total_j':energy['energy_j'],
            'counter_boundary_gap_s':energy['boundary_gap_upper_bound_s'],
            'temperature_start_c':temperature[0],'temperature_after_warmup_c':temperature[1],'temperature_end_c':temperature[2]}
        runs.append(row)
        groups[key].append(row)
        pids.append(outcome['worker_pid'])
        ids.append(raw['run_id'])
        image_count+=len(actual)
        forward_count+=len(durations)
        for path in (directory/'job.json',directory/'worker_claim.json',directory/'outcome.json',raw_path,Path(outcome['inference_csv'])):
            evidence[str(path.relative_to(root))]=sha(path)
    require(len(set(ids))==180 and len(groups)==60,'Run/condition coverage differs')

    conditions = []
    for (model,batch), rows in groups.items():
        require(len(rows)==3 and {r['round'] for r in rows}=={1,2,3},'Repeat coverage differs')
        stored = summary['conditions'][f'{model}/batch-{batch}']
        require(stored['completed_repeats']==3 and stored['run_ids']==[r['run_id'] for r in rows],'Condition links differ')
        output = {'condition_id':f'{model}:batch={batch}','model':model,'batch_size':batch,'repeat_count':3}
        for metric in ('pipeline_ms_per_image','forward_ms_per_image','package_counter_j_per_image','package_counter_total_j'):
            result = describe([r[metric] for r in rows])
            require(result['values']==stored[metric]['values'],'Condition repeat values differ')
            for stat in ('mean','sample_stddev','cv_percent'):
                close(result[stat],stored[metric][stat])
                output[metric+'_'+stat]=result[stat]
        old = pi_conditions[(model,batch)]
        output.update(pi_pipeline_ms_per_image=old['pipeline_ms_per_image'],
            pi_forward_ms_per_image=old['amortized_forward_ms_per_image'],
            pi_pipeline_cv_percent=old['pipeline_ms_per_image_cv_percent'],
            pi_conditional_estimated_j_per_image=old['conditional_estimated_energy_j_per_image'],
            energy_source_equivalence=False,
            pipeline_speed_ratio_pi_over_intel=old['pipeline_ms_per_image']/output['pipeline_ms_per_image_mean'],
            forward_speed_ratio_pi_over_intel=old['amortized_forward_ms_per_image']/output['forward_ms_per_image_mean'])
        conditions.append(output)
    speeds=[r['pipeline_speed_ratio_pi_over_intel'] for r in conditions]
    temperatures=[r[k] for r in runs for k in ('temperature_start_c','temperature_after_warmup_c','temperature_end_c') if r[k] is not None]
    proof = {'schema_version':'1.0','status':'verified_saved_acquisition',
        'counts':{'models':20,'conditions':60,'runs':180,'processed_images':image_count,
            'forward_calls':forward_count,'distinct_worker_pids':len(set(pids)),
            'source_snapshot_files_verified':len(plan['input_hashes'])},
        'all_runs_and_repeats_retained':True,'no_new_acquisition_or_fitting':True,
        'source_and_raw_sha256':evidence,'pipeline_speed_ratio_pi_over_intel':{
            'minimum':min(speeds),'median_of_60_ratios':statistics.median(speeds),'maximum':max(speeds),
            'intel_faster_condition_count':sum(v>1 for v in speeds)},
        'pipeline_cv_percent_range':[min(r['pipeline_ms_per_image_cv_percent'] for r in conditions),max(r['pipeline_ms_per_image_cv_percent'] for r in conditions)],
        'package_energy_cv_percent_range':[min(r['package_counter_j_per_image_cv_percent'] for r in conditions),max(r['package_counter_j_per_image_cv_percent'] for r in conditions)],
        'package_temperature_observation_range_c':[min(temperatures),max(temperatures)],
        'missing_temperature_observations':540-len(temperatures),
        'max_counter_boundary_gap_s':max(r['counter_boundary_gap_s'] for r in runs),
        'power_context_counts':[{'ac_online':k[0],'battery_status':k[1],'capacity_percent':k[2],'boundary_count':v} for k,v in power_states.items()],
        'recorded_runtime_differences':[{'field':k[0],'pi':k[1],'intel':k[2],'intel_runs':v} for k,v in runtime_differences.items()],
        'qualifications':['Same checkpoint/image/preprocessing/equal work is verified; this is not isolation of hardware effects.',
            'Pi and Intel differ in architecture/kernel, thermal policy, execution history and inter-op threads.',
            'Energy source domains differ: no physical energy ratio, savings or Pi/Intel label pooling.',
            'No fresh accuracy evaluation or frozen-predictor update is performed.',
            'Counter continuity and physical calibration uncertainty remain.']}
    return proof,runs,conditions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    proof,runs,conditions=audit(args.folder)
    output=args.output or ROOT/'artifacts/analysis'/('intel-cpu-review-'+uuid4().hex)
    output.mkdir(parents=True,exist_ok=False)
    for name,records in (('runs.csv',runs),('conditions.csv',conditions)):
        with (output/name).open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    with (output/'verification.json').open('x') as stream:
        json.dump(proof,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps({'output_directory':str(output),**{k:v for k,v in proof.items() if k!='source_and_raw_sha256'}},indent=2))


if __name__=='__main__':
    main()
