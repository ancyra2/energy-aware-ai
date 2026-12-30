"""Saved-file checks for fixed rounds and the complete separate DEV dataset."""
from datetime import datetime
from pathlib import Path
import csv
import math
import statistics as st
import importlib.util

spec = importlib.util.spec_from_file_location('small32_audit_experiment', Path(__file__).with_name('experiment.py'))
e = importlib.util.module_from_spec(spec); spec.loader.exec_module(e)
from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint, account_gpu_energy
from energy_benchmark.measurement.nvidia_interval import QUERIES

def positive(v):
    return type(v) in (int, float) and math.isfinite(v) and v > 0

def check_stage(summary, plan, claim_hash):
    e.require(summary['version'] == e.VERSION and summary['dataset'] == e.DATASET
              and summary['stage'] == plan['stage'] and summary['status'] == 'completed', 'Wrong/incomplete round')
    e.require([summary[k] for k in ('completed_count','failed_count','not_attempted_count')] == [96,0,0]
              and len(summary['attempts']) == len(plan['schedule']) == 96, 'All96 jobs required without exclusions')
    e.require(summary['claim_sha256'] == claim_hash, 'Summary claim differs')

def check_g(outcome, obs, inst, calls, helpers):
    """Same checks as the accepted G LONG audit, with denominator12000."""
    lo, hi = outcome['pipeline_anchors_ns']; energy = outcome['energy']; rows = obs['rows']
    e.require(obs['protocol'] == 'nvml-g-collector-v1' and obs['arm'] == 'G' and obs['completed']
              and obs['failure'] is None and obs['interval_energy_queries'] is False
              and obs['period_requested_s'] == .1 and obs['post_pipeline_tail_s'] == 1.2
              and obs['query_order'] == [q[0] for q in QUERIES], 'G lifecycle/query mask changed')
    e.require(inst['energy_error'] is None and inst['pipeline_anchors_ns'] == [lo, hi]
              and inst['start'] == energy['start'] and inst['end'] == energy['end'], 'Instrument boundaries differ')
    e.require(len(inst['endpoint_call_envelopes_ns']) == 2
              and len(inst['temperature_boundaries']) == 3, 'Expected two endpoints/three temperatures')
    reconstructed = account_gpu_energy(GpuCounterEndpoint(**energy['start']), GpuCounterEndpoint(**energy['end']), lo, hi, 12000)
    e.require(reconstructed == energy and positive(energy.get('energy_j')), 'Counter/window/denominator arithmetic differs')
    e.require(sum(c['api'] == 'nvmlDeviceGetTotalEnergyConsumption' for c in calls) == 2, 'Extra energy query')
    endpoints = [c for c in calls if c['role'] == 'main_endpoint']
    e.require([c['raw_value'] for c in endpoints] == [energy['start']['energy_mj'], energy['end']['energy_mj']], 'Endpoint API values differ')
    api = helpers.audit_calls(calls, rows, 'G', lo, hi)
    e.require(all(list(row['fields']) == [q[0] for q in QUERIES] for row in rows), 'Interval field order differs')
    expected = [(row['fields'][q[0]], q) for row in rows for q in QUERIES]
    interval = [c for c in calls if c['role'] == 'interval_observer']
    for call, (field, query) in zip(interval, expected, strict=True):
        e.require(call['raw_value'] == field['value'] and call['scalar_arguments'] == list(query[3])
                  and field['before_ns'] <= call['before_ns'] <= call['after_ns'] <= field['after_ns'], 'G API values/selectors/envelopes differ')
    power = helpers.power_integral(rows, lo, hi)
    e.require(positive(power.get('energy_j')), 'Missing/unbracketed nominal integral; retain raw and review')
    return api, power

def control_cohort(rows, references):
    """One control observation/cell/round; no within-cell CV inferred here."""
    controls = [r for r in rows if r['model'] in e.BRIDGE]
    e.require(len(controls) == 9 and {(r['model'],r['batch_size']) for r in controls}
              == {(m,b) for m in e.BRIDGE for b in (1,2,4)}, 'Nine distinct round controls required')
    refs = {(r['model'],r['batch_size']):r for r in references}
    comparisons = []
    for r in controls:
        ref = refs[r['model'],r['batch_size']]
        e.require(ref['repeats'] == 6 and positive(r['j_per_image']) and positive(r['pipeline_s']), 'Invalid control/reference')
        comparisons.append(dict(model=r['model'], batch_size=r['batch_size'],
                                energy_ratio=r['j_per_image']/ref['mean_j_per_image'],
                                pipeline_ratio=r['pipeline_s']/ref['mean_pipeline_s']))
    er = st.median(r['energy_ratio'] for r in comparisons)
    tr = st.median(r['pipeline_ratio'] for r in comparisons)
    flags = []
    if not 2/3 <= er <= 1.5:
        flags.append(dict(scope='round_control_cohort_energy', median_ratio=er))
    if not .9 <= tr <= 1.1:
        flags.append(dict(scope='round_control_cohort_time', median_ratio=tr))
    return dict(comparisons=comparisons, median_energy_ratio=er, median_pipeline_ratio=tr, review_flags=flags)

def audit_round(round_no):
    out = e.OUT/f'round{round_no}'; e.require(not out.exists(), 'Preserve exclusive audit output')
    plan = e.check(round_no); design = e.read(e.REG/'design.json')
    reg = e.REG/f'round{round_no}'; folder = e.RESULTS/f'round{round_no}'
    cp = reg/'claims/duration.json'; claim = e.read(cp); summary = e.read(folder/'summary.json')
    check_stage(summary, plan, e.sha(cp))
    e.require(claim['version'] == e.VERSION and claim['dataset'] == e.DATASET
              and claim['stage'] == plan['stage'] and claim['applications_closed'] is True, 'Wrong owner claim')
    e.require(claim['plan_sha256'] == e.sha(reg/'plan.json')
              and claim['registration_seal_sha256'] == e.sha(reg/'seal.json'), 'Claim registration drift')
    for key, path in e.prerequisite_paths(round_no).items():
        e.require(claim[key] == plan[key] == e.sha(path), 'Claim prerequisite drift')
    review = e.load('small32_G_api_helpers', e.ROOT/'research/v8-40cnn-local-review-v1-20261106/review_g_short_bridge.py')
    helpers = review.load_helpers()
    numeric = e.load('small32_numeric_helpers', e.ROOT/'research/v8-40cnn-local-review-v1-20261106/audit_intel_main.py')
    frozen = e.load('small32_frozen_result_validator', e.BASE/'runtime.py')
    binding = e.read(e.PREP/'bindings/g_short.json'); base = plan['expansion_acquisition_plan']
    manifest_path = e.ROOT/base['runtime']['manifest']; image_binding = e.read(e.ROOT/base['runtime']['binding'])
    previous = None; ids = set(); runs = []; apis = []
    for stored, entry in zip(summary['attempts'], plan['schedule'], strict=True):
        f = folder/f"attempt_{entry['sequence_index']:03d}"; outcome = e.read(f/'outcome.json')
        e.require(stored['status'] == 'completed' and all(stored[k] == v for k,v in entry.items())
                  and stored['outcome'] == outcome and outcome['entry'] == entry and outcome['status'] == 'completed', 'Ordered outcome differs')
        e.require(outcome['acquisition_version'] == e.VERSION and outcome['dataset_id'] == e.DATASET
                  and outcome['round'] == round_no and outcome['no_original_main_acceptance'] is True, 'Wrong new-dataset identity')
        e.require(e.read(f/'job.json') == dict(dataset=e.DATASET, stage=plan['stage'], entry=entry, claim_sha256=e.sha(cp)), 'Worker job differs')
        e.require(e.read(f/'worker-claim.json') == dict(entry=entry, claim_sha256=e.sha(cp), registration_seal_sha256=e.sha(reg/'seal.json')), 'Worker claim differs')
        e.require(e.read(f/'environment.json') == dict(outside_measured_interval=True, environment=binding['environment'], target_binding_sha256=plan['target_binding_sha256']), 'Bound environment differs')
        jp = Path(outcome['inference_json']).resolve(); csvp = Path(outcome['inference_csv']).resolve()
        e.require(jp.parent == f and csvp == jp.with_suffix('.csv'), 'Inference outside exclusive folder')
        raw = e.read(jp); frozen.validate_result(base, entry, raw)
        metadata = raw['runtime_metadata']; stats = raw['statistics']; batch = entry['batch_size']
        e.require(raw['run_id'] not in ids and datetime.fromisoformat(raw['started_at_utc']) >= datetime.fromisoformat(claim['claimed_at_utc']), 'Duplicate/preclaim inference')
        ids.add(raw['run_id'])
        e.require(stats == outcome['statistics'] and metadata['config'] == dict(batch_size=batch, warmup=entry['warmup'], iterations=entry['iterations'], threads=4, device='cuda', environment_label=e.VERSION+'-g_short'), 'Full config/statistics differs')
        e.require(metadata['input_shape_requested'] == [batch,3,224,224], 'Input shape differs')
        for package, key in [('torch','torch_version'),('torchvision','torchvision_version'),('Pillow','pillow_version')]:
            e.require(metadata[key] == binding['environment']['packages'][package], 'Package drift: '+package)
        for key in ('kernel','architecture','cpu_model'):
            e.require(metadata['system'][key] == binding['environment'][key], 'Host drift: '+key)
        e.require(outcome['gpu_identity'] == binding['environment']['gpu_identity'], 'GPU identity differs')
        d = raw['dataset']
        e.require(d['manifest_sha256'] == e.sha(manifest_path) and d['assignment_sha256'] == image_binding['assignment_sha256']
                  and d['split_sha256'] == image_binding['split_sha256'] and d['test_images'] == 4050, 'Manifest/split drift')
        e.require(raw['preprocessing'] == {'resize':[224,224], 'interpolation':'bilinear', 'antialias':True, 'crop':None,
                                         'mean':[.485,.456,.406], 'std':[.229,.224,.225], 'input':'PIL RGB -> float32 CHW / 255'}, 'Preprocessing differs')
        e.require([b['iteration'] for b in raw['batches']] == list(range(1,entry['iterations']+1))
                  and [b['test_start_position'] for b in raw['batches']] == [(i*batch)%100 for i in range(entry['iterations'])], 'Iteration/panel positions differ')
        numeric.check_statistics(raw, outcome['pipeline_anchors_ns']); numeric.check_csv(raw, csvp)
        api, power = check_g(outcome, e.read(f/'observer.json'), e.read(f/'instrument-boundaries.json'), e.read(f/'api-calls.json')['calls'], helpers)
        e.require(len(raw['telemetry']) == 3 and outcome['collector_protocol'] == 'nvml-g-collector-v1', 'Telemetry/collector differs')
        energy = outcome['energy']; lo, hi = outcome['pipeline_anchors_ns']
        e.require(previous is None or (previous['read_after_ns'] < energy['start']['read_before_ns']
                                      and previous['energy_mj'] <= energy['start']['energy_mj']), 'Within-round clock/counter discontinuity; no correction')
        previous = energy['end']
        runs.append(dict(sequence_index=entry['sequence_index'], global_sequence_index=entry['global_sequence_index'],
                         model=entry['model'], batch_size=batch, repeat_index=round_no, round=round_no,
                         run_id=raw['run_id'], checkpoint_sha256=entry['checkpoint_sha256'], measured_images=12000,
                         energy_j=energy['energy_j'], j_per_image=energy['energy_j']/12000,
                         pipeline_s=(hi-lo)/1e9, forward_ms_per_image=stats['summed_inference_duration_s']*1000/12000,
                         pipeline_ms_per_image=(hi-lo)/1e9*1000/12000, nominal_power_integral_j=power['energy_j'],
                         counter_over_nominal_integral=energy['energy_j']/power['energy_j'],
                         inference_json=str(jp.relative_to(e.ROOT)), folder=str(f.relative_to(e.ROOT))))
        apis.append(dict(sequence_index=entry['sequence_index'], api=api, power_integral=power))
    control = control_cohort(runs, design['control_reference'])
    status = 'review_required' if control['review_flags'] else 'verified_round_for_separate_12000_dataset'
    result = dict(version=e.VERSION, dataset=e.DATASET, round=round_no, status=status, completed_runs=96,
                  measured_image_occurrences=1152000, control_review=control, review_flags=control['review_flags'],
                  runs=runs, api_audits=apis, model_fits=0, original_short_main_accepted=False,
                  physical_validation=False, interpretation='One new observation per cell in this round. All repeats belong to the new12000-image dataset. No per-cell CV or acceptance of the old300-image bridge is inferred; across-round counter differences do not prove continuity.')
    hashes = {str(p.relative_to(e.ROOT)):e.sha(p) for directory in (folder,reg) for p in directory.rglob('*') if p.is_file()}
    hashes[str((e.REG/'design-seal.json').relative_to(e.ROOT))] = e.sha(e.REG/'design-seal.json')
    e.check_gates(round_no); out.mkdir(parents=True); e.save(out/'audit.json', result)
    write_csv(out/'runs.csv', runs)
    (out/'REPORT.md').write_text(f"# Separate12000-image DEV dataset — round{round_no}\n\nStatus: {status}. All96 registered jobs pass saved runtime/input/CSV/statistics/G-query/counter checks. One observation per96 cells; no within-cell CV yet. Nine-control median energy ratio {control['median_energy_ratio']:.6f}, pipeline ratio {control['median_pipeline_ratio']:.6f} against all54 retained pre-campaign controls. Review flags: {control['review_flags']}.\n\n{result['interpretation']}\n")
    hashes.update({str(p.relative_to(e.ROOT)):e.sha(p) for p in out.iterdir() if p.is_file()})
    e.verify_files(hashes); e.save(out/'seal.json', dict(version=e.VERSION, files=hashes))
    return dict(status=status, round=round_no, completed_runs=96, review_flags=control['review_flags'], report=str(out/'REPORT.md'))

def write_csv(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def summarize(runs, references):
    e.require(len(runs) == 288 and len({r['run_id'] for r in runs}) == 288, 'All288 unique new observations required')
    e.require({(r['model'],r['batch_size']) for r in runs} == {(m,b) for m in e.models() for b in (1,2,4)}, 'Exact96-cell grid required')
    refs = {(r['model'],r['batch_size']):r for r in references}; conditions = []; flags = []
    for model in e.models():
        for batch in (1,2,4):
            rs = sorted([r for r in runs if (r['model'],r['batch_size']) == (model,batch)], key=lambda r:r['repeat_index'])
            e.require(len(rs) == 3 and [r['repeat_index'] for r in rs] == [1,2,3]
                      and all(r['round'] == r['repeat_index'] and r['measured_images'] == 12000 for r in rs), 'Three new correct-length process repeats required')
            values = [r['j_per_image'] for r in rs]; times = [r['pipeline_s'] for r in rs]
            e.require(all(positive(v) for v in values+times), 'Missing/nonpositive target cannot be excluded or filled')
            mean = st.mean(values); sd = st.stdev(values); cv = 100*sd/mean
            row = dict(model=model, batch_size=batch, measured_images=12000, repeats=3,
                       run_ids=[r['run_id'] for r in rs], energy_values_j_per_image=values,
                       mean_j_per_image=mean, sample_sd_j_per_image=sd, energy_cv_percent=cv,
                       pipeline_values_s=times, mean_pipeline_s=st.mean(times),
                       pipeline_cv_percent=100*st.stdev(times)/st.mean(times), energy_cv_review_flag=cv>10,
                       reference_energy_review_flag=False, reference_timing_review_flag=False,
                       has_same_length_control_reference=(model,batch) in refs)
            if (model,batch) in refs:
                ref = refs[model,batch]; e.require(ref['repeats'] == 6, 'All six old control repeats required')
                threshold = max(.1*ref['mean_j_per_image'], 3*math.sqrt(ref['sample_sd_j_per_image']**2/6+sd**2/3))
                row.update(reference_energy_ratio=mean/ref['mean_j_per_image'],
                           reference_pipeline_ratio=st.mean(times)/ref['mean_pipeline_s'],
                           reference_energy_review_flag=abs(mean-ref['mean_j_per_image'])>threshold,
                           reference_timing_review_flag=abs(st.mean(times)/ref['mean_pipeline_s']-1)>.1)
            if row['energy_cv_review_flag'] or row['reference_energy_review_flag'] or row['reference_timing_review_flag']:
                flags.append(dict(model=model, batch_size=batch, energy_cv_percent=cv,
                                  energy_cv=row['energy_cv_review_flag'], reference_energy=row['reference_energy_review_flag'], reference_time=row['reference_timing_review_flag']))
            conditions.append(row)
    return conditions, flags

def finalize():
    out = e.OUT/'complete'; e.require(not out.exists(), 'Preserve complete review')
    d = e.check_design(); runs = []; links = {}
    for n in (1,2,3):
        directory = e.OUT/f'round{n}'; result = e.read(directory/'audit.json')
        e.require(result['version'] == e.VERSION and result['round'] == n
                  and result['status'] == 'verified_round_for_separate_12000_dataset' and not result['review_flags'], 'All three reviewed rounds required')
        e.verify_files(e.read(directory/'seal.json')['files']); runs.extend(result['runs'])
        for name in ('audit.json','seal.json'):
            p = directory/name; links[str(p.relative_to(e.ROOT))] = e.sha(p)
    conditions, flags = summarize(runs, d['control_reference'])
    result = dict(version=e.VERSION, dataset=e.DATASET, status='review_required' if flags else 'verified_complete_separate_12000_dev32_dataset',
                  completed_runs=288, architectures=32, condition_means=96, measured_image_occurrences=3456000,
                  runs=runs, conditions=conditions, review_flags=flags, physical_validation=False,
                  model_fits=0, old300_labels_pooled=False, original_short_main_accepted=False,
                  interpretation='All288 new repeats retained; independent eight untouched. Variability and control shifts remain reported. This separate known-DEV acquisition is not a prediction test or physical calibration. Any modeling/forecast revision requires a separate protocol; the old300-image bridge stays flagged.')
    out.mkdir(parents=True); e.save(out/'audit.json', result); write_csv(out/'conditions.csv', conditions)
    write_csv(out/'runs.csv', runs)
    lines = ['# Separate12000-image small-batch DEV32 dataset', '', f"Status: {result['status']}. 288 new observations,32 architectures,96 three-repeat means. All repeats retained. Review flags: {len(flags)}.", '',
             '| Model | Batch | Counter J/image | Sample energy CV % | Review |', '| --- | --- | --- | --- | --- |']
    for r in conditions:
        lines.append(f"| {r['model']} | {r['batch_size']} | {r['mean_j_per_image']:.6f} | {r['energy_cv_percent']:.3f} | {r['energy_cv_review_flag'] or r['reference_energy_review_flag'] or r['reference_timing_review_flag']} |")
    lines += ['', result['interpretation']]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    links.update({str(p.relative_to(e.ROOT)):e.sha(p) for p in out.iterdir() if p.is_file()})
    e.verify_files(links); e.save(out/'seal.json', dict(version=e.VERSION, files=links))
    return dict(status=result['status'], completed_runs=288, condition_means=96, review_flags=flags, report=str(out/'REPORT.md'))
