"""Registered CPU-only 180-run campaign; hardware execution is operator opt-in."""
from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
from uuid import uuid4

import yaml

from energy_benchmark.benchmark import intel_cpu_suite as suite
from energy_benchmark.benchmark.observer_pilot import launch_worker, save
from energy_benchmark.measurement.intel_rapl import IntelPackageCounter
from energy_benchmark.telemetry.system_info import SystemInfoCollector

ROOT = suite.ROOT
MODULE = 'energy_benchmark.benchmark.intel_cpu_campaign'
PROTOCOL = 'intel-cpu-package-campaign-v1'
REGISTRATION = Path('artifacts/registrations') / PROTOCOL
VERSIONS = {'torch': '2.14.0+cpu', 'torchvision': '0.29.0+cpu', 'numpy': '2.5.2',
            'PyYAML': '6.0.3', 'Pillow': '12.3.0'}


def environment():
    system = SystemInfoCollector().collect()
    return {'os': platform.system(), 'architecture': platform.machine(), 'kernel': platform.release(),
            'python': platform.python_version(), 'cpu_model': system.cpu_model,
            'packages': {key: importlib.metadata.version(key) for key in VERSIONS}}


def validate_environment(actual, expected=None):
    if actual['os'] != 'Linux' or actual['architecture'] not in ('x86_64', 'AMD64') or not actual['python'].startswith('3.14.'):
        raise ValueError('Requires Linux x86_64 Python 3.14')
    if actual['packages'] != VERSIONS:
        raise ValueError('Pinned CPU package versions differ')
    if expected is not None and actual != expected:
        raise ValueError('Registered host/kernel/Python/packages changed')


def expected_schedule(plan):
    config = dict(plan['config'])
    if config['protocol_id'] != PROTOCOL:
        raise ValueError('Unknown acquisition protocol')
    config['protocol_id'] = 'intel-cpu-boundary-observer-pilot-v1'
    _, draft = suite.schedules(config)
    schedule = [{**row, 'treatment': 'on'} for row in draft]
    if len(schedule) != 180 or plan['schedule'] != schedule:
        raise ValueError('Registered 180-entry schedule differs')
    return schedule


def prepare(root=ROOT):
    acquisition = root / 'configs/intel_cpu_campaign.yaml'
    config = yaml.safe_load(acquisition.read_text())
    if set(config) != {'protocol_id', 'base_protocol', 'output_directory',
                       'worker_timeout_seconds', 'pilot_directory'}:
        raise ValueError('Unexpected acquisition YAML keys')
    if config['protocol_id'] != PROTOCOL or config['base_protocol'] != 'configs/intel_cpu_protocol.yaml':
        raise ValueError('Unregistered base/protocol')
    if config['worker_timeout_seconds'] != 1800:
        raise ValueError('Registered timeout must remain 1800 seconds')
    for key in ('output_directory', 'pilot_directory'):
        if not (root / config[key]).resolve().is_relative_to(root.resolve() / 'artifacts'):
            raise ValueError('Acquisition paths must remain inside artifacts')
    plan = suite.prepare(root)
    pilot = root / config['pilot_directory']
    proof = json.loads((pilot / 'review/verification.json').read_text())
    summary = json.loads((pilot / 'summary.json').read_text())
    if proof['status'] != 'offline_record_checks_passed' or summary['completed_count'] != 8:
        raise ValueError('Completed audited pilot required')
    for name, expected in proof['source_and_raw_sha256'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or suite.digest(path) != expected:
            raise ValueError('Pilot evidence changed: ' + name)
    pilot_plan = json.loads((pilot / 'plan.json').read_text())
    for name, expected in pilot_plan['input_hashes'].items():
        if suite.digest(pilot / 'inputs' / name) != expected:
            raise ValueError('Historical pilot source snapshot changed: ' + name)
    plan['config'].update(protocol_id=PROTOCOL, output_directory=config['output_directory'],
                          worker_timeout_seconds=1800)
    plan['protocol_id'] = PROTOCOL
    plan['schedule'] = [{**row, 'treatment': 'on'} for row in plan.pop('campaign_draft')]
    plan.update(result_type='intel_cpu_package_campaign_plan', schema_version='1.0',
        status='prepared_not_executed', environment=environment(),
        campaign_execution_enabled=True, registered_at_utc=datetime.now(UTC).isoformat(),
        acquisition_config=config, scope={
            'domain': 'package-0', 'source_kind': 'hardware_reported_counter',
            'local_physical_validation': False, 'whole_laptop_energy': False,
            'process_attribution': False, 'temperature_gate': False, 'cooldown_seconds': 0,
            'no_counter_reset_or_unobserved_full_wraps': 'unverified_continuity_assumption',
            'counter_window': 'brackets pipeline; retain gap, no energy correction',
            'pilot_variation': 'ResNet18 on/off +2.06%/+9.85%; no negligible-overhead claim',
            'literature': 'Recorded method notes only; current PDF/matrix paths pending',
            'pi_energy_pooling': False, 'frozen_predictor_refit': False})
    extra = [acquisition, root / 'docs/INTEL_CPU_CAMPAIGN.md', root / 'docs/DECISIONS.md',
             pilot / 'review/REPORT.md', pilot / 'review/verification.json']
    extra += list((root / 'tests').glob('test_intel_cpu*.py'))
    plan['input_hashes'].update({str(p.relative_to(root)): suite.digest(p) for p in extra})
    plan['pilot_evidence_hashes'] = proof['source_and_raw_sha256']
    validate_environment(plan['environment'])
    expected_schedule(plan)
    return plan


def register(plan, root=ROOT):
    expected_schedule(plan)
    folder = root / REGISTRATION
    folder.mkdir(parents=True, exist_ok=False)
    for name, expected in plan['input_hashes'].items():
        target = folder / 'inputs' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target)
        if suite.digest(target) != expected:
            raise ValueError('Input changed while registering: ' + name)
    save(folder / 'plan.json', plan)
    seal = {'schema_version': '1.0', 'protocol_id': PROTOCOL,
            'plan_sha256': suite.digest(folder / 'plan.json'),
            'registered_at_utc': plan['registered_at_utc']}
    save(folder / 'seal.json', seal)
    return {'status': 'registered_not_executed', 'plan_file': str(folder / 'plan.json'),
            'plan_sha256': seal['plan_sha256'], 'planned_runs': 180}


def load_registration(path, root=ROOT):
    path = Path(path).resolve()
    if path != (root / REGISTRATION / 'plan.json').resolve():
        raise ValueError('Use the canonical registered plan')
    seal = json.loads(path.with_name('seal.json').read_text())
    if suite.digest(path) != seal['plan_sha256'] or seal['protocol_id'] != PROTOCOL:
        raise ValueError('Registration seal changed')
    plan = json.loads(path.read_text())
    expected_schedule(plan)
    for name, expected in plan['input_hashes'].items():
        if suite.digest(path.parent / 'inputs' / name) != expected:
            raise ValueError('Registered source snapshot changed: ' + name)
    return plan, seal


def validate_outcome(entry, outcome):
    if outcome['entry'] != entry:
        raise ValueError('Returned job identity differs')
    if outcome['status'] != 'completed':
        raise ValueError(outcome.get('energy', {}).get('reason') or 'Worker did not complete with energy')
    stats, energy = outcome['statistics'], outcome['energy']
    if stats['measured_images'] != 300 or stats['measured_batches'] != 300 // entry['batch_size']:
        raise ValueError('Actual workload differs')
    if outcome['dataset']['unique_measured_images'] != 100 or outcome['dataset']['completed_panel_cycles'] != 3:
        raise ValueError('Actual image panel differs')
    for value in (stats['wall_clock_measured_duration_s'], stats['summed_inference_duration_s'],
                  stats['mean_latency_ms'], energy['energy_j']):
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError('Invalid/nonadvancing energy counter or nonpositive timing; no substitute value')
    if energy['domain'] != 'package-0' or energy['source_kind'] != 'hardware_reported_counter':
        raise ValueError('Incorrect energy source/domain')


def describe(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else None
    return {'values': values, 'mean': mean, 'sample_stddev': sd,
            'cv_percent': 100 * sd / mean if sd is not None and mean != 0 else None}


def aggregate(attempts):
    groups = {}
    for attempt in attempts:
        if attempt['status'] != 'completed':
            continue
        groups.setdefault((attempt['model'], attempt['batch_size']), []).append(attempt['outcome'])
    result = {}
    for (model, batch), rows in groups.items():
        result[f'{model}/batch-{batch}'] = {
            'completed_repeats': len(rows), 'run_ids': [r['run_id'] for r in rows],
            'pipeline_ms_per_image': describe([r['statistics']['wall_clock_measured_duration_s']*1000/300 for r in rows]),
            'forward_ms_per_image': describe([r['statistics']['summed_inference_duration_s']*1000/300 for r in rows]),
            'package_counter_j_per_image': describe([r['energy']['energy_j']/300 for r in rows]),
            'package_counter_total_j': describe([r['energy']['energy_j'] for r in rows]),
            'counter_boundary_gap_s': [r['energy']['boundary_gap_upper_bound_s'] for r in rows],
            'temperatures_c': [r['temperatures_c'] for r in rows],
            'all_repeats_retained': True}
    return result


def execute(plan_path, root=ROOT, *, launch=launch_worker):
    plan_path = Path(plan_path).resolve()
    plan, seal = load_registration(plan_path, root)
    validate_environment(environment(), plan['environment'])
    for model in plan['checkpoints']:
        suite.verify_inputs(root, plan, model)
    IntelPackageCounter(plan['config']['rapl_zone']).read()
    folder = root / plan['config']['output_directory'] / (
        datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f') + '_' + uuid4().hex)
    # Single-use claim is retained after failure/interruption; no silent restart.
    save(plan_path.parent / 'claim.json', {'protocol_id': PROTOCOL, 'output_directory': str(folder),
        'plan_sha256': seal['plan_sha256'], 'claimed_at_utc': datetime.now(UTC).isoformat()})
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'plan.json', plan)
    summary = {'schema_version': '1.0', 'result_type': 'intel_cpu_package_campaign',
        'protocol_id': PROTOCOL, 'status': 'running', 'reason': None,
        'registration_plan': str(plan_path), 'plan_sha256': seal['plan_sha256'],
        'schedule': plan['schedule'], 'attempts': [], 'thermal_admission': False,
        'cooldown_seconds': 0, 'scope': plan['scope']}

    def publish():
        summary['conditions'] = aggregate(summary['attempts'])
        summary['completed_count'] = sum(a['status'] == 'completed' for a in summary['attempts'])
        summary['failed_count'] = sum(a['status'] != 'completed' for a in summary['attempts'])
        summary['not_attempted_count'] = 180 - len(summary['attempts'])
        temporary = folder / 'summary.tmp'
        temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        temporary.replace(folder / 'summary.json')
        fields = ['sequence_index','round','model','batch_size','status','reason','run_id',
                  'pipeline_ms_per_image','forward_ms_per_image','package_counter_j_per_image',
                  'temperature_before_warmup_c','temperature_after_warmup_c','temperature_after_measured_c',
                  'counter_boundary_gap_s','outcome_file']
        temporary = folder / 'summary.csv.tmp'
        with temporary.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for attempt in summary['attempts']:
                row = {k: attempt.get(k) for k in fields}
                outcome = attempt.get('outcome')
                if outcome is not None and all(k in outcome for k in ('run_id', 'statistics', 'energy', 'temperatures_c')):
                    row.update(run_id=outcome['run_id'],
                        pipeline_ms_per_image=outcome['statistics']['wall_clock_measured_duration_s']*1000/300,
                        forward_ms_per_image=outcome['statistics']['summed_inference_duration_s']*1000/300,
                        package_counter_j_per_image=outcome['energy'].get('energy_j_per_processed_image'),
                        counter_boundary_gap_s=outcome['energy'].get('boundary_gap_upper_bound_s'),
                        **dict(zip(('temperature_before_warmup_c','temperature_after_warmup_c',
                                    'temperature_after_measured_c'), outcome['temperatures_c'], strict=True)))
                writer.writerow(row)
        temporary.replace(folder / 'summary.csv')

    publish()
    for entry in plan['schedule']:
        attempt = {**entry, 'status': 'aborted', 'reason': None}
        directory = folder / f"attempt_{entry['sequence_index']:03d}"
        directory.mkdir()
        job = {'plan': plan, 'entry': entry, 'registration_plan': str(plan_path),
               'plan_sha256': seal['plan_sha256']}
        save(directory / 'job.json', job)
        try:
            validate_environment(environment(), plan['environment'])
            suite.verify_inputs(root, plan, entry['model'])
            print(f"CPU {entry['sequence_index']}/180: {entry['model']} batch={entry['batch_size']} round={entry['round']}", flush=True)
            launch(directory / 'job.json', 1800, module=MODULE)
            outcome = json.loads((directory / 'outcome.json').read_text())
            attempt.update(outcome=outcome, outcome_file=str(directory / 'outcome.json'))
            validate_outcome(entry, outcome)
            attempt['status'] = 'completed'
        except (Exception, KeyboardInterrupt) as error:
            attempt.update(status='aborted', reason=f'{type(error).__name__}: {error}')
        summary['attempts'].append(attempt)
        if attempt['status'] != 'completed':
            summary.update(status='aborted', reason=attempt['reason'])
            publish()
            break
        publish()
    else:
        summary['status'] = 'completed'
        publish()
    return {'status': summary['status'], 'completed_count': summary['completed_count'],
            'failed_count': summary['failed_count'], 'not_attempted_count': summary['not_attempted_count'],
            'summary_file': str(folder / 'summary.json'), 'summary_csv': str(folder / 'summary.csv')}


def worker(path, root=ROOT):
    job = json.loads(Path(path).read_text())
    registered, seal = load_registration(job['registration_plan'], root)
    if registered != job['plan'] or seal['plan_sha256'] != job['plan_sha256']:
        raise ValueError('Worker registration linkage differs')
    validate_environment(environment(), registered['environment'])
    expected_schedule(registered)
    claim = json.loads((root / REGISTRATION / 'claim.json').read_text())
    expected_path = Path(claim['output_directory']) / f"attempt_{job['entry']['sequence_index']:03d}" / 'job.json'
    if Path(path).resolve() != expected_path.resolve() or claim['plan_sha256'] != seal['plan_sha256']:
        raise ValueError('Worker is outside the claimed acquisition')
    save(Path(path).parent / 'worker_claim.json', {'entry': job['entry'],
        'plan_sha256': seal['plan_sha256'], 'started_at_utc': datetime.now(UTC).isoformat()})
    return suite.worker(path, root, schedule_validator=expected_schedule,
                        result_type='intel_cpu_package_campaign_run')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--register', action='store_true')
    group.add_argument('--run', action='store_true')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if args.run:
        result = execute(ROOT / REGISTRATION / 'plan.json')
    else:
        plan = prepare()
        result = register(plan) if args.register else {
            'status': plan['status'], 'protocol_id': PROTOCOL, 'planned_runs': 180,
            'thermal_admission': False, 'cooldown_seconds': 0,
            'work_per_run': '40 warm-up images; 100 saved images repeated three times',
            'scope': plan['scope'], 'schedule': plan['schedule']}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
