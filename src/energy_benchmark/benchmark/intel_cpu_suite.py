"""Opt-in Intel boundary-observer pilot and non-executable full-campaign draft."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import UTC, datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from uuid import uuid4

import yaml

from energy_benchmark.benchmark.batch_pilot import MultiModelBatchScenario
from energy_benchmark.benchmark.observer_pilot import launch_worker, save
from energy_benchmark.measurement.intel_rapl import IntelPackageCounter, account_package_energy
from energy_benchmark.telemetry.intel import IntelTemperatureTelemetry
from energy_benchmark.results.writer import write_document

ROOT = Path(__file__).resolve().parents[3]
MODULE = 'energy_benchmark.benchmark.intel_cpu_suite'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def schedules(config):
    """Reuse only the established rotated-wave scheduler, not Pi thermal policy."""
    fixed = {'batch_sizes': [1, 2, 4], 'repeats': 3, 'threads': 4,
             'warmup_images': 40, 'panel_images': 100, 'panel_cycles': 3,
             'overhead_models': ['resnet18', 'mobilenet_v3_small'], 'overhead_pair_rounds': 2,
             'thermal_admission': False, 'cooldown_seconds': 0,
             'protocol_id': 'intel-cpu-boundary-observer-pilot-v1'}
    for key, expected in fixed.items():
        if config.get(key) != expected or type(config[key]) is not type(expected):
            raise ValueError(f'Unregistered protocol value: {key}')
    if len(config['models']) != 20 or len(set(config['models'])) != 20:
        raise ValueError('Expected twenty unique transferred models')
    if type(config['worker_timeout_seconds']) is not int or config['worker_timeout_seconds'] <= 0:
        raise ValueError('Invalid worker timeout')
    options = SimpleNamespace(models=tuple(config['models']), repeats=3,
                              panel_images=100, panel_cycles=3, order_strategy='rotate')
    campaign = MultiModelBatchScenario((1, 2, 4), 40).plan(options)
    pilot = []
    for round_index in range(2):
        models = config['overhead_models'][round_index:] + config['overhead_models'][:round_index]
        treatments = ('off', 'on') if round_index == 0 else ('on', 'off')
        for model in models:
            pair_id = f'{model}-pair-{round_index + 1}'
            for treatment in treatments:
                pilot.append(dict(sequence_index=len(pilot) + 1, model=model, batch_size=1,
                    warmup=40, iterations=300, round=round_index + 1, pair_id=pair_id,
                    treatment=treatment))
    return pilot, campaign


def prepare(root=ROOT):
    config_path = root / 'configs/intel_cpu_protocol.yaml'
    config = yaml.safe_load(config_path.read_text())
    pilot, campaign = schedules(config)
    runtime_path = root / 'configs/laptop_smoke.yaml'
    runtime = yaml.safe_load(runtime_path.read_text())
    transfer_path = root / 'docs/portability/laptop-transfer-20261019.json'
    transferred = json.loads(transfer_path.read_text())['checkpoints']
    expected = {row['model']: row for row in transferred}
    if list(expected) != config['models']:
        raise ValueError('Model identities/order differ from transferred checkpoint register')
    checkpoints = {}
    for name in config['models']:
        row = expected[name]
        checkpoint = root / row['path']
        if digest(checkpoint) != row['sha256']:
            raise ValueError('Transferred checkpoint changed: ' + name)
        matches = [g for g in runtime['groups']
                   if root / g['checkpoint_root'] / name / 'best_checkpoint.pt' == checkpoint]
        if len(matches) != 1:
            raise ValueError('Ambiguous fixed checkpoint source: ' + name)
        checkpoints[name] = {'path': row['path'], 'sha256': row['sha256'],
                             'audit': matches[0]['checkpoint_audit']}
    paths = [config_path, runtime_path, transfer_path,
             root / 'docs/INTEL_CPU_OBSERVER_PILOT.md',
             root / runtime['manifest'], root / runtime['binding']]
    paths += [root / g['checkpoint_audit'] for g in runtime['groups']]
    paths += list((root / 'src').rglob('*.py')) + list((root / 'scripts').rglob('*.py'))
    hashes = {str(p.relative_to(root)): digest(p) for p in sorted(set(paths))}
    return {'schema_version': '1.0', 'result_type': 'intel_cpu_preparation_plan',
        'protocol_id': config['protocol_id'], 'config': config, 'runtime': runtime,
        'input_hashes': hashes, 'checkpoints': checkpoints, 'schedule': pilot,
        'pilot_attempt_count': len(pilot), 'campaign_draft': campaign,
        'campaign_attempt_count': len(campaign), 'campaign_execution_enabled': False,
        'temperature_is_observation_only': True, 'thermal_admission': False,
        'status': 'planned_only_no_hardware_workload'}


def verify_inputs(root, plan, model):
    for name, expected in plan['input_hashes'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != expected:
            raise ValueError('Pinned input changed: ' + name)
    checkpoint = plan['checkpoints'][model]
    if digest(root / checkpoint['path']) != checkpoint['sha256']:
        raise ValueError('Pinned checkpoint changed: ' + model)


class TreatmentTelemetry(IntelTemperatureTelemetry):
    """Only the two RAPL endpoint reads differ between off/on treatments."""
    def __init__(self, counter, **kwargs):
        super().__init__(**kwargs)
        self.counter = counter
        self.start = self.end = None
        self.count = 0
        self.energy_error = None
        self.boundaries = []
        self.endpoint_calls = []

    def read_endpoint(self, phase):
        before = time.perf_counter_ns()
        try:
            return self.counter.read() if self.counter is not None else None
        finally:
            self.endpoint_calls.append({'phase': phase, 'before_ns': before,
                                       'after_ns': time.perf_counter_ns(),
                                       'counter_read_requested': self.counter is not None})

    def start_energy(self):
        self.start = self.read_endpoint('start')

    def sample(self):
        if self.count == 2:
            try:
                self.end = self.read_endpoint('end')
            except (OSError, ValueError) as error:
                self.energy_error = f'{type(error).__name__}: {error}'
        self.count += 1
        sample = super().sample()
        self.boundaries.append({'timestamp_monotonic_s': sample.timestamp_monotonic_s,
                                'channels': list(self.latest_channels), 'errors': list(self.latest_errors)})
        return sample


def worker(job_path, root=ROOT, *, schedule_validator=None,
           result_type='intel_cpu_observer_pilot_run'):
    job_path = Path(job_path)
    job = json.loads(job_path.read_text())
    plan, entry = job['plan'], job['entry']
    verify_inputs(root, plan, entry['model'])
    if schedule_validator is None:
        expected_schedule, _ = schedules(plan['config'])
    else:
        expected_schedule = schedule_validator(plan)
    if plan['schedule'] != expected_schedule or entry not in expected_schedule:
        raise ValueError('Unregistered pilot job')
    # Fresh subprocess imports inference libraries only after validating its job.
    import platform
    if platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'AMD64'):
        raise ValueError('Intel CPU pilot requires native Linux x86_64')
    import torch
    from energy_benchmark.benchmark.real_data import RealDataConfig, run_real_data
    from energy_benchmark.telemetry.system_info import SystemInfoCollector
    from energy_benchmark.results.real_data import write_real_result
    runtime, config = plan['runtime'], plan['config']
    if runtime['precision_policy'] != {'dtype': 'float32', 'autocast': False,
            'cuda_matmul_allow_tf32': False, 'cudnn_allow_tf32': False,
            'cudnn_benchmark': False, 'cudnn_deterministic': False}:
        raise ValueError('Unexpected FP32 policy')
    counter = IntelPackageCounter(config['rapl_zone']) if entry['treatment'] == 'on' else None
    telemetry = TreatmentTelemetry(counter)
    cp = plan['checkpoints'][entry['model']]
    cfg = RealDataConfig(batch_size=entry['batch_size'], warmup=entry['warmup'],
        iterations=entry['iterations'], threads=4, device='cpu',
        environment_label=config['protocol_id'] + '-' + entry['treatment'])
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
           torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    anchors = []
    started = datetime.now(UTC).isoformat()
    power = power_context()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        with torch.autocast(device_type='cpu', enabled=False):
            result = run_real_data(cfg, root / cp['path'], root / cp['audit'],
                root / runtime['manifest'], root / runtime['binding'], root / runtime['dataset_root'],
                telemetry, SystemInfoCollector().collect(), before_measured=telemetry.start_energy,
                after_measured=lambda a, b: anchors.extend([a, b]), panel_images=100)
        if telemetry.count != 3 or len(anchors) != 2:
            raise ValueError('Unexpected measurement callback lifecycle')
        actual_ids = [sample for batch in result['batches'] for sample in batch['sample_ids']]
        if actual_ids != result['dataset']['panel_sample_ids'] * 3:
            raise ValueError('Actual ordered images differ from registered workload')
        if result['statistics']['measured_images'] != 300:
            raise ValueError('Actual image count differs')
        json_path, csv_path = write_real_result(result, job_path.parent)
        if counter is None:
            energy = {'status': 'not_requested_observer_off', 'energy_j': None}
        elif telemetry.end is None:
            energy = {'status': 'unavailable', 'energy_j': None, 'reason': telemetry.energy_error,
                      'start': asdict(telemetry.start) if telemetry.start else None}
        else:
            energy = account_package_energy(telemetry.start, telemetry.end, *anchors, 300)
        outcome = {'schema_version': '1.0', 'result_type': result_type,
            'status': 'completed' if counter is None or energy['energy_j'] is not None else 'energy_unavailable',
            'entry': entry, 'worker_pid': os.getpid(), 'run_id': result['run_id'],
            'inference_json': str(json_path), 'inference_csv': str(csv_path), 'energy': energy,
            'statistics': result['statistics'], 'checkpoint_sha256': result['runtime_metadata']['checkpoint_sha256'],
            'dataset': {k: result['dataset'][k] for k in ('manifest_sha256', 'assignment_sha256',
                'split_sha256', 'panel_sample_ids', 'unique_measured_images', 'completed_panel_cycles')},
            'temperatures_c': [r['snapshot']['cpu_temperature_c'] for r in result['telemetry']],
            'temperature_channels': telemetry.boundaries,
            'endpoint_call_envelopes_ns': telemetry.endpoint_calls,
            'power_context_before': power, 'power_context_after': power_context(),
            'thermal_admission': False, 'local_physical_validation': False,
            'pipeline_anchors_ns': anchors, 'input_hashes': plan['input_hashes']}
        save(job_path.parent / 'outcome.json', outcome)
        return outcome
    except BaseException as error:
        failure = {'schema_version': '1.0', 'status': 'aborted', 'entry': entry,
            'reason': f'{type(error).__name__}: {error}', 'worker_pid': os.getpid(),
            'start': asdict(telemetry.start) if telemetry.start else None,
            'end': asdict(telemetry.end) if telemetry.end else None,
            'temperature_channels': telemetry.boundaries, 'input_hashes': plan['input_hashes']}
        write_document(failure, job_path.parent, started, 'aborted')
        raise
    finally:
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
         torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) = old
        telemetry.close()


def power_context(base=Path('/sys/class/power_supply')):
    """Boundary context only; no battery-based energy estimate or setting change."""
    context = []
    for path in sorted(base.glob('*')):
        row = {'device': path.name}
        for key in ('type', 'online', 'status', 'capacity'):
            try:
                row[key] = (path / key).read_text().strip()
            except OSError as error:
                row[key] = None
                row[key + '_reason'] = type(error).__name__
        context.append(row)
    return context


def paired_summary(attempts):
    pairs = {}
    for attempt in attempts:
        pairs.setdefault(attempt['pair_id'], []).append(attempt)
    records = []
    for pair_id, group in pairs.items():
        record = {'pair_id': pair_id, 'status': 'incomplete', 'attempt_count': len(group)}
        records.append(record)
        if len(group) != 2 or any(g['status'] != 'completed' for g in group):
            continue
        treatments = {g['treatment']: g['outcome'] for g in group}
        if set(treatments) != {'off', 'on'}:
            continue
        off, on = treatments['off'], treatments['on']
        if off['dataset'] != on['dataset'] or off['checkpoint_sha256'] != on['checkpoint_sha256']:
            record.update(status='invalid', reason='Paired dataset/checkpoint mismatch')
            continue
        record.update(status='completed', model=group[0]['model'],
                      order=[g['treatment'] for g in group])
        for key in ('wall_clock_measured_duration_s', 'mean_latency_ms', 'pipeline_images_per_s'):
            a, b = off['statistics'][key], on['statistics'][key]
            if not all(math.isfinite(x) and x > 0 for x in (a, b)):
                raise ValueError('Invalid paired timing')
            record[key] = {'off': a, 'on': b, 'change_percent': 100 * (b / a - 1)}
        record['temperatures_c'] = {k: treatments[k]['temperatures_c'] for k in ('off', 'on')}
    return records


def execute(plan, root=ROOT, *, launch=launch_worker):
    """Eight fresh workers only. Full draft cannot be dispatched by this function."""
    pilot, _ = schedules(plan['config'])
    if plan['schedule'] != pilot or len(plan['schedule']) != 8:
        raise ValueError('Only the exact registered eight-job pilot is executable')
    verify_inputs(root, plan, pilot[0]['model'])
    IntelPackageCounter(plan['config']['rapl_zone']).read()
    folder = root / plan['config']['output_directory'] / (datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f') + '_' + uuid4().hex)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'plan.json', plan)
    # Preserve source bytes, not just hashes of mutable working files.
    for name, expected in plan['input_hashes'].items():
        destination = folder / 'inputs' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, destination)
        if digest(destination) != expected:
            raise ValueError('Input changed during snapshot: ' + name)
    summary = {'schema_version': '1.0', 'result_type': 'intel_cpu_boundary_observer_pilot',
        'status': 'running', 'reason': None, 'schedule': pilot, 'attempts': [], 'pairs': [],
        'full_campaign_performed': False, 'thermal_admission': False, 'cooldown_seconds': 0}

    def publish():
        summary['pairs'] = paired_summary(summary['attempts'])
        summary['completed_count'] = sum(a['status'] == 'completed' for a in summary['attempts'])
        summary['not_attempted_count'] = len(pilot) - len(summary['attempts'])
        temporary = folder / 'summary.tmp'
        temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        temporary.replace(folder / 'summary.json')

    publish()
    for entry in pilot:
        attempt = {**entry, 'status': 'aborted', 'reason': None}
        directory = folder / f"attempt_{entry['sequence_index']:03d}"
        directory.mkdir()
        save(directory / 'job.json', {'plan': plan, 'entry': entry})
        try:
            verify_inputs(root, plan, entry['model'])
            print(f"CPU pilot {entry['sequence_index']}/8: {entry['model']} RAPL {entry['treatment']}", flush=True)
            launch(directory / 'job.json', plan['config']['worker_timeout_seconds'], module=MODULE)
            outcome = json.loads((directory / 'outcome.json').read_text())
            if outcome['entry'] != entry:
                raise ValueError('Worker identity differs from scheduled job')
            attempt.update(status=outcome['status'], outcome=outcome,
                           reason=outcome.get('energy', {}).get('reason'))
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
    return {'status': summary['status'], 'summary_file': str(folder / 'summary.json'),
            'completed_count': summary['completed_count'], 'pairs': summary['pairs']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Execute only the eight-job overhead pilot')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    plan = prepare()
    result = execute(plan) if args.run else {k: plan[k] for k in (
        'status', 'protocol_id', 'pilot_attempt_count', 'campaign_attempt_count',
        'campaign_execution_enabled', 'thermal_admission', 'schedule', 'campaign_draft')}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
