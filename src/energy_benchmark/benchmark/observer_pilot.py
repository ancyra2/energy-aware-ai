"""Explicit paired observer overhead pilot. Never integrates power or energy."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import uuid4

import yaml

from energy_benchmark.benchmark.observer_plan import build_plan
from energy_benchmark.benchmark.cooldown import CooldownPolicy, wait_for_temperature, CooldownAborted
from energy_benchmark.measurement.observer import Observer, digest, preflight

ROOT = Path(__file__).resolve().parents[3]


def save(path: Path, data: dict) -> None:
    """Exclusive publication within a newly created campaign directory."""
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


class Boundaries:
    """Identical boundary bookkeeping for off/on, outside inference wall timing."""
    def __init__(self, observer=None, *, clock=time.monotonic, sleep=time.sleep):
        self.observer, self.clock, self.sleep = observer, clock, sleep
        self.events = {}
        self.cooldown = None
        self.settling_actual_s = None

    def stamp(self):
        before = time.monotonic_ns()
        utc = datetime.now(timezone.utc).isoformat()
        return {'monotonic_before_ns': before, 'utc': utc,
                'monotonic_after_ns': time.monotonic_ns()}

    def gate(self, provider, config, first):
        admission_started = self.clock()
        outcome = wait_for_temperature(provider, CooldownPolicy(config['start_temp_max'],
            config['cooldown_poll_seconds'], config['cooldown_timeout_seconds']),
            minimum_wait_s=0 if first else config['cooldown_seconds'],
            sleep=self.sleep, clock=self.clock)
        self.cooldown = asdict(outcome)
        began = self.clock()
        self.events['settling_start'] = self.stamp()
        if self.observer is not None:
            self.observer.start()
        self.sleep(max(0, config['settling_seconds'] - (self.clock() - began)))
        self.settling_actual_s = self.clock() - began
        self.events['settling_end'] = self.stamp()
        sample = provider.sample()
        wait_started = self.clock()
        polls = 0
        while True:
            temperature = sample.cpu_temperature_c
            final = replace(outcome.final, snapshot=sample, capabilities=provider.capabilities)
            self.events['post_settling_telemetry'] = asdict(final)
            self.events['post_settling_wait'] = {
                'policy': config.get('post_settling_policy', 'abort'),
                'duration_s': self.clock() - wait_started, 'additional_polls': polls,
                'admission_total_s': self.clock() - admission_started,
                'threshold_met': temperature <= config['start_temp_max']
                    if temperature is not None and math.isfinite(temperature) else None}
            if temperature is None or not math.isfinite(temperature):
                raise RuntimeError('Post-settling temperature unavailable; no warm-up started')
            if config.get('post_settling_policy', 'abort') == 'bounded_wait':
                remaining = config['cooldown_timeout_seconds'] - (self.clock() - admission_started)
                if remaining < 0 or (remaining == 0 and temperature > config['start_temp_max']):
                    raise RuntimeError('Post-settling admission timeout; no warm-up started')
            else:
                remaining = 0
            if temperature <= config['start_temp_max']:
                return replace(outcome, final=final)
            if config.get('post_settling_policy', 'abort') != 'bounded_wait':
                raise RuntimeError('Post-settling temperature above threshold; no warm-up started')
            if self.observer is not None:
                self.observer.assert_alive()
            self.sleep(min(config['cooldown_poll_seconds'], remaining))
            sample = provider.sample()
            polls += 1

    def begin(self):
        if self.observer is not None:
            self.observer.assert_alive()
        self.events['measured_start_bracket'] = self.stamp()

    def end(self, start_ns, end_ns):
        self.events['measured_end_bracket'] = self.stamp()
        self.events['runner_window'] = {'clock': 'perf_counter_ns', 'start_ns': start_ns,
                                        'end_ns': end_ns, 'duration_ns': end_ns-start_ns}
        if self.observer is not None:
            self.observer.assert_alive()


def worker(job: dict, *, run_once=None, provider=None, system=None, observer_factory=Observer,
           check=preflight, sleep=time.sleep, clock=time.monotonic) -> dict:
    """One fresh process per attempt; dependencies injectable for fixture tests."""
    folder = Path(job['directory'])
    config, entry = job['config'], job['entry']
    observer = None
    boundaries = None
    record = {'schema_version': '1.0', 'result_type': 'observer_pilot_attempt',
              'campaign_id': job['campaign_id'], 'run_id': job['run_id'], **entry,
              'status': 'aborted', 'reason': None, 'result_file': None}
    try:
        for filename, expected in job['input_hashes'].items():
            if digest(Path(filename)) != expected:
                raise ValueError(f'Pinned input changed: {filename}')
        binary = Path(job['binary'])
        record['preflight'] = check(binary, job['lock'])  # Both conditions reject an existing observer.
        if entry['condition'] == 'observer_on':
            observer = observer_factory(binary, folder/'observer', startup_seconds=config['observer_startup_seconds'],
                                        stop_seconds=config['observer_stop_seconds'], isolated_session=False)
        boundaries = Boundaries(observer, clock=clock, sleep=sleep)
        if run_once is None:
            from energy_benchmark.benchmark.real_data import run_real_data
            run_once = run_real_data
        if provider is None:
            from energy_benchmark.telemetry.raspberry_pi import RaspberryPiTelemetryProvider
            provider = RaspberryPiTelemetryProvider()
        if system is None:
            from energy_benchmark.telemetry.system_info import SystemInfoCollector
            system = SystemInfoCollector().collect()
        from energy_benchmark.benchmark.real_data import RealDataConfig
        paths = {key: Path(value) for key, value in job['paths'].items()}
        result = run_once(RealDataConfig(batch_size=config['batch_size'],
                warmup=config['warmup_images']//config['batch_size'],
                iterations=config['panel_images']//config['batch_size']*config['panel_cycles'],
                threads=config['threads'], device='cpu', environment_label=config['environment_label']),
                paths['checkpoint'], paths['checkpoint_audit'], paths['manifest'], paths['binding'],
                paths['dataset_root'], provider, system,
                before_warmup=lambda: boundaries.gate(provider, config, entry['sequence_index']==1),
                panel_images=config['panel_images'], before_measured=boundaries.begin, after_measured=boundaries.end)
        result['run_id'] = job['run_id']
        result_path = folder/'inference.json'
        save(result_path, result)
        record['result_file'] = str(result_path)
        record['statistics'] = result['statistics']
        record['dataset'] = result['dataset']
        record['checkpoint_sha256'] = result['runtime_metadata']['checkpoint_sha256']
        record['work'] = [sample for batch in result['batches'] for sample in batch['sample_ids']]
        record['telemetry'] = result['telemetry']
        record['status'] = 'completed'
    except (Exception, KeyboardInterrupt) as error:
        record['reason'] = str(error) or type(error).__name__
        if isinstance(error, CooldownAborted):
            record['failed_cooldown'] = asdict(error.outcome)
    finally:
        if observer is not None:
            observer.close()
            sidecar = observer.sidecar(run_id=job['run_id'], purpose='observer_overhead_pilot')
            save(folder/'observer.json', sidecar)
            record['observer_file'] = str(folder/'observer.json')
            if boundaries is not None and 'measured_end_bracket' in boundaries.events:
                start = datetime.fromisoformat(boundaries.events['measured_start_bracket']['utc'])
                end = datetime.fromisoformat(boundaries.events['measured_end_bracket']['utc'])
                stamps = (sidecar.get('csv_quality') or {}).get('timestamps_utc', [])
                record['observer_window_diagnostic'] = {
                    'csv_timestamps_between_outer_brackets': sum(start <= datetime.fromisoformat(t) <= end for t in stamps),
                    'exact_sample_coverage_available': False,
                    'note': 'Second-resolution write timestamps; not internal sample boundaries or exact inference coverage.'}

            if sidecar['status'] != 'completed':
                record['status'], record['reason'] = 'aborted', record['reason'] or sidecar['reason']
        if boundaries is not None:
            record['boundaries'] = boundaries.events
            record['settling_actual_s'] = boundaries.settling_actual_s
            record['cooldown_admission'] = boundaries.cooldown
        save(folder/'attempt.json', record)
    return record


def paired_summary(attempts: list[dict]) -> list[dict]:
    groups = {}
    for attempt in attempts:
        groups.setdefault(attempt['pair_id'], []).append(attempt)
    pairs = []
    for pair_id, runs in groups.items():
        pair = {'pair_id': pair_id, 'model': runs[0]['model'], 'status': 'incomplete',
                'run_ids': [r['run_id'] for r in runs]}
        conditions = {r['condition']: r for r in runs}
        if len(runs) == 2 and set(conditions) == {'observer_on', 'observer_off'} and all(r['status']=='completed' for r in runs):
            off, on = conditions['observer_off'], conditions['observer_on']
            if any(off[key] != on[key] for key in ('work', 'checkpoint_sha256', 'dataset')):
                pair.update(status='invalid', reason='Paired workload or model identity differs')
            else:
                pair['status'] = 'completed'
                for metric in ('wall_clock_measured_duration_s', 'mean_latency_ms', 'pipeline_images_per_s'):
                    a, b = off['statistics'][metric], on['statistics'][metric]
                    if not all(math.isfinite(x) and x > 0 for x in (a,b)):
                        pair.update(status='invalid', reason='Nonpositive or nonfinite paired metric')
                        break
                    pair[metric] = {'off': a, 'on': b, 'change_percentage': 100*(b/a-1)}
        pairs.append(pair)
    return pairs


def launch_worker(path: Path, timeout: float, *, module: str = "energy_benchmark.benchmark.observer_pilot") -> None:
    """SIGINT permits worker cleanup on interruption/timeout; bounded escalation."""
    with (path.parent/'worker.stdout.log').open('xb') as stdout, (path.parent/'worker.stderr.log').open('xb') as stderr:
        child = subprocess.Popen([sys.executable, '-m', module, '--worker', str(path)],
                                 stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            code = child.wait(timeout=timeout)
            if code:
                raise RuntimeError(f'Worker exited with status {code}; see worker logs')
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                os.killpg(child.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait(timeout=3)
            raise


def configuration_lock() -> Path:
    """Resolve the reviewed lock from the source tree or the installed user's working copy."""
    relative = Path('configs/powerjoular.lock.json')
    source = ROOT / 'src/energy_benchmark/benchmark/observer_pilot.py'
    root = ROOT if source.resolve() == Path(__file__).resolve() else Path.cwd()
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(f'Missing {relative}. Run from the verified software root.')
    if path.resolve() != path or digest(path) != '49fa2da1afed2f8012fbe6665d2634111303cd1dd299ac5bbbe092722d50a7bd':
        raise ValueError('Unexpected PowerJoular configuration lock path or SHA-256')
    return path


def campaign(config_path: Path, *, execute=False, launch=launch_worker) -> dict:
    config_path = config_path.resolve()
    config = yaml.safe_load(config_path.read_text())
    plan = build_plan(config)
    source = (config_path.parent/config['source_config']).resolve()
    values = yaml.safe_load(source.read_text())
    paths = {key: str((source.parent/values[key]).resolve()) for key in
             ('checkpoint_root','checkpoint_audit','manifest','binding','dataset_root','output_directory')}
    lock_path = configuration_lock()
    lock = json.loads(lock_path.read_text())
    binary = (lock_path.parent/lock['binary_path']).resolve()
    inputs = {str(p): digest(p) for p in [config_path, source, lock_path,
              Path(paths['checkpoint_audit']), Path(paths['manifest']), Path(paths['binding'])]}
    for model in config['models']:
        p = Path(paths['checkpoint_root'])/model/'best_checkpoint.pt'
        inputs[str(p)] = digest(p)
    if not execute:
        return {**plan, 'input_hashes': inputs, 'paths': paths, 'status': 'planned_only'}
    out = Path(paths['output_directory'])
    for key in ('checkpoint_root','dataset_root'):
        if out.is_relative_to(Path(paths[key])):
            raise ValueError('Output cannot be inside models/dataset')
    campaign_id = uuid4().hex
    folder = out/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'_observer_pilot_'+campaign_id)
    folder.mkdir(parents=True, exist_ok=False)
    summary = {'schema_version':'1.0','result_type':'observer_overhead_pilot', 'campaign_id':campaign_id,
               'status':'running','config':config,'input_hashes':inputs,'lock':lock,
               'execution_order':plan['schedule'],'attempts':[], 'pairs':[],
               'measurement_note':'Boundary telemetry is not an interval average; no energy integration. Signed effects are development diagnostics, not accuracy validation.'}
    save(folder/'plan.json', {**summary, 'paths':paths})
    try:
        for entry in plan['schedule']:
            attempt_dir = folder/f"{entry['sequence_index']:02d}_{entry['model']}_{entry['condition']}"
            attempt_dir.mkdir()
            job = {'campaign_id':campaign_id,'run_id':uuid4().hex,'directory':str(attempt_dir),
                   'config':config,'entry':entry,'lock':lock,'binary':str(binary),'input_hashes':inputs,
                   'paths':{**paths,'checkpoint':str(Path(paths['checkpoint_root'])/entry['model']/'best_checkpoint.pt')}}
            path = attempt_dir/'job.json'
            save(path,job)
            logging.info('Observer pilot %d/%d: %s %s',entry['sequence_index'],len(plan['schedule']),entry['model'],entry['condition'])
            try:
                launch(path, config['worker_timeout_seconds'])
                record = json.loads((attempt_dir/'attempt.json').read_text())
            except (Exception, KeyboardInterrupt) as error:
                record = json.loads((attempt_dir/'attempt.json').read_text()) if (attempt_dir/'attempt.json').exists() else {**entry,'run_id':job['run_id']}
                record['worker_error'] = str(error) or type(error).__name__
                record.update(status='aborted', reason=record.get('reason') or record['worker_error'])
            summary['attempts'].append(record)
            if record['status'] != 'completed':
                break
        summary['pairs'] = paired_summary(summary['attempts'])
        summary['completed_run_count'] = sum(a['status']=='completed' for a in summary['attempts'])
        summary['aborted_run_count'] = sum(a['status']!='completed' for a in summary['attempts'])
        summary['not_run_count'] = len(plan['schedule'])-len(summary['attempts'])
        summary['status'] = 'completed' if summary['completed_run_count']==len(plan['schedule']) and all(p['status']=='completed' for p in summary['pairs']) else 'aborted'
    except (Exception, KeyboardInterrupt) as error:
        summary['status'] = 'aborted'
        summary['reason'] = str(error) or type(error).__name__
    finally:
        save(folder/'summary.json',summary)
    return {'summary_file':str(folder/'summary.json'), 'status':summary['status'],
            **{k:summary.get(k,0) for k in ('completed_run_count','aborted_run_count','not_run_count')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/observer_pilot.yaml')
    parser.add_argument('--run', action='store_true', help='Run the eight-attempt CPU overhead pilot')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    if args.worker:
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        result = worker(json.loads(args.worker.read_text()))
        return 0 if result['status']=='completed' else 1
    try:
        result = campaign(args.config, execute=args.run)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result,indent=2,allow_nan=False))
    return 1 if result['status']=='aborted' else 0


if __name__ == '__main__':
    raise SystemExit(main())
