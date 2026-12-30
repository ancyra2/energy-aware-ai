"""Opt-in single CPU diagnostic; no sampling inside the measured image loop."""
import argparse
from dataclasses import asdict
from datetime import UTC, datetime
import json
from pathlib import Path
import platform

import yaml

from energy_benchmark.measurement.intel_rapl import IntelPackageCounter, account_package_energy
from energy_benchmark.telemetry.intel import IntelTemperatureTelemetry
from energy_benchmark.results.writer import write_document

ROOT = Path(__file__).resolve().parents[1]


class BoundaryRecorder(IntelTemperatureTelemetry):
    """Third snapshot reads RAPL before reading any end temperatures."""
    def __init__(self, counter, **kwargs):
        super().__init__(**kwargs)
        self.counter, self.count = counter, 0
        self.start = self.end = None
        self.energy_error = None
        self.temperature_boundaries = []

    def sample(self):
        if self.count == 2:
            try:
                self.end = self.counter.read()
            except (OSError, ValueError) as error:
                self.energy_error = f'{type(error).__name__}: {error}'
        self.count += 1
        value = super().sample()
        self.temperature_boundaries.append({'timestamp_monotonic_s': value.timestamp_monotonic_s,
            'channels': list(self.latest_channels), 'errors': list(self.latest_errors)})
        return value

    def start_energy(self):
        self.start = self.counter.read()


def run(root=ROOT, *, execute=False):
    config_path = root / 'configs/laptop_cpu_energy_readiness.yaml'
    config = yaml.safe_load(config_path.read_text())
    plan = {'status': 'plan_only', 'device': 'cpu', **config,
            'measured_images': config['panel_images'] * config['panel_cycles'],
            'thermal_admission': 'none; readiness only', 'full_campaign': False}
    if not execute:
        return plan
    plan['status'] = 'resolved_readiness_plan'
    if platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'AMD64'):
        raise ValueError('Requires native Linux x86_64')
    # Only import inference libraries after an explicit --run.
    import torch
    from run_laptop_smoke import resolve_model
    from energy_benchmark.benchmark.real_data import RealDataConfig, run_real_data
    from energy_benchmark.telemetry.system_info import SystemInfoCollector
    from energy_benchmark.results.real_data import write_real_result
    import hashlib

    runtime_config_path = root / 'configs/laptop_smoke.yaml'
    runtime = yaml.safe_load(runtime_config_path.read_text())
    checkpoint, audit = resolve_model(root, runtime, config['model'])
    counter = IntelPackageCounter(config['rapl_zone'])
    counter.read()  # Fail before loading a model if access/domain is unavailable.
    telemetry = BoundaryRecorder(counter)
    initial = IntelTemperatureTelemetry().sample()
    if initial.cpu_temperature_c is None:
        raise ValueError('CPU package temperature unavailable; readiness fails closed')
    batch = config['batch_size']
    if batch not in (1, 2, 4) or config['warmup_images'] % batch or config['panel_images'] % batch:
        raise ValueError('Only exact equal-image batch 1/2/4 workload is supported')
    cfg = RealDataConfig(batch_size=batch, warmup=config['warmup_images'] // batch,
                         iterations=config['panel_images'] // batch * config['panel_cycles'],
                         threads=config['threads'], device='cpu',
                         environment_label=config['environment_label'])
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
           torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    if runtime['precision_policy'] != {'dtype': 'float32', 'autocast': False,
            'cuda_matmul_allow_tf32': False, 'cudnn_allow_tf32': False,
            'cudnn_benchmark': False, 'cudnn_deterministic': False}:
        raise ValueError('Unexpected readiness precision policy')
    bounds = []
    source_paths = [config_path, runtime_config_path, root / 'scripts/run_laptop_cpu_energy.py', audit,
        root / 'src/energy_benchmark/measurement/intel_rapl.py',
        root / 'src/energy_benchmark/telemetry/intel.py',
        root / 'src/energy_benchmark/benchmark/real_data.py']
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    started = datetime.now(UTC).isoformat()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        with torch.autocast(device_type='cpu', enabled=False):
            result = run_real_data(cfg, checkpoint, audit, root / runtime['manifest'],
                root / runtime['binding'], root / runtime['dataset_root'], telemetry,
                SystemInfoCollector().collect(), before_measured=telemetry.start_energy,
                after_measured=lambda start, end: bounds.extend([start, end]),
                panel_images=config['panel_images'])
    except Exception as error:
        # Preserve raw endpoints/sensor records even when a workload aborts.
        failure = {'schema_version': '1.0', 'result_type': 'laptop_cpu_energy_readiness',
            'status': 'aborted', 'reason': f'{type(error).__name__}: {error}', 'plan': plan,
            'start': asdict(telemetry.start) if telemetry.start else None,
            'end': asdict(telemetry.end) if telemetry.end else None,
            'temperature_boundaries': telemetry.temperature_boundaries, 'source_hashes': hashes}
        path = write_document(failure, root / config['output_directory'], started, 'aborted')
        raise RuntimeError(f'Readiness aborted; evidence retained: {path}') from error
    finally:
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
         torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) = old
        telemetry.close()
    directory = root / config['output_directory']
    json_path, csv_path = write_real_result(result, directory)
    if telemetry.count != 3 or len(bounds) != 2 or telemetry.start is None:
        raise RuntimeError(f'Unexpected callback lifecycle; inference retained: {json_path}')
    if telemetry.end is None:
        energy = {'status': 'unavailable', 'reason': telemetry.energy_error,
                  'energy_j': None, 'start': asdict(telemetry.start)}
    else:
        energy = account_package_energy(telemetry.start, telemetry.end, *bounds,
                                        result['statistics']['measured_images'])
    temperatures = [r['snapshot']['cpu_temperature_c'] for r in result['telemetry']]
    status = ('energy_unavailable' if energy['energy_j'] is None else
              'temperature_unavailable' if any(t is None for t in temperatures) else 'completed')
    record = {'schema_version': '1.0', 'result_type': 'laptop_cpu_energy_readiness',
        'status': status,
        'inference_run_id': result['run_id'], 'inference_json': str(json_path),
        'inference_csv': str(csv_path), 'plan': plan, 'energy': energy,
        'temperature_boundaries': telemetry.temperature_boundaries, 'source_hashes': hashes,
        'limitations': ['Development readiness, no thermal admission or final comparison.',
            'Package counter covers background CPU activity, not only this process.',
            'Counter window brackets pipeline; boundary gap is retained, not energy-corrected.',
            'No average power, physical calibration, idle correction or Pi-equivalence claim.',
            'No measured-interval polling; source update latency and overhead remain unvalidated.']}
    sidecar = write_document(record, directory, started, 'package_energy')
    return {'status': record['status'], 'result_file': str(json_path), 'energy_file': str(sidecar),
            'energy': energy, 'statistics': result['statistics'],
            'package_temperatures_c': temperatures}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(execute=args.run), indent=2, allow_nan=False))
