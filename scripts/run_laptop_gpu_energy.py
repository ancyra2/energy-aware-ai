"""Opt-in owner-run GPU instrument readiness; no interval polling or campaign."""
import argparse
from dataclasses import asdict
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import platform
import time

import yaml

from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter, account_gpu_energy
from energy_benchmark.results.writer import write_document
from run_laptop_smoke import UnvalidatedLaptopTelemetry, resolve_model

ROOT = Path(__file__).resolve().parents[1]


class GpuBoundaryRecorder(UnvalidatedLaptopTelemetry):
    """GPU temperature stays separate from the CPU-only telemetry schema."""
    def __init__(self, counter):
        self.counter = counter
        self.count = 0
        self.start = self.end = None
        self.energy_error = None
        self.boundaries = []

    def sample(self):
        if self.count == 2:
            try:
                self.end = self.counter.read()
            except (OSError, ValueError) as error:
                self.energy_error = f'{type(error).__name__}: {error}'
        self.count += 1
        before = time.perf_counter_ns()
        try:
            temperature, reason = self.counter.temperature(), None
        except (OSError, ValueError) as error:
            temperature, reason = None, f'{type(error).__name__}: {error}'
        self.boundaries.append(dict(gpu_temperature_c=temperature, reason=reason,
            read_before_ns=before, read_after_ns=time.perf_counter_ns()))
        return super().sample()

    def start_energy(self):
        self.start = self.counter.read()


def run(root=ROOT, *, execute=False):
    path = root/'configs/laptop_gpu_energy_readiness.yaml'
    config = yaml.safe_load(path.read_text())
    for key in ('batch_size','threads','warmup_images','panel_images','panel_cycles'):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    batch = config['batch_size']
    if batch not in (1,2,4) or config['warmup_images'] % batch or config['panel_images'] % batch:
        raise ValueError('Requires exact equal-image batch 1/2/4 workload')
    plan = dict(status='plan_only', device='cuda', **config,
        measured_images=config['panel_images']*config['panel_cycles'],
        thermal_admission='none', cooldown_waiting=False, continuous_polling=False,
        full_campaign=False)
    if not execute:
        return plan
    plan['status'] = 'resolved_readiness_plan'
    directory = root/config['output_directory']
    started = datetime.now(UTC).isoformat()
    counter = telemetry = None
    bounds = []
    hashes = {}
    inference_started = False
    old = None
    try:
        if platform.system() != 'Linux' or platform.machine() not in ('x86_64','AMD64'):
            raise ValueError('Requires native Linux x86_64')
        import torch
        from energy_benchmark.benchmark.real_data import RealDataConfig, run_real_data
        from energy_benchmark.results.real_data import write_real_result
        from energy_benchmark.telemetry.system_info import SystemInfoCollector
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError('Requires exactly one available CUDA GPU; no CPU fallback')
        if torch.cuda.get_device_name(0) != config['expected_gpu_name']:
            raise ValueError('Unexpected CUDA device name')
        runtime_path = root/'configs/laptop_smoke.yaml'
        runtime = yaml.safe_load(runtime_path.read_text())
        if runtime['precision_policy'] != dict(dtype='float32', autocast=False,
                cuda_matmul_allow_tf32=False, cudnn_allow_tf32=False,
                cudnn_benchmark=False, cudnn_deterministic=False):
            raise ValueError('Unexpected FP32 precision policy')
        checkpoint, audit = resolve_model(root, runtime, config['model'])
        sources = [path, runtime_path, audit, root/'scripts/run_laptop_gpu_energy.py',
            root/'scripts/run_laptop_smoke.py', root/'src/energy_benchmark/measurement/nvidia_nvml.py',
            root/'src/energy_benchmark/benchmark/real_data.py']
        hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        counter = NvidiaCounter(config['expected_gpu_name'])
        counter.read()  # Fail before loading a checkpoint if the source is unsupported.
        telemetry = GpuBoundaryRecorder(counter)
        cfg = RealDataConfig(batch_size=batch, warmup=config['warmup_images']//batch,
            iterations=config['panel_images']//batch*config['panel_cycles'], threads=config['threads'],
            device='cuda', environment_label=config['environment_label'])
        old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
               torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        with torch.autocast(device_type='cuda', enabled=False):
            inference_started = True
            result = run_real_data(cfg, checkpoint, audit, root/runtime['manifest'],
                root/runtime['binding'], root/runtime['dataset_root'], telemetry,
                SystemInfoCollector().collect(), before_measured=telemetry.start_energy,
                after_measured=lambda a,b: bounds.extend([a,b]), panel_images=config['panel_images'])
        # Inference is published before any source-accounting validation can fail.
        json_path, csv_path = write_real_result(result, directory)
        if telemetry.count != 3 or telemetry.start is None or len(bounds) != 2:
            raise ValueError(f'Unexpected callback lifecycle; inference retained: {json_path}')
        if result['statistics']['measured_images'] != plan['measured_images']:
            raise ValueError(f'Unexpected image denominator; inference retained: {json_path}')
        if telemetry.end is None:
            energy = dict(status='unavailable', energy_j=None, energy_j_per_processed_image=None,
                reason=telemetry.energy_error, start=asdict(telemetry.start), end=None)
        else:
            energy = account_gpu_energy(telemetry.start, telemetry.end, *bounds,
                                        result['statistics']['measured_images'])
        temperatures = [b['gpu_temperature_c'] for b in telemetry.boundaries]
        status = ('energy_unavailable' if energy['energy_j'] is None else
                  'temperature_unavailable' if any(t is None for t in temperatures) else 'completed')
        record = dict(schema_version='1.0', result_type='laptop_gpu_energy_readiness',
            status=status, plan=plan, inference_run_id=result['run_id'], inference_json=str(json_path),
            inference_csv=str(csv_path), energy=energy, gpu_temperature_boundaries=telemetry.boundaries,
            source_hashes=hashes, gpu_identity=dict(name=counter.name, uuid=counter.uuid, driver=counter.driver),
            limitations=['Development instrument readiness only; observer perturbation remains unvalidated.',
                'NVML counter window brackets the synchronized pipeline, not forward-only work.',
                'Device/background GPU activity is included; no process-exclusive or whole-laptop claim.',
                'No physical calibration, idle subtraction, counter-window correction or Pi-label equivalence.',
                'No in-loop polling; counter update latency remains unknown; retain all outcomes.'])
        sidecar = write_document(record, directory, started, 'gpu_energy')
        return dict(status=status, result_file=str(json_path), energy_file=str(sidecar), energy=energy,
                    statistics=result['statistics'], gpu_temperatures_c=temperatures)
    except Exception as error:
        failure = dict(schema_version='1.0', result_type='laptop_gpu_energy_readiness', status='aborted',
            reason=f'{type(error).__name__}: {error}', plan=plan, source_hashes=hashes,
            inference_may_have_started=inference_started, pipeline_anchors_ns=bounds,
            start=asdict(telemetry.start) if telemetry and telemetry.start else None,
            end=asdict(telemetry.end) if telemetry and telemetry.end else None,
            gpu_temperature_boundaries=telemetry.boundaries if telemetry else [])
        failed = write_document(failure, directory, started, 'aborted')
        raise RuntimeError(f'GPU readiness aborted; evidence retained: {failed}') from error
    finally:
        if old is not None:
            (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) = old
        if counter is not None:
            counter.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    print(json.dumps(run(execute=parser.parse_args().run), indent=2, allow_nan=False))
