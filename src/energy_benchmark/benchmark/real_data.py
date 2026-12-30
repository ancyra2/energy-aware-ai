"""Fixed-checkpoint FP32 real-image inference, without training or energy."""
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import json
import logging
from pathlib import Path
import time
from uuid import uuid4

from energy_benchmark.benchmark.statistics import summarize
from energy_benchmark.data.test_images import TestImages
from energy_benchmark.models.checkpoint import load_checkpoint

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RealDataConfig:
    batch_size: int = 1
    warmup: int = 1
    iterations: int = 3
    threads: int = 4
    device: str = 'cpu'
    environment_label: str = 'development-smoke'

    def __post_init__(self):
        for name in ('batch_size', 'iterations', 'threads'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if type(self.warmup) is not int or self.warmup < 0:
            raise ValueError('warmup must be a nonnegative integer')
        if self.device not in ('cpu', 'cuda'):
            raise ValueError('device must be cpu or cuda')
        if not isinstance(self.environment_label, str) or not self.environment_label.strip():
            raise ValueError('environment_label must be nonempty')


def run_real_data(config: RealDataConfig, checkpoint: Path, checkpoint_audit: Path,
                  manifest: Path, binding: Path, root: Path, telemetry, system_metadata,
                  *, clock_ns=time.perf_counter_ns, before_warmup=None, panel_images: int | None = None,
                  before_measured=None, after_measured=None) -> dict:
    import torch
    import torchvision
    import PIL

    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(config.threads)
        loaded = load_checkpoint(checkpoint, device=config.device)
        reference = json.loads(checkpoint_audit.read_text())
        expected = [r for r in reference['checkpoints']
                    if r['training_metadata']['model_name'] == loaded.metadata['model_name']]
        if len(expected) != 1 or expected[0]['sha256'] != loaded.sha256:
            raise ValueError('Checkpoint differs from accepted fixed-model audit')
        images = TestImages(manifest, binding, root, loaded.metadata)
        # The two independently accepted records must refer to the same split.
        if reference['split']['sha256'] != images.split_sha256:
            raise ValueError('Checkpoint audit and image manifest use different splits')
        full_test_count = len(images.samples)
        if panel_images is not None:
            if type(panel_images) is not int or not 0 < panel_images <= full_test_count:
                raise ValueError('panel_images must be within the test set')
            images.samples = images.samples[:panel_images]
        if config.batch_size > len(images.samples):
            raise ValueError('batch_size exceeds test set size')
        model = loaded.model.float().eval()
        snapshots = []

        def capture(phase):
            sample = telemetry.sample()
            snapshots.append({'phase': phase, 'snapshot': asdict(sample),
                              'capabilities': {k: asdict(v) for k, v in telemetry.capabilities.items()}})

        def sync():
            if config.device == 'cuda':
                torch.cuda.synchronize()

        def prepare(position):
            start = clock_ns()
            inputs, ids = images.batch(position, config.batch_size)
            prepared = clock_ns()
            inputs = inputs.to(config.device, dtype=torch.float32)
            sync()
            ready = clock_ns()
            return inputs, ids, prepared - start, ready - prepared

        started = datetime.now(UTC).isoformat()
        records = []
        logger.info('Real-image %s: device=%s batch=%d warmup=%d iterations=%d',
                    loaded.metadata['model_name'], config.device, config.batch_size, config.warmup, config.iterations)
        cooldown = None
        with torch.inference_mode():
            if before_warmup is None:
                capture('before_warmup')
            else:
                outcome = before_warmup()
                cooldown = asdict(outcome.record)
                snapshots.extend([asdict(outcome.before), asdict(outcome.final)])
            position = 0
            for _ in range(config.warmup):
                inputs, ids, _, _ = prepare(position)
                output = model(inputs)
                sync()
                position = (position + len(ids)) % len(images.samples)
                del output, inputs
            capture('after_warmup')
            # Measured traversal always restarts from saved test position zero.
            position = 0
            if before_measured is not None:
                before_measured()
            window_start = clock_ns()
            for index in range(config.iterations):
                inputs, ids, prep_ns, transfer_ns = prepare(position)
                begin = clock_ns()
                output = model(inputs)
                sync()
                end = clock_ns()
                if tuple(output.shape) != (len(ids), loaded.metadata['num_classes']):
                    raise ValueError('Unexpected classifier output shape')
                records.append({'iteration': index + 1, 'test_start_position': position,
                                'sample_ids': ids, 'batch_size_actual': len(ids),
                                'preparation_ns': prep_ns, 'transfer_ns': transfer_ns,
                                'forward_latency_ns': end - begin})
                position = (position + len(ids)) % len(images.samples)
                del output, inputs
            window_end = clock_ns()
            capture('after_measured')
            if after_measured is not None:
                after_measured(window_start, window_end)
        latencies = tuple(r['forward_latency_ns'] for r in records)
        summed = sum(latencies)
        wall = window_end - window_start
        statistics = asdict(summarize(latencies, wall, 1))
        # Generic statistics assumes full batches; real data may have a partial batch.
        statistics.pop('throughput_samples_per_s')
        statistics.pop('throughput_inferences_per_s')
        count = sum(r['batch_size_actual'] for r in records)
        statistics.update(measured_images=count, measured_batches=len(records),
                          pipeline_batches_per_s=len(records)*1e9/wall,
                          pipeline_images_per_s=count*1e9/wall,
                          forward_batches_per_s=len(records)*1e9/summed,
                          forward_images_per_s=count*1e9/summed,
                          preparation_duration_s=sum(r['preparation_ns'] for r in records)/1e9,
                          transfer_duration_s=sum(r['transfer_ns'] for r in records)/1e9)
        return {'schema_version': '1.1', 'result_type': 'checkpoint_image_inference',
                'status': 'completed', 'run_id': uuid4().hex, 'started_at_utc': started,
                'runtime_metadata': {'system': asdict(system_metadata),
                    'torch_version': str(torch.__version__), 'torchvision_version': str(torchvision.__version__),
                    'pillow_version': PIL.__version__, 'torch_num_threads': torch.get_num_threads(),
                    'torch_num_interop_threads': torch.get_num_interop_threads(),
                    'device': config.device, 'device_name': torch.cuda.get_device_name() if config.device == 'cuda' else 'cpu',
                    'dtype': 'float32', 'autocast': False,
                    'cuda_version': torch.version.cuda, 'cudnn_version': torch.backends.cudnn.version(),
                    'cudnn_benchmark': torch.backends.cudnn.benchmark,
                    'cudnn_deterministic': torch.backends.cudnn.deterministic,
                    'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                    'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
                    'float32_matmul_precision': torch.get_float32_matmul_precision(),
                    'model_name': loaded.metadata['model_name'], 'checkpoint_sha256': loaded.sha256,
                    'parameter_count': loaded.metadata['parameter_count'], 'config': asdict(config),
                    'input_shape_requested': [config.batch_size,3,loaded.metadata['image_size'],loaded.metadata['image_size']]},
                'training_metadata': loaded.metadata,
                'dataset': {'manifest_sha256': images.manifest_sha256, 'assignment_sha256': images.assignment_sha256,
                            'split_sha256': images.split_sha256, 'test_images': full_test_count,
                            'panel_images': len(images.samples),
                            'panel_sample_ids': [s['sample_id'] for s in images.samples],
                            'unique_measured_images': len({s for r in records for s in r['sample_ids']}),
                            'completed_test_cycles': count // full_test_count if panel_images is None else None,
                            'completed_panel_cycles': count // len(images.samples),
                            'partial_final_batch_policy': 'retain', 'order': 'saved test order, cycle on exhaustion'},
                'preprocessing': {'resize': [loaded.metadata['image_size']]*2, 'interpolation': 'bilinear',
                                  'antialias': True, 'crop': None, 'mean': loaded.metadata['imagenet_mean'],
                                  'std': loaded.metadata['imagenet_std'], 'input': 'PIL RGB -> float32 CHW / 255'},
                'statistics': statistics, 'batches': records, 'telemetry': snapshots, 'cooldown': cooldown,
                'measurement_notes': [
                    'Forward latency is batch latency; CUDA includes host launch and completion synchronization.',
                    'Pipeline wall includes file read, SHA256 check, decode, transform, stack, transfer and loop overhead.',
                    'Residual overhead is wall minus summed forwards; it includes useful input preparation work.',
                    'Forward throughput excludes data preparation and transfer; pipeline throughput includes them.',
                    'CPU frequency/utilization snapshots are boundary observations, not measured-interval averages.',
                    'Imported Colab accuracy/F1 are not locally reproduced accuracy; this run does not evaluate accuracy.',
                    'Short prefixes and warm filesystem caches are development diagnostics, not final campaign evidence.']}
    finally:
        torch.set_num_threads(previous_threads)
