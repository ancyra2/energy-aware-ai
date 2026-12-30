"""Full held-out classification evaluation, separate from timing experiments."""
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import json
import logging
from pathlib import Path
from uuid import uuid4

from energy_benchmark.data.test_images import TestImages
from energy_benchmark.models.checkpoint import load_checkpoint

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AccuracyConfig:
    batch_size: int = 1
    threads: int = 4
    device: str = 'cpu'
    environment_label: str = 'accuracy-validation'

    def __post_init__(self):
        for name in ('batch_size', 'threads'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if self.device not in ('cpu', 'cuda'):
            raise ValueError('device must be cpu or cuda')
        if not isinstance(self.environment_label, str) or not self.environment_label.strip():
            raise ValueError('environment_label must be nonempty')


def classification_metrics(matrix: list[list[int]], classes: list[str]) -> dict:
    """Rows=true, columns=predicted; macro over all classes; zero division -> 0."""
    n = len(classes)
    if (not n or len(matrix) != n or any(len(row) != n for row in matrix)
            or any(type(v) is not int or v < 0 for row in matrix for v in row)):
        raise ValueError('Invalid confusion matrix')
    total = sum(map(sum, matrix))
    if total == 0:
        raise ValueError('No evaluated samples')
    rows = []
    for i, name in enumerate(classes):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        rows.append({'class_name': name, 'support': support,
                     'precision': tp / predicted if predicted else 0.0,
                     'recall': tp / support if support else 0.0,
                     'f1': 2 * tp / (support + predicted) if support + predicted else 0.0})
    return {'evaluated_images': total, 'correct_images': sum(matrix[i][i] for i in range(n)),
            'accuracy': sum(matrix[i][i] for i in range(n)) / total,
            'macro_f1': sum(row['f1'] for row in rows) / n,
            'per_class': rows, 'confusion_matrix': matrix,
            'confusion_matrix_axes': 'rows=true, columns=predicted',
            'zero_division': 0}


def evaluate_accuracy(config: AccuracyConfig, checkpoint: Path, checkpoint_audit: Path,
                      manifest: Path, binding: Path, root: Path, system_metadata) -> dict:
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
        if reference['split']['sha256'] != images.split_sha256:
            raise ValueError('Checkpoint audit and image manifest use different splits')
        model = loaded.model.float().eval()
        classes = loaded.metadata['class_names']
        matrix = [[0] * len(classes) for _ in classes]
        predictions = []
        started = datetime.now(UTC).isoformat()
        total = len(images.samples)
        logger.info('Accuracy %s: %d test images, device=%s, batch=%d, no training',
                    loaded.metadata['model_name'], total, config.device, config.batch_size)
        next_progress = 500
        # Explicitly disable inherited autocast as well: this command evaluates FP32 storage.
        with torch.inference_mode(), torch.autocast(device_type=config.device, enabled=False):
            for start in range(0, total, config.batch_size):
                inputs, ids = images.batch(start, config.batch_size)
                logits = model(inputs.to(config.device, dtype=torch.float32))
                if tuple(logits.shape) != (len(ids), len(classes)) or not torch.isfinite(logits).all().item():
                    raise ValueError('Invalid/non-finite classifier output')
                labels = logits.argmax(dim=1).cpu().tolist()
                for offset, (sample_id, predicted) in enumerate(zip(ids, labels)):
                    sample = images.samples[start + offset]
                    true = sample['class_index']
                    if type(true) is not int or not 0 <= true < len(classes) or classes[true] != sample['class_name']:
                        raise ValueError('Invalid manifest target label')
                    matrix[true][predicted] += 1
                    predictions.append({'sample_id': sample_id, 'test_position': start + offset,
                                        'target': true, 'prediction': predicted})
                del inputs, logits
                done = len(predictions)
                if done >= next_progress or done == total:
                    logger.info('Accuracy progress: %d/%d images', done, total)
                    next_progress = (done // 500 + 1) * 500
        metrics = classification_metrics(matrix, classes)
        if metrics['evaluated_images'] != total or len({p['sample_id'] for p in predictions}) != total:
            raise ValueError('Test coverage is not exactly once')
        return {'schema_version': '1.0', 'result_type': 'checkpoint_accuracy', 'status': 'completed',
                'run_id': uuid4().hex, 'started_at_utc': started,
                'runtime_metadata': {'system': asdict(system_metadata), 'config': asdict(config),
                    'model_name': loaded.metadata['model_name'], 'checkpoint_sha256': loaded.sha256,
                    'torch_version': str(torch.__version__), 'torchvision_version': str(torchvision.__version__),
                    'pillow_version': PIL.__version__, 'device': config.device,
                    'device_name': torch.cuda.get_device_name() if config.device == 'cuda' else 'cpu',
                    'dtype': 'float32', 'autocast': False, 'torch_num_threads': torch.get_num_threads(),
                    'torch_num_interop_threads': torch.get_num_interop_threads(),
                    'cuda_version': torch.version.cuda, 'cudnn_version': torch.backends.cudnn.version(),
                    'cudnn_benchmark': torch.backends.cudnn.benchmark,
                    'cudnn_deterministic': torch.backends.cudnn.deterministic,
                    'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                    'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
                    'float32_matmul_precision': torch.get_float32_matmul_precision()},
                'dataset': {'manifest_sha256': images.manifest_sha256, 'assignment_sha256': images.assignment_sha256,
                            'split_sha256': images.split_sha256, 'test_images': total,
                            'coverage': 'each test image exactly once; final partial batch retained'},
                'preprocessing': {'image_size': loaded.metadata['image_size'], 'interpolation': 'bilinear',
                                  'antialias': True, 'crop': None, 'input': 'PIL RGB -> float32 CHW / 255',
                                  'mean': loaded.metadata['imagenet_mean'], 'std': loaded.metadata['imagenet_std']},
                'class_names': classes, 'metrics': metrics, 'predictions': predictions,
                'training_metadata': loaded.metadata,
                'colab_comparison': {'accuracy_difference_percentage_points': 100*(metrics['accuracy']-loaded.metadata['test_accuracy']),
                                     'macro_f1_difference': metrics['macro_f1']-loaded.metadata['test_macro_f1'],
                                     'reference_precision': 'Colab CUDA FP16 autocast when CUDA available',
                                     'automatic_pass_fail': None},
                'notes': ['No timing, throughput or energy claims; no warm-up or repeated test traversal.',
                          'No automatic agreement tolerance; inspect differences without tuning on test data.',
                          'CUDA TF32/backend flags are observed, not changed; FP32 storage does not guarantee identical arithmetic.']}
    finally:
        torch.set_num_threads(previous_threads)
