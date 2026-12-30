"""Local, fixed EuroSAT checkpoints with restricted loading and no downloads."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

ORIGINAL_CHECKPOINT_MODELS = (
    'resnet18', 'resnet50', 'mobilenet_v3_small', 'mobilenet_v3_large',
    'shufflenet_v2_x1_0', 'efficientnet_b0', 'efficientnet_b2', 'convnext_tiny',
)
UNSEEN_CHECKPOINT_MODELS = ('densenet121', 'regnet_y_400mf', 'squeezenet1_1')
# This is the registered V4 classifier/reconstruction contract, not an expansion
# of the original campaign defaults or the random-weight pilot registry.
V4_CHECKPOINT_SPECS = {
    name: {'model': name, 'role': role, 'family_group': family, 'subgroup': subgroup,
           'weights': weights, 'head': head}
    for name, role, family, subgroup, weights, head in (
        ('mobilenet_v2', 'development', 'mbconv_mobile', 'mobilenet_v2',
         'MobileNet_V2_Weights.IMAGENET1K_V2', 'classifier.1'),
        ('mnasnet1_0', 'development', 'mbconv_mobile', 'mnasnet',
         'MNASNet1_0_Weights.IMAGENET1K_V1', 'classifier.1'),
        ('efficientnet_v2_s', 'development', 'mbconv_mobile', 'efficientnet_v2',
         'EfficientNet_V2_S_Weights.IMAGENET1K_V1', 'classifier.1'),
        ('resnext50_32x4d', 'development', 'residual', 'resnext',
         'ResNeXt50_32X4D_Weights.IMAGENET1K_V2', 'fc'),
        ('regnet_x_400mf', 'development', 'residual', 'regnet',
         'RegNet_X_400MF_Weights.IMAGENET1K_V2', 'fc'),
        ('densenet169', 'development', 'densenet', 'densenet',
         'DenseNet169_Weights.IMAGENET1K_V1', 'classifier'),
        ('alexnet', 'prospective_test', 'alexnet', 'alexnet',
         'AlexNet_Weights.IMAGENET1K_V1', 'classifier.6'),
        ('vgg11_bn', 'prospective_test', 'vgg', 'vgg',
         'VGG11_BN_Weights.IMAGENET1K_V1', 'classifier.6'),
        ('googlenet', 'prospective_test', 'inception', 'inception_v1',
         'GoogLeNet_Weights.IMAGENET1K_V1', 'fc'),
    )
}
V4_CHECKPOINT_SPECS['googlenet'].update(
    checkpoint_builder_kwargs={'aux_logits': False, 'transform_input': False, 'init_weights': False},
    training_note='Load official weights first, remove auxiliary heads, then replace fc; no auxiliary losses.',
)
V4_CHECKPOINT_MODELS = tuple(V4_CHECKPOINT_SPECS)
CHECKPOINT_MODELS = ORIGINAL_CHECKPOINT_MODELS + UNSEEN_CHECKPOINT_MODELS + V4_CHECKPOINT_MODELS


def checkpoint_builder_kwargs(model_name: str) -> dict[str, bool]:
    """Pinned options only; never execute builder arguments read from a file."""
    if model_name not in CHECKPOINT_MODELS:
        raise ValueError('Unsupported checkpoint model_name')
    return dict(V4_CHECKPOINT_SPECS.get(model_name, {}).get('checkpoint_builder_kwargs', {}))


def file_hash(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_metadata(data: dict[str, Any]) -> None:
    if data.get('model_name') not in CHECKPOINT_MODELS:
        raise ValueError('Unsupported checkpoint model_name')
    classes = data.get('class_names')
    if (not isinstance(classes, list) or len(classes) < 2
            or any(not isinstance(c, str) or not c for c in classes)
            or len(set(classes)) != len(classes)):
        raise ValueError('class_names must be unique nonempty strings')
    if type(data.get('num_classes')) is not int or data['num_classes'] != len(classes):
        raise ValueError('num_classes does not match class_names')
    if type(data.get('image_size')) is not int or data['image_size'] <= 0:
        raise ValueError('image_size must be a positive integer')
    for key in ('imagenet_mean', 'imagenet_std'):
        values = data.get(key)
        if (not isinstance(values, (list, tuple)) or len(values) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
            raise ValueError(f'{key} must contain three finite numbers')
        if key == 'imagenet_std' and any(v <= 0 for v in values):
            raise ValueError('imagenet_std must be positive')
    for key in ('test_accuracy', 'test_macro_f1'):
        v = data.get(key)
        if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError(f'{key} must be a fraction in [0, 1]')
    version = data.get('checkpoint_schema_version', '1.0')
    if version not in ('1.0', '1.1'):
        raise ValueError('Unsupported checkpoint_schema_version')
    if data['model_name'] in V4_CHECKPOINT_MODELS:
        if version != '1.1':
            raise ValueError('V4 checkpoints require checkpoint_schema_version 1.1')
        _validate_v4_metadata(data)
    elif version == '1.1':
        raise ValueError('Checkpoint schema 1.1 requires a registered V4 model')


def _validate_v4_metadata(data: dict[str, Any]) -> None:
    """Validate the V4 reconstruction/provenance envelope; no external I/O.

    A coherent recorded contract does not prove training was executed as stated.
    Bundle/source/accuracy audits remain separate from runtime reconstruction.
    """
    name = data['model_name']
    spec = V4_CHECKPOINT_SPECS[name]
    kwargs = data.get('model_builder_kwargs')
    if (not isinstance(kwargs, dict) or kwargs != checkpoint_builder_kwargs(name)
            or any(type(value) is not bool for value in kwargs.values())):
        raise ValueError('V4 model_builder_kwargs differ from the registered reconstruction')
    if (data.get('model_specification') != spec or data.get('head_path') != spec['head']
            or data.get('initial_weights_enum') != spec['weights']
            or data.get('initial_weights') != spec['weights'].split('.')[1]):
        raise ValueError('V4 classifier/initial-weight specification mismatch')
    if (data['num_classes'] != 10 or data['image_size'] != 224
            or data['imagenet_mean'] != [0.485, 0.456, 0.406]
            or data['imagenet_std'] != [0.229, 0.224, 0.225]):
        raise ValueError('V4 class/image/normalization contract mismatch')
    if (data.get('training_protocol_id') != 'eurosat-v4-extension-colab-v1'
            or type(data.get('seed')) is not int or data['seed'] != 42
            or data.get('split_file') != 'split_seed_42.json'):
        raise ValueError('V4 training protocol/seed/split reference mismatch')
    for key in ('split_sha256', 'dataset_enumeration_sha256', 'training_contract_sha256'):
        value = data.get(key)
        if (not isinstance(value, str) or len(value) != 64
                or any(character not in '0123456789abcdef' for character in value)):
            raise ValueError(f'V4 {key} must be a SHA-256 digest')
    contract = data.get('training_config')
    if not isinstance(contract, dict):
        raise ValueError('V4 training_config must be a recorded contract')
    try:
        encoded = json.dumps(contract, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    except (TypeError, ValueError) as error:
        raise ValueError('V4 training_config must be finite JSON data') from error
    if hashlib.sha256(encoded).hexdigest() != data['training_contract_sha256']:
        raise ValueError('V4 training contract hash mismatch')
    bindings = {
        'protocol_id': data['training_protocol_id'], 'model_order': list(V4_CHECKPOINT_MODELS),
        'model_specifications': V4_CHECKPOINT_SPECS, 'seed': data['seed'],
        'image_size': data['image_size'], 'class_names': data['class_names'],
        'imagenet_mean': data['imagenet_mean'], 'imagenet_std': data['imagenet_std'],
        'split_sha256': data['split_sha256'],
        'enumeration_sha256': data['dataset_enumeration_sha256'],
    }
    if any(contract.get(key) != value for key, value in bindings.items()):
        raise ValueError('V4 training contract metadata mismatch')
    runtime = data.get('runtime_metadata')
    if not isinstance(runtime, dict):
        raise ValueError('V4 runtime_metadata must be recorded')
    for key in ('torch_version', 'torchvision_version'):
        value = data.get(key)
        if not isinstance(value, str) or not value or runtime.get(key) != value:
            raise ValueError(f'V4 {key} runtime metadata mismatch')
    value = data.get('best_val_macro_f1')
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('V4 best_val_macro_f1 must be a fraction in [0, 1]')


@dataclass
class LoadedCheckpoint:
    model: Any
    metadata: dict[str, Any]
    sha256: str
    device: str


def load_checkpoint(path: Path, *, device: str = 'cpu') -> LoadedCheckpoint:
    """Strict state loading, eval mode; callers must use inference_mode.

    Only TorchVersion (a torch string subclass used in Colab metadata) is
    allowlisted. No fallback to weights_only=False. CPU is the portable default;
    CUDA requests fail explicitly if unavailable. Global CPU RNG is preserved.
    """
    import torch
    from torchvision import models

    if device not in ('cpu', 'cuda'):
        raise ValueError('device must be cpu or cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable in this runtime')
    # Hash and load the same open file, without retaining a second byte copy.
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            data = torch.load(stream, map_location='cpu', weights_only=True)
    if not isinstance(data, dict):
        raise ValueError('Checkpoint must be a dictionary')
    validate_metadata(data)
    state = data.get('state_dict')
    if not isinstance(state, dict) or not state or any(not isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError('state_dict must contain tensors')
    with torch.random.fork_rng(devices=[]):
        model = models.get_model(data['model_name'], weights=None, num_classes=data['num_classes'],
                                 **checkpoint_builder_kwargs(data['model_name']))
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    keys = ('model_name', 'num_classes', 'class_names', 'image_size', 'imagenet_mean',
            'imagenet_std', 'test_accuracy', 'test_macro_f1', 'seed', 'split_file',
            'best_val_macro_f1', 'torch_version', 'torchvision_version',
            'split_sha256', 'dataset_enumeration_sha256', 'training_protocol_id', 'initial_weights',
            'checkpoint_schema_version', 'training_contract_sha256', 'training_config',
            'model_specification', 'head_path', 'model_builder_kwargs', 'initial_weights_enum',
            'runtime_metadata')
    metadata = {k: data[k] for k in keys if k in data}
    for key in ('torch_version', 'torchvision_version'):
        if key in metadata:
            metadata[key] = str(metadata[key])
    metadata['parameter_count'] = sum(p.numel() for p in model.parameters())
    return LoadedCheckpoint(model, metadata, digest, device)


def inspect_split(path: Path) -> dict[str, Any]:
    """Validate index membership only; do not guess index-to-filename ordering."""
    raw = path.read_bytes()
    data = json.loads(raw)
    n = data.get('dataset_size')
    if type(n) is not int or n <= 0:
        raise ValueError('dataset_size must be a positive integer')
    classes = data.get('classes')
    if (not isinstance(classes, list) or not classes
            or any(not isinstance(c, str) or not c for c in classes)
            or len(set(classes)) != len(classes)):
        raise ValueError('Split classes must be unique strings')
    seen: set[int] = set()
    counts = {}
    for name in ('train', 'val', 'test'):
        indices = data.get(name)
        if not isinstance(indices, list) or not indices:
            raise ValueError(f'Missing/empty split: {name}')
        for index in indices:
            if type(index) is not int or not 0 <= index < n or index in seen:
                raise ValueError('Split has duplicate, overlapping or invalid indices')
            seen.add(index)
        counts[name] = len(indices)
    if len(seen) != n:
        raise ValueError('Split does not cover dataset_size')
    return {'sha256': hashlib.sha256(raw).hexdigest(), 'dataset_size': n,
            'classes': classes, 'seed': data.get('seed'), 'counts': counts,
            'index_to_file_mapping_verified': False,
            'reason': 'Index-only split: original dataset enumeration must be confirmed'}


def inspect_bundle(root: Path) -> dict[str, Any]:
    """Validate eight models sequentially on CPU, without running inference."""
    import torch
    import torchvision
    from datetime import UTC, datetime
    split = inspect_split(root / 'split_seed_42.json')
    records = []
    for name in ORIGINAL_CHECKPOINT_MODELS:
        path = root / name / 'best_checkpoint.pt'
        loaded = load_checkpoint(path)
        if loaded.metadata['model_name'] != name or loaded.metadata['class_names'] != split['classes']:
            raise ValueError(f'{name}: checkpoint identity/classes differ from bundle/split')
        if loaded.metadata.get('split_file') != 'split_seed_42.json' or loaded.metadata.get('seed') != split['seed']:
            raise ValueError(f'{name}: split reference or seed mismatch')
        records.append({'path': str(path.resolve()), 'sha256': loaded.sha256,
                        'strict_state_load': True, 'training_metadata': loaded.metadata})
        del loaded
    return {'schema_version': '1.0', 'result_type': 'checkpoint_bundle_audit',
            'created_at_utc': datetime.now(UTC).isoformat(), 'status': 'weights_validated_mapping_pending',
            'runtime': {'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__)},
            'split': split, 'checkpoints': records,
            'notes': ['Accuracy/F1 are imported Colab metrics, not locally reproduced results.',
                      'Resize/crop/interpolation are not fully specified by checkpoint metadata.',
                      'No inference, training or energy measurement performed.']}
