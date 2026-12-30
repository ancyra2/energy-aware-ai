"""Extract Conv2d/Linear MAC proxies on meta tensors; never CPU CNN inference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
from pathlib import Path

from prepare_pi_prediction import FAMILIES, require


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def count_meta(model, shape: tuple[int, ...]) -> dict:
    """Count invoked modules using shape-only propagation, with no CPU fallback."""
    import torch
    require(len(shape) == 4 and shape[0] == 1 and all(v > 0 for v in shape), 'Expected one image')
    require(all(t.device.type == 'meta' for t in (*model.parameters(), *model.buffers())),
            'Model must be entirely on meta')
    layers, handles = [], []

    def hook(name):
        def collect(module, inputs, output):
            require(inputs[0].device.type == output.device.type == 'meta', 'Non-meta operation')
            conv = isinstance(module, torch.nn.Conv2d)
            macs = output.numel() * (module.in_channels // module.groups *
                                    module.kernel_size[0] * module.kernel_size[1]
                                    if conv else module.in_features)
            depthwise = conv and module.groups == module.in_channels and module.out_channels % module.in_channels == 0
            layers.append({'module': name, 'type': type(module).__name__,
                           'input_shape': list(inputs[0].shape), 'output_shape': list(output.shape),
                           'macs': macs, 'groups': module.groups if conv else None,
                           'depthwise': depthwise})
        return collect

    try:
        for name, module in model.named_modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                handles.append(module.register_forward_hook(hook(name)))
        with torch.device('meta'), torch.inference_mode():
            output = model.eval()(torch.empty(shape, device='meta', dtype=torch.float32))
        require(output.device.type == 'meta', 'Non-meta output')
    finally:
        for handle in handles:
            handle.remove()
    conv_macs = sum(r['macs'] for r in layers if r['type'] == 'Conv2d')
    require(conv_macs > 0, 'No Conv2d MACs')
    return {'conv_linear_macs_per_image': sum(r['macs'] for r in layers),
            'conv_macs': conv_macs,
            'depthwise_conv_mac_fraction': sum(r['macs'] for r in layers if r['depthwise']) / conv_macs,
            'layers': layers, 'output_shape': list(output.shape)}


def validate_state(model, state: dict) -> None:
    expected = model.state_dict()
    require(set(expected) == set(state), 'Checkpoint state keys mismatch')
    require(all(state[k].device.type == 'meta' and expected[k].shape == state[k].shape
                and expected[k].dtype == state[k].dtype for k in expected),
            'Checkpoint state shape/dtype/device mismatch')


def extract(dataset: Path, checkpoints: Path, spec: Path, output: Path) -> dict:
    import torch
    import torchvision
    require(not output.exists(), 'Output exists')
    manifest = json.loads((dataset / 'manifest.json').read_text())
    for name in ('runs.csv', 'conditions.csv'):
        require(digest(dataset / name) == manifest['output_hashes'][name], 'Dataset hash mismatch')
    with (dataset / 'runs.csv').open(newline='') as stream:
        runs = list(csv.DictReader(stream))
    require(set(r['model'] for r in runs) == set(FAMILIES), 'Unexpected model set')
    records = []
    for name in FAMILIES:
        path = checkpoints / name / 'best_checkpoint.pt'
        checksum = digest(path)
        relevant = [r for r in runs if r['model'] == name]
        require({r['checkpoint_sha256'] for r in relevant} == {checksum}, 'Checkpoint hash mismatch')
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint = torch.load(path, map_location='meta', weights_only=True, mmap=True)
        require(checkpoint['model_name'] == name, 'Checkpoint name mismatch')
        require(checkpoint['num_classes'] == 10 and checkpoint['image_size'] == 224,
                'Checkpoint class count/image size differs from frozen campaign')
        with torch.device('meta'):
            model = torchvision.models.get_model(name, weights=None, num_classes=checkpoint['num_classes'])
        validate_state(model, checkpoint['state_dict'])
        params = sum(p.numel() for p in model.parameters())
        require({int(r['parameter_count']) for r in relevant} == {params}, 'Parameter count mismatch')
        record = {'model': name, 'checkpoint_sha256': checksum, 'parameter_count': params,
                  'num_classes': 10, 'input_shape': [1, 3, 224, 224],
                  'model_source_sha256': digest(Path(inspect.getfile(type(model)))),
                  **count_meta(model, (1, 3, 224, 224))}
        require(record['output_shape'] == [1, 10], 'Unexpected classifier output')
        records.append(record)
    result = {'schema_version': '1.0', 'result_type': 'pi_static_architecture_features',
              'execution_device': 'meta', 'numeric_inference_performed': False,
              'torch_version': str(torch.__version__), 'torchvision_version': torchvision.__version__,
              'dataset_manifest_sha256': digest(dataset / 'manifest.json'),
              'spec_sha256': digest(spec), 'extractor_sha256': digest(Path(__file__)),
              'counting_scope': 'Invoked Conv2d and Linear MACs only; one MAC is one multiply-accumulate',
              'models': records}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--checkpoints', type=Path, default=Path('artifacts/eurosat_thesis_models'))
    parser.add_argument('--spec', type=Path, default=Path('docs/PI5_PREDICTION_V2_SPEC.md'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = extract(args.dataset, args.checkpoints, args.spec, args.output)
    print(json.dumps([{k: v for k, v in r.items() if k != 'layers'} for r in result['models']], indent=2))


if __name__ == '__main__':
    main()
