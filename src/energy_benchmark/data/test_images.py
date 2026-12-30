"""Bounded, hash-checked access to the frozen Colab test sequence."""
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from typing import Any

from energy_benchmark.data.colab import evaluation_transform
from energy_benchmark.data.manifest import canonical_hash, validate_no_leakage


class TestImages:
    def __init__(self, manifest: Path, binding: Path, root: Path, metadata: dict[str, Any]):
        raw = manifest.read_bytes()
        reference = json.loads(binding.read_text())
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        if self.manifest_sha256 != reference['manifest_sha256']:
            raise ValueError('Manifest differs from accepted binding')
        data = json.loads(raw)
        if data['schema_version'] != '1.0' or data['result_type'] != 'colab_bound_manifest':
            raise ValueError('Unsupported bound manifest')
        if canonical_hash(data['samples']) != reference['assignment_sha256']:
            raise ValueError('Assignment hash mismatch')
        if data['split_sha256'] != reference['split_sha256']:
            raise ValueError('Split hash mismatch')
        if data['class_to_index'] != {c: i for i, c in enumerate(metadata['class_names'])}:
            raise ValueError('Checkpoint/manifest class order mismatch')
        validate_no_leakage(data['samples'])
        self.samples = sorted((s for s in data['samples'] if s['split'] == 'test'),
                              key=lambda s: s['split_position'])
        if (not self.samples or len(self.samples) != data['counts']['test']
                or [s['split_position'] for s in self.samples] != list(range(len(self.samples)))):
            raise ValueError('Invalid test sequence')
        self.root = root.resolve(strict=True)
        for sample in self.samples:
            p = PurePosixPath(sample['relative_path'])
            if p.is_absolute() or '..' in p.parts or len(p.parts) != 2:
                raise ValueError('Unsafe sample path')
            if not (self.root / str(p)).resolve(strict=True).is_relative_to(self.root):
                raise ValueError('Sample resolves outside dataset root')
        self.transform = evaluation_transform(metadata)
        self.assignment_sha256 = data['assignment_sha256']
        self.split_sha256 = data['split_sha256']

    def batch(self, start: int, batch_size: int):
        """Last batch remains partial; no padding, dropping or cross-cycle mixing."""
        import torch
        from PIL import Image
        selected = self.samples[start:start + batch_size]
        tensors = []
        for sample in selected:
            path = self.root / sample['relative_path']
            with path.open('rb') as stream:
                data = stream.read(sample['size_bytes'] + 1)
            if len(data) != sample['size_bytes'] or hashlib.sha256(data).hexdigest() != sample['file_sha256']:
                raise ValueError(f"Image changed since audit: {sample['relative_path']}")
            with Image.open(BytesIO(data)) as image:
                if image.mode != 'RGB' or image.size != (sample['width'], sample['height']):
                    raise ValueError('Image mode/size differs from audit')
                tensors.append(self.transform(image))
        return torch.stack(tensors), [s['sample_id'] for s in selected]
