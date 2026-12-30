"""Bind Colab EuroSAT indices to audited ImageFolder paths, without training."""
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZipFile

from energy_benchmark.data.manifest import canonical_hash, validate_no_leakage
from energy_benchmark.models.checkpoint import inspect_split, validate_metadata


def bind_colab_split(audit: dict[str, Any], split_path: Path, archive_path: Path,
                     expected_archive_md5: str) -> dict[str, Any]:
    """Verify the reference archive images against an audit and bind saved indices.

    Flat class/file layout only. Sorting is lexical, not natural/numeric, matching
    torchvision EuroSAT's ImageFolder enumeration. Preserve Subset index order.
    This verifies the referenced public archive, not the bytes of an unprovided
    historical Colab filesystem. No archive extraction or image exclusion occurs.
    """
    split_info = inspect_split(split_path)
    raw = split_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != split_info['sha256']:
        raise ValueError('Split changed during read')
    split = json.loads(raw)
    if audit['status'] != 'audited' or audit['issues']:
        raise ValueError('A clean unsplit audit is required')
    if canonical_hash(audit['samples']) != audit['inventory_sha256']:
        raise ValueError('Audit inventory hash mismatch')
    if audit['class_to_index'] != {name: i for i, name in enumerate(split['classes'])}:
        raise ValueError('Class ordering differs from checkpoint split')
    samples = sorted(audit['samples'], key=lambda s: s['relative_path'])
    if len(samples) != split['dataset_size']:
        raise ValueError('Sample count differs from split')
    paths = {}
    for sample in samples:
        path = PurePosixPath(sample['relative_path'])
        if (path.is_absolute() or len(path.parts) != 2 or '..' in path.parts
                or path.parts[0] != sample['class_name'] or str(path) in paths):
            raise ValueError('Expected unique flat class/file paths')
        paths[str(path)] = sample['file_sha256']
    with archive_path.open('rb') as stream:
        md5 = hashlib.file_digest(stream, 'md5').hexdigest()
        if md5 != expected_archive_md5:
            raise ValueError('Reference archive MD5 mismatch')
        stream.seek(0)
        sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        with ZipFile(stream) as archive:
            verified = set()
            for info in archive.infolist():
                if info.is_dir():
                    continue
                path = PurePosixPath(info.filename)
                if path.is_absolute() or len(path.parts) != 3 or path.parts[0] != '2750' or '..' in path.parts:
                    raise ValueError('Unexpected reference archive member')
                relative = '/'.join(path.parts[1:])
                if relative in verified or relative not in paths:
                    raise ValueError('Reference archive inventory mismatch')
                with archive.open(info) as member:
                    digest = hashlib.file_digest(member, 'sha256').hexdigest()
                if digest != paths[relative]:
                    raise ValueError(f'Reference image content mismatch: {relative}')
                verified.add(relative)
            if verified != set(paths):
                raise ValueError('Reference archive is missing images')
    assigned = [dict(s, dataset_index=i) for i, s in enumerate(samples)]
    for name in ('train', 'val', 'test'):
        for position, index in enumerate(split[name]):
            assigned[index]['split'] = 'validation' if name == 'val' else name
            assigned[index]['split_position'] = position
    validate_no_leakage(assigned)
    return {'schema_version': '1.0', 'result_type': 'colab_bound_manifest',
            'dataset_root': audit['dataset_root'], 'inventory_sha256': audit['inventory_sha256'],
            'split_sha256': split_info['sha256'], 'class_to_index': audit['class_to_index'],
            'counts': split_info['counts'], 'samples': assigned,
            'assignment_sha256': canonical_hash(assigned),
            'reference_archive': {'md5': md5, 'sha256': sha256, 'images_matched': len(verified)},
            'enumeration': 'torchvision-EuroSAT-ImageFolder-flat-lexical-v1',
            'test_order': 'saved split.test list order (Subset shuffle=False)',
            'colab_original_file_hashes_available': False,
            'geographic_independence_established': False}


def evaluation_transform(metadata: dict[str, Any]) -> Any:
    """Notebook cell 7: PIL RGB -> direct bilinear resize -> tensor -> normalize.

    No crop or augmentation; explicit defaults avoid adopting weight-enum recipes.
    PIL/torchvision versions still need recording when reporting numerical results.
    """
    from torchvision import transforms
    validate_metadata(metadata)
    size = metadata['image_size']
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(metadata['imagenet_mean'], metadata['imagenet_std']),
    ])
