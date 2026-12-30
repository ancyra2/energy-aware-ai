"""Read-only RGB audit and deterministic duplicate-grouped image-level splits."""
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
import hashlib
from io import BytesIO
import json
import logging
from pathlib import Path
import random
from typing import Any
import warnings

from energy_benchmark.data.config import DatasetPolicy

logger = logging.getLogger(__name__)
SPLITS = ('train', 'validation', 'test')


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def audit_dataset(root: Path, policy: DatasetPolicy) -> dict[str, Any]:
    """Expect root/class/image.jpg. Record all rejected entries; never repair files.

    Pixel hash covers mode, dimensions and raw RGB bytes, with no resizing,
    EXIF transpose or colour conversion. Exact duplicates only, not near copies.
    One bounded file is decoded at a time. Symlinks and nested layouts are rejected.
    """
    from PIL import Image, __version__ as pillow_version

    if root.is_symlink() or not root.is_dir():
        raise ValueError('dataset root must be an existing non-symlink directory')
    root = root.resolve()
    issues: list[dict[str, str]] = []
    samples: list[dict[str, Any]] = []
    mapping = {name: i for i, name in enumerate(sorted(policy.classes))}

    def issue(path: Path, code: str, reason: str) -> None:
        issues.append({'relative_path': path.relative_to(root).as_posix(), 'code': code, 'reason': reason})

    present = set()
    for directory in sorted(root.iterdir()):
        if directory.is_symlink() or not directory.is_dir() or directory.name not in mapping:
            issue(directory, 'invalid_class_entry', 'Expected a configured class directory, not symlink/file/unknown class')
            continue
        present.add(directory.name)
        entries = sorted(directory.iterdir())
        if not entries:
            issue(directory, 'empty_class', 'Class has no files')
        for path in entries:
            relative = path.relative_to(root).as_posix()
            if path.is_symlink() or not path.is_file() or path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                issue(path, 'invalid_file_entry', 'Expected direct JPEG/PNG file; nested directories and symlinks are rejected')
                continue
            file_sha = None
            try:
                with path.open('rb') as stream:
                    data = stream.read(policy.max_file_bytes + 1)
                if len(data) > policy.max_file_bytes:
                    raise ValueError('File exceeds max_file_bytes')
                file_sha = hashlib.sha256(data).hexdigest()
                with warnings.catch_warnings():
                    warnings.simplefilter('error', Image.DecompressionBombWarning)
                    with Image.open(BytesIO(data)) as img:
                        if img.format not in ('JPEG', 'PNG') or img.mode != 'RGB':
                            raise ValueError('Expected RGB JPEG/PNG; no automatic conversion')
                        if img.size != (policy.width, policy.height):
                            raise ValueError(f'Unexpected dimensions {img.size}; expected {(policy.width, policy.height)}')
                        if getattr(img, 'n_frames', 1) != 1:
                            raise ValueError('Animated/multi-frame image is unsupported')
                        img.verify()
                    with Image.open(BytesIO(data)) as img:
                        img.load()
                        pixel_sha = hashlib.sha256(f'RGB:{img.width}:{img.height}:'.encode() + img.tobytes()).hexdigest()
                samples.append({'sample_id': hashlib.sha256(relative.encode()).hexdigest(),
                                'relative_path': relative, 'class_name': directory.name,
                                'class_index': mapping[directory.name], 'file_sha256': file_sha,
                                'decoded_pixel_sha256': pixel_sha, 'size_bytes': len(data),
                                'width': policy.width, 'height': policy.height, 'mode': 'RGB',
                                'group_id': None, 'group_source': None,
                                'duplicate_group_id': pixel_sha, 'split': None})
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
                issue(path, 'invalid_image', f'{type(exc).__name__}: {exc}')
                if file_sha is not None:
                    issues[-1]['file_sha256'] = file_sha
    for name in sorted(set(policy.classes) - present):
        issue(root / name, 'missing_class', 'Configured class is missing')
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        groups[sample['decoded_pixel_sha256']].append(sample)
    duplicates = []
    for key, group in sorted(groups.items()):
        if len(group) > 1:
            duplicates.append({'decoded_pixel_sha256': key, 'paths': [s['relative_path'] for s in group]})
        if len({s['class_name'] for s in group}) > 1:
            issues.append({'relative_path': group[0]['relative_path'], 'code': 'conflicting_labels',
                           'reason': f'Identical decoded RGB content has multiple class labels: {key}'})
    logger.info('Dataset audit: %d valid images, %d issues', len(samples), len(issues))
    return {'schema_version': '1.0', 'result_type': 'dataset_manifest',
            'created_at_utc': datetime.now(UTC).isoformat(), 'dataset_root': str(root),
            'status': 'invalid' if issues else 'audited', 'policy': asdict(policy),
            'source': {'reference': policy.source_reference, 'archive_sha256': None,
                       'archive_verified': False, 'reason': 'Local folder audit does not verify archive origin'},
            'decoder': {'pillow_version': pillow_version, 'pixel_hash_method': 'sha256(RGB:width:height: + decoded bytes)'},
            'capabilities': {'geographic_groups': {'available': False, 'reason': 'No geographic metadata ingested; filenames are not coordinates'},
                             'near_duplicate_detection': {'available': False, 'reason': 'Only exact file/pixel identity checked'}},
            'class_to_index': mapping, 'valid_sample_count': len(samples),
            'class_counts': {name: sum(s['class_name'] == name for s in samples) for name in mapping},
            'dimension_counts': dict(Counter(f"{s['width']}x{s['height']}" for s in samples)),
            'duplicate_groups': duplicates, 'issues': issues, 'samples': samples,
            'inventory_sha256': canonical_hash(samples), 'split_metadata': None}


def assign_splits(document: dict[str, Any], policy: DatasetPolicy, *, acknowledge_image_level: bool) -> dict[str, Any]:
    """Group intact exact duplicates within each class; report achieved ratios.

    Largest groups first, seeded tie order, fill largest remaining sample deficit.
    Reserve one group for each still-empty split. Never silently drop a class.
    Allocation is approximate, not an optimal stratified/geographic partition.
    Returns a copy; audit input is not modified, including on failure.
    """
    if not acknowledge_image_level:
        raise ValueError('Explicit image-level acknowledgement required; geographic independence is not established')
    if document['status'] != 'audited' or document['issues']:
        raise ValueError('Only a clean audit can be split')
    if canonical_hash(document['policy']) != canonical_hash(asdict(policy)):
        raise ValueError('Audit and split policies differ; re-audit with the requested policy')
    if canonical_hash(document['samples']) != document['inventory_sha256']:
        raise ValueError('Audit inventory hash mismatch')
    samples = [dict(sample) for sample in document['samples']]
    rng = random.Random(policy.seed)
    allocation = {}
    notices = []
    for name in sorted(policy.classes):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for sample in samples:
            if sample['class_name'] == name:
                groups[sample['decoded_pixel_sha256']].append(sample)
        if len(groups) < 3:
            raise ValueError(f'{name}: need at least three distinct content groups for class coverage in all splits')
        ordered = [groups[key] for key in sorted(groups)]
        rng.shuffle(ordered)
        ordered.sort(key=len, reverse=True)  # seeded tie order preserved
        total = sum(map(len, ordered))
        targets = [total * ratio for ratio in policy.ratios]
        counts = [0, 0, 0]
        for index, group in enumerate(ordered):
            empty = [i for i in range(3) if counts[i] == 0]
            choices = empty if len(ordered) - index == len(empty) else list(range(3))
            chosen = max(choices, key=lambda i: targets[i] - counts[i])
            for sample in group:
                sample['split'] = SPLITS[chosen]
            counts[chosen] += len(group)
        allocation[name] = {split: {'count': counts[i], 'ratio': counts[i]/total,
                                     'target_count': targets[i], 'deviation_count': counts[i]-targets[i]}
                            for i, split in enumerate(SPLITS)}
        if any(not math_is_integer_equal(counts[i], targets[i]) for i in range(3)):
            notices.append(f'{name}: achieved counts differ from nominal ratios; inspect allocation before freezing')
    validate_no_leakage(samples)
    return {**document, 'status': 'split', 'samples': samples,
            'split_metadata': {'algorithm': 'classwise-exact-content-deficit-v1', 'seed': policy.seed,
                               'ratios': dict(zip(SPLITS, policy.ratios)), 'allocation': allocation,
                               'acknowledge_image_level': True, 'geographic_independence_established': False,
                               'warnings': notices, 'assignment_sha256': canonical_hash(samples)}}


def math_is_integer_equal(actual: int, target: float) -> bool:
    return abs(actual - target) < 1e-9


def validate_no_leakage(samples: list[dict[str, Any]]) -> None:
    seen: dict[tuple[str, str], str] = {}
    for sample in samples:
        if sample['split'] not in SPLITS:
            raise ValueError('Unknown or missing split')
        for key in ('sample_id', 'relative_path', 'file_sha256', 'decoded_pixel_sha256'):
            token = (key, sample[key])
            if token in seen and (key in ('sample_id', 'relative_path') or seen[token] != sample['split']):
                raise ValueError(f'Duplicate identifier or cross-split leakage: {key}')
            seen[token] = sample['split']
