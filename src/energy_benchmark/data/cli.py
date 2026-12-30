"""Local-only orchestration. Save invalid audits, fail closed on split errors."""
import json
from pathlib import Path

import yaml

from energy_benchmark.data.config import load_policy
from energy_benchmark.data.manifest import assign_splits, audit_dataset
from energy_benchmark.results.writer import write_document


def prepare_dataset(root: Path, config: Path, output: Path, *, split: bool) -> int:
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError('output-directory must be outside the source dataset')
    try:
        policy = load_policy(config)
    except yaml.YAMLError as exc:
        raise ValueError(f'Invalid dataset YAML: {exc}') from exc
    document = audit_dataset(root, policy)
    if split and document['status'] == 'audited':
        try:
            document = assign_splits(document, policy, acknowledge_image_level=True)
        except ValueError as exc:
            document = {**document, 'status': 'split_failed', 'split_error': str(exc)}
    path = write_document(document, output, document['created_at_utc'], 'dataset_manifest')
    print(json.dumps({'manifest_file': str(path.resolve()), 'status': document['status'],
                      'valid_sample_count': document['valid_sample_count'],
                      'issue_count': len(document['issues']),
                      'split_error': document.get('split_error')}, indent=2))
    return 0 if document['status'] in ('audited', 'split') else 2
