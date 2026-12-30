"""Self-contained helpers embedded in the V4 Colab notebook.

Importing this file does not import torch or start any training/download.
The notebook provides MODEL_SPECS; tests pass the registry explicitly.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def file_sha256(path: str | Path) -> str:
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def contract_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def atomic_torch_save(value: Any, path: str | Path) -> None:
    import torch
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def append_history(checkpoint_path: str | Path, row: dict[str, Any]) -> None:
    path = Path(checkpoint_path).parent / 'training_history.csv'
    exists = path.exists()
    with path.open('a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def resolve_weights(model_name: str, specs: dict[str, Any]) -> Any:
    from torchvision import models
    enum_name, member = specs[model_name]['weights'].split('.')
    enum = models.get_model_weights(model_name)
    if enum.__name__ != enum_name or member == 'DEFAULT':
        raise RuntimeError(f'Weight enum contract mismatch: {model_name}')
    return getattr(enum, member)


def build_model(model_name: str, num_classes: int, freeze_backbone: bool = False,
                *, pretrained: bool = True, registry: dict[str, Any] | None = None) -> Any:
    import torch.nn as nn
    from torchvision import models
    specs = MODEL_SPECS if registry is None else registry
    if model_name not in specs:
        raise ValueError(f'Unregistered architecture: {model_name}')
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes <= 0:
        raise ValueError('num_classes must be a positive integer')
    weights = resolve_weights(model_name, specs) if pretrained else None
    kwargs = {}
    if model_name == 'googlenet':
        # With weights, omit aux_logits: torchvision loads the required auxiliary
        # state internally, then removes it. Explicit False would reject weights.
        kwargs = {'transform_input': False, 'init_weights': False}
        if not pretrained:
            kwargs['aux_logits'] = False
    model = models.get_model(model_name, weights=weights, **kwargs)
    if model_name == 'googlenet':
        model.aux1 = None
        model.aux2 = None
        model.aux_logits = False
        model.transform_input = False
    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
    head_path = specs[model_name]['head']
    old = model.get_submodule(head_path)
    if not isinstance(old, nn.Linear):
        raise TypeError(f'Expected Linear classifier at {model_name}:{head_path}')
    new = nn.Linear(old.in_features, num_classes, bias=old.bias is not None,
                    device=old.weight.device, dtype=old.weight.dtype)
    parent_path, _, name = head_path.rpartition('.')
    parent = model.get_submodule(parent_path) if parent_path else model
    setattr(parent, name, new)
    return model


def validate_logits(logits: Any, batch_size: int, num_classes: int) -> None:
    import torch
    if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (batch_size, num_classes):
        raise RuntimeError('Expected one [batch, num_classes] classification tensor; no auxiliary outputs')


def set_all_trainable(model: Any, trainable: bool = True) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = trainable


def count_parameters(model: Any) -> tuple[int, int]:
    return (sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.parameters() if p.requires_grad))


def register_contract(directory: str | Path, contract: dict[str, Any]) -> str:
    path = Path(directory) / 'training_contract.json'
    expected = contract_sha256(contract)
    document = {'training_contract_sha256': expected, 'contract': contract}
    if path.exists():
        if json.loads(path.read_text()) != document:
            raise RuntimeError('Existing training contract differs; preserve it and use a new versioned output')
    else:
        atomic_json(path, document)
    return expected


ARTIFACT_NAMES = {'best_checkpoint.pt', 'training_history.csv',
                  'classification_report.json', 'confusion_matrix.png', 'training_provenance.json'}


def validated_completion(directory: str | Path, model_name: str,
                         expected_contract: str) -> dict[str, Any] | None:
    directory = Path(directory)
    marker = directory / 'completed.json'
    if not marker.exists():
        return None
    document = json.loads(marker.read_text())
    if (document.get('schema_version') != '1.0' or document.get('status') != 'completed'
            or document.get('model_name') != model_name
            or document.get('training_contract_sha256') != expected_contract
            or document.get('result', {}).get('model') != model_name
            or set(document.get('artifact_sha256', {})) != ARTIFACT_NAMES):
        raise RuntimeError(f'Invalid completion contract: {model_name}')
    status = json.loads((directory / 'status.json').read_text())
    if status != {'status': 'completed', 'model_name': model_name,
                  'training_contract_sha256': expected_contract}:
        raise RuntimeError(f'Incoherent completion status: {model_name}')
    for filename, expected in document['artifact_sha256'].items():
        if file_sha256(directory / filename) != expected:
            raise RuntimeError(f'Completed artifact changed: {model_name}/{filename}')
    provenance = json.loads((directory / 'training_provenance.json').read_text())
    if provenance['model_name'] != model_name or provenance['training_contract_sha256'] != expected_contract:
        raise RuntimeError(f'Completed provenance mismatch: {model_name}')
    return document


def require_empty_model_directory(directory: str | Path) -> None:
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise RuntimeError(f'Incomplete/existing artifacts at {directory}; preserve/archive the folder '
                           'before an explicit restart. No epoch-level resume or silent overwrite.')
    directory.mkdir(parents=True, exist_ok=True)


def complete_model(directory: str | Path, model_name: str, contract: str,
                   result: dict[str, Any]) -> None:
    directory = Path(directory)
    document = {'schema_version': '1.0', 'status': 'completed', 'model_name': model_name,
                'training_contract_sha256': contract, 'result': result,
                'artifact_sha256': {name: file_sha256(directory / name) for name in sorted(ARTIFACT_NAMES)}}
    atomic_json(directory / 'status.json', {'status': 'completed', 'model_name': model_name,
                                          'training_contract_sha256': contract})
    # The marker is the final commit point, after files and coherent status exist.
    atomic_json(directory / 'completed.json', document)
