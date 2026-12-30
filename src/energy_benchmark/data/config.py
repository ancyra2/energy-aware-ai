"""Explicit dataset assumptions, separate from inference configuration."""
from dataclasses import dataclass
import math
from pathlib import Path

import yaml


@dataclass(frozen=True)
class DatasetPolicy:
    classes: tuple[str, ...]
    width: int
    height: int
    max_file_bytes: int
    seed: int
    ratios: tuple[float, float, float]
    source_reference: str

    def __post_init__(self) -> None:
        if any(not isinstance(x, str) or not x or x in ('.', '..') or '/' in x or '\\' in x for x in self.classes):
            raise ValueError('classes must be plain directory names')
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError('classes must be nonempty and unique')
        for name in ('width', 'height', 'max_file_bytes'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError('seed must be an integer in [0, 2**63)')
        if len(self.ratios) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in self.ratios):
            raise ValueError('three finite positive train/validation/test ratios required')
        if not math.isclose(sum(self.ratios), 1, abs_tol=1e-9, rel_tol=0):
            raise ValueError('ratios must sum to 1')
        if not isinstance(self.source_reference, str) or not self.source_reference.strip():
            raise ValueError('source_reference must be a nonempty annotation')


def load_policy(path: Path) -> DatasetPolicy:
    document = yaml.safe_load(path.read_text())
    fields = set(DatasetPolicy.__dataclass_fields__)
    if not isinstance(document, dict) or set(document) != fields:
        raise ValueError(f'dataset config requires exactly: {sorted(fields)}')
    if not isinstance(document['classes'], list) or not isinstance(document['ratios'], list):
        raise ValueError('classes and ratios must be YAML lists')
    return DatasetPolicy(**{**document, 'classes': tuple(document['classes']), 'ratios': tuple(document['ratios'])})
