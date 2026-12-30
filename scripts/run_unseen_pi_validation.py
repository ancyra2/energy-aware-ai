"""Register/check the fixed unseen plan, or run an explicitly selected operator stage.

Planning performs file hashing only: no torch import, sensors or CNN execution.
Actual stages reuse existing runners and never fit or modify prediction models.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from energy_benchmark.benchmark.energy_campaign import prepare
from energy_benchmark.measurement.observer import digest
from energy_benchmark.models.checkpoint import UNSEEN_CHECKPOINT_MODELS

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'docs/analysis/pi5-unseen-runtime-20261012'
SEAL = ROOT / 'docs/analysis/pi5-final-predictor-lock-20261012/seal.json'
AUDIT = ROOT / 'docs/analysis/pi5-unseen-checkpoints-20261012/audit.json'
CONFIG = ROOT / 'configs/unseen_energy_campaign.yaml'


def verify_hashes(root: Path, hashes: dict[str, str]) -> None:
    for filename, expected in hashes.items():
        path = root / filename
        if digest(path) != expected:
            raise ValueError(f'Pinned input changed: {filename}')


def verify_predictor(root: Path = ROOT) -> None:
    seal = json.loads((root / SEAL.relative_to(ROOT)).read_text())
    verify_hashes(root, seal['files'])
    prediction = json.loads((root / 'docs/analysis/pi5-unseen-predictions-20261012/predictions.json').read_text())
    verify_hashes(root, prediction['source_hashes'])
    lock = json.loads((root / 'docs/analysis/pi5-final-predictor-lock-20261012/lock.json').read_text())
    verify_hashes(root, lock['source_hashes'])


def checkpoint_reference(audit: dict, root: Path = ROOT) -> dict:
    """Adapt the existing meta audit to the runners' hash-reference contract.

    This is not a second audit or a claim of numerical strict-state validation.
    Runtime load_state_dict(strict=True) and full-test accuracy remain operator work.
    """
    if (audit['status'] != 'verified_metadata'
            or tuple(r['model'] for r in audit['models']) != UNSEEN_CHECKPOINT_MODELS
            or not all(r['state_keys_shapes_dtypes_verified'] for r in audit['models'])):
        raise ValueError('Expected the three accepted meta-audited checkpoints')
    split_path = 'artifacts/eurosat_thesis_unseen_models/split_seed_42.json'
    return {
        'schema_version': '1.0', 'result_type': 'checkpoint_hash_reference',
        'source_audit': str(AUDIT.relative_to(ROOT)),
        'source_audit_sha256': digest(root / AUDIT.relative_to(ROOT)),
        'split': {'sha256': audit['source_hashes'][split_path]},
        'checkpoints': [{'path': str(root / r['checkpoint_path']),
                         'sha256': r['checkpoint_sha256'],
                         'strict_state_load': None,
                         'training_metadata': {'model_name': r['model']}}
                        for r in audit['models']],
        'notice': 'Hash reference from meta-only audit; no numerical CNN execution or local accuracy.'}


def write_new(path: Path, value: dict) -> None:
    with path.open('x') as handle:
        handle.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def register() -> None:
    verify_predictor()
    audit = json.loads(AUDIT.read_text())
    verify_hashes(ROOT, audit['source_hashes'])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reference = OUTPUT / 'checkpoint_reference.json'
    document = checkpoint_reference(audit)
    if reference.exists():
        if json.loads(reference.read_text()) != document:
            raise ValueError('Existing checkpoint reference differs; do not overwrite')
    else:
        write_new(reference, document)
    plan = prepare(CONFIG)
    if plan['attempt_count'] != 27 or tuple(plan['config']['models']) != UNSEEN_CHECKPOINT_MODELS:
        raise ValueError('Expected exactly 27 registered attempts for three fixed checkpoints')
    files = [SEAL, AUDIT, Path(__file__).resolve(), ROOT / 'configs/unseen_accuracy.yaml', ROOT / 'pyproject.toml']
    files += sorted((ROOT / 'src/energy_benchmark').rglob('*.py'))
    record = {'schema_version': '1.0', 'result_type': 'unseen_operator_registration',
              'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'status': 'registered_before_pi_execution', 'execution_performed': False,
              'input_hashes': {str(p.relative_to(ROOT)): digest(p) for p in files},
              'campaign_plan': plan,
              'accuracy_protocol': {'models': list(UNSEEN_CHECKPOINT_MODELS),
                                    'images_per_model': 4050, 'batch_size': 1,
                                    'threads': 4, 'device': 'cpu', 'dtype': 'float32'},
              'notice': 'Conditional software estimates; no physical energy validation. No new V3 fit.'}
    write_new(OUTPUT / 'registration.json', record)


def check() -> dict:
    record = json.loads((OUTPUT / 'registration.json').read_text())
    verify_hashes(ROOT, record['input_hashes'])
    verify_predictor()
    audit = json.loads(AUDIT.read_text())
    verify_hashes(ROOT, audit['source_hashes'])
    if prepare(CONFIG) != record['campaign_plan']:
        raise ValueError('Campaign inputs or execution order differ from registered plan')
    return record


def operator_commands(stage: str) -> list[list[str]]:
    if stage == 'accuracy':
        return [[sys.executable, '-m', 'energy_benchmark.cli', 'evaluate-images',
                 '--config', 'configs/unseen_accuracy.yaml', '--model', model]
                for model in UNSEEN_CHECKPOINT_MODELS]
    if stage == 'campaign':
        return [[sys.executable, '-m', 'energy_benchmark.benchmark.energy_campaign',
                 '--config', 'configs/unseen_energy_campaign.yaml', '--run']]
    raise ValueError('Unsupported operator stage')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--register', action='store_true', help='Create a new immutable schedule registration; no inference')
    modes.add_argument('--stage', choices=('accuracy', 'campaign'), help='Operator-only execution; omit for read-only checks')
    args = parser.parse_args(argv)
    try:
        if args.register:
            register()
        record = check()
        if args.stage:
            # Fresh processes per model/attempt, stop at the first failure.
            for command in operator_commands(args.stage):
                check()
                subprocess.run(command, cwd=ROOT, check=True)
        else:
            print(json.dumps({'status': 'verified_plan_only', 'registration': str(OUTPUT / 'registration.json'),
                              'attempt_count': record['campaign_plan']['attempt_count'],
                              'execution_order': record['campaign_plan']['schedule']}, indent=2))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'Unseen validation stopped: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
