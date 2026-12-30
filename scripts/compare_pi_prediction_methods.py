"""Numerical exploratory method comparison on saved data; no thesis report."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import yaml

from energy_benchmark.benchmark import method_comparison as m
from energy_benchmark.results.reusable import digest, write_csv
from evaluate_pi_prediction_v5 import verify_protected, write_json
from verify_pi_reusable_dataset import verify as verify_package

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path('configs/pi_method_comparison_v1.yaml')
CODE = (str(CONFIG), 'docs/PI5_METHOD_COMPARISON_V1_SPEC.md',
        'src/energy_benchmark/benchmark/method_comparison.py',
        'scripts/compare_pi_prediction_methods.py', 'scripts/verify_pi_method_comparison.py',
        'tests/test_method_comparison.py',
        'docs/analysis/pi5-prediction-literature-20261012/REPORT.md',
        'docs/analysis/pi5-prediction-literature-20261012/sources.json')


class FitArchive:
    """Lossless fitted-state records, with each payload hash-linked to tables."""
    def __init__(self, path: Path):
        self.raw = path.open('xb')
        self.stream = gzip.GzipFile(filename='', mode='wb', fileobj=self.raw, mtime=0)
        self.count = 0

    def append(self, value: dict) -> dict:
        self.count += 1
        record = {'fit_id': f'fit_{self.count:06d}', **value}
        encoded = json.dumps(record, sort_keys=True, allow_nan=False, separators=(',', ':')).encode('utf-8')
        self.stream.write(encoded + b'\n')
        return {'fit_id': record['fit_id'], 'payload_sha256': hashlib.sha256(encoded).hexdigest()}

    def close(self) -> None:
        self.stream.close()
        self.raw.close()


def protected_hashes(root: Path) -> dict[str, str]:
    protected = verify_protected(root)
    base = root / 'docs/analysis/pi5-prediction-v5-20261014'
    for name in ('seal.json', 'postprocessing_seal.json'):
        source = base / name
        protected[str(source.relative_to(root))] = digest(source)
        document = json.loads(source.read_text())
        for group in ('source_hashes', 'protected_hashes', 'files', 'source_code_sha256'):
            for filename, expected in document.get(group, {}).items():
                path = (root / filename).resolve()
                m.require(path.is_relative_to(root) and digest(path) == expected, 'Protected V5 changed: ' + filename)
                protected[filename] = expected
    return dict(sorted(protected.items()))


def crosscheck_v5(evaluation: dict, root: Path) -> dict:
    previous = json.loads((root / 'docs/analysis/pi5-prediction-v5-20261014/evaluation.json').read_text())
    m.require(previous['folds'] == evaluation['folds'], 'V5 fold identities differ')
    old = {(r['condition_id'], r['target']): r for r in previous['predictions'] if r['method'] == 'v5_compute_weights'}
    new = [r for r in evaluation['predictions'] if r['method'] == 'ridge_log']
    m.require(len(new) == len(old) == 120, 'V5 prediction coverage differs')
    import math
    maximum = 0.
    for row in new:
        reference = old[(row['condition_id'], row['target'])]
        m.require(row['actual'] == reference['actual'] and row['selected_params']['alpha'] == reference['selected_alpha'],
                  'V5 unchanged labels/alpha differ')
        m.require(math.isclose(row['predicted'], reference['predicted'], rel_tol=1e-10, abs_tol=1e-10),
                  'V5 reference reproduction differs')
        maximum = max(maximum, abs(row['predicted'] - reference['predicted']))
    return {'status': 'matched_frozen_v5_oof_predictions_and_alphas', 'prediction_count': 120,
            'maximum_prediction_absolute_difference': maximum}


def run(root: Path, output: Path, archive: Path) -> dict:
    root, output, archive = root.resolve(), output.resolve(), archive.resolve()
    m.require(output.is_relative_to(root / 'docs/analysis') or output.is_relative_to(root / 'artifacts/analysis'),
              'Tables must be within repository analysis directories')
    m.require(archive.is_relative_to(root / 'artifacts/analysis'), 'Fit archive must be within ignored analysis artifacts')
    m.require(not output.exists() and not archive.exists(), 'Existing outputs must be preserved; choose fresh paths')
    config = yaml.safe_load((root / CONFIG).read_text())
    m.validate_config(config)
    dataset_dir = (root / config['source_dataset']).resolve()
    v5_path = (root / config['source_v5_config']).resolve()
    m.require(dataset_dir.is_relative_to(root) and v5_path.is_relative_to(root), 'Input outside repository')
    package_proof = verify_package(dataset_dir / 'manifest.json', root)
    protected = protected_hashes(root)
    dataset = json.loads((dataset_dir / 'dataset.json').read_text())
    rows = m.build_rows(dataset, yaml.safe_load(v5_path.read_text()), config)
    sources = {name: digest(root / name) for name in CODE}
    for path in (dataset_dir / 'dataset.json', dataset_dir / 'manifest.json', v5_path):
        sources[str(path.relative_to(root))] = digest(path)
    m.require('torch' not in sys.modules and 'torchvision' not in sys.modules, 'Inference runtime must not initialize')
    output.mkdir(parents=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    registered = datetime.now(timezone.utc).isoformat()
    folds = m.v5.historical.split_manifest(rows)
    write_json(output / 'registration.json', {'schema_version': '1.0', 'status': 'exploratory_registered_before_fit',
        'created_at_utc': registered, 'config': config, 'source_hashes': sources, 'protected_hashes': protected,
        'saved_package_verification': package_proof, 'outer_folds': folds,
        'inner_folds': {f['held_out_family']: m.v5.historical.split_manifest(
            [r for r in rows if r['condition_id'] in f['training_condition_ids']]) for f in folds},
        'archive_path': str(archive.relative_to(root)), 'numpy_version': np.__version__,
        'python_version': platform.python_version(), 'all_outcomes_previously_observed': True,
        'word_editing_or_formal_thesis_report': False, 'hardware_execution': False,
        'final_all_data_deployment_fit': False, 'local_physical_validation': False})
    write_csv(output / 'features.csv', rows)
    writer = FitArchive(archive)
    try:
        evaluation = m.evaluate(rows, writer.append)
        m.require(writer.count == 3504, 'Unexpected registered fit count')
        old_check = crosscheck_v5(evaluation, root)
    except Exception as error:
        write_json(output / 'failure.json', {'status': 'failed_preserved_no_candidate_drop',
            'reason': f'{type(error).__name__}: {error}', 'fit_records_written': writer.count,
            'archive_path': str(archive.relative_to(root))})
        raise
    finally:
        writer.close()
    write_json(output / 'evaluation.json', {'schema_version': '1.0', 'status': 'exploratory_method_comparison',
        'registered_at_utc': registered, 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_kind': 'model_estimate', 'local_physical_validation': False,
        'fresh_prospective_validation': False, 'word_or_formal_thesis_report': False,
        'archive_path': str(archive.relative_to(root)), 'fit_record_count': writer.count,
        'archive_sha256': digest(archive), 'frozen_v5_crosscheck': old_check, **evaluation})
    for name in ('predictions', 'metrics', 'batch_selection'):
        write_csv(output / (name + '.csv'), evaluation[name])
    selected = []
    for record in evaluation['selections']:
        for method, choice in record['selected_by_method'].items():
            selected.append({'outer_group': record['held_out_family'], 'target': record['target'],
                             'method': method, **choice})
        selected.append({'outer_group': record['held_out_family'], 'target': record['target'],
                         'method': 'nested_method_selection', **record['joint_selection']})
        selected[-1]['selected_method'] = selected[-1].pop('method')
        selected[-1]['method'] = 'nested_method_selection'
    write_csv(output / 'selections.csv', selected)
    m.require(protected_hashes(root) == protected, 'Historical evidence changed during fitting')
    m.require(all(digest(root / name) == expected for name, expected in sources.items()), 'Registered input changed during fitting')
    verify_package(dataset_dir / 'manifest.json', root)
    write_json(output / 'seal.json', {'schema_version': '1.0', 'status': 'exploratory_numerical_results_preserved',
        'source_hashes': sources, 'protected_hashes': protected,
        'files': {**{str(p.relative_to(root)): digest(p) for p in sorted(output.iterdir()) if p.is_file()},
                  str(archive.relative_to(root)): digest(archive)},
        'local_physical_validation': False, 'formal_thesis_report': False})
    return {'status': 'exploratory_numerical_results_preserved', 'tables': str(output),
            'fit_records': writer.count, 'pooled_metrics': [r for r in evaluation['metrics'] if r['scope'] == 'pooled']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = yaml.safe_load((ROOT / CONFIG).read_text())['outputs']
    parser.add_argument('--output', type=Path, default=ROOT / defaults['tables'])
    parser.add_argument('--fit-archive', type=Path, default=ROOT / defaults['fit_archive'])
    args = parser.parse_args()
    print(json.dumps(run(ROOT, args.output, args.fit_archive), indent=2, allow_nan=False))
