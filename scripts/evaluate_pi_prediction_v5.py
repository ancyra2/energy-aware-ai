"""Evaluate the fixed exploratory V5 using saved records, never hardware.

Writes a register before fitting and refuses to overwrite any output directory.
All twenty architecture outcomes were known when this study was designed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import numpy as np
import yaml

from energy_benchmark.benchmark import static_prediction_v5 as model
from energy_benchmark.results.reusable import digest, write_csv
from verify_pi_reusable_dataset import verify as verify_package

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path('configs/pi_prediction_v5.yaml')
OUTPUT = Path('docs/analysis/pi5-prediction-v5-20261014')
IMPLEMENTATION = (
    'configs/pi_prediction_v5.yaml', 'docs/PI5_PREDICTION_V5_SPEC.md',
    'src/energy_benchmark/benchmark/static_prediction_v5.py',
    'src/energy_benchmark/benchmark/static_prediction_v4.py',
    'scripts/evaluate_pi_prediction_v5.py', 'scripts/verify_pi_prediction_v5.py',
    'scripts/plot_pi_prediction_v5.py', 'tests/test_pi_prediction_v5.py',
    'docs/analysis/pi5-prediction-literature-20261012/sources.json',
)


def write_json(path: Path, value: dict) -> None:
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def verify_protected(root: Path) -> dict[str, str]:
    """The package verifies historical sources; explicitly verify model/Word seals."""
    checks = {}
    files = ('docs/analysis/pi5-prediction-v4-20261014/seal.json',
             'docs/analysis/pi5-v4-prospective-20261014/seal.json',
             'docs/thesis-revisions/v11/delivery_manifest.json')
    for name in files:
        checks[name] = digest(root / name)
        data = json.loads((root / name).read_text())
        outputs = data.get('files', data.get('outputs'))
        for filename, expected in outputs.items():
            path = (root / filename).resolve()
            model.require(path.is_relative_to(root.resolve()), 'Protected path outside repository')
            model.require(digest(path) == expected, 'Protected output changed: ' + filename)
            checks[filename] = expected
    return dict(sorted(checks.items()))


def report_text(evaluation: dict, final: dict) -> str:
    text = ('# Exploratory Pi compute–weights V5\n\n'
        'All 20 architecture outcomes were known before this design. These are exploratory '
        'nested group-held-out results, not fresh prospective validation. Sixty condition means '
        'retain all 180 main runs. Eight groups keep every architecture and all its batches together; '
        'AlexNet and VGG are held out together. No diagnostic bridge rows enter fitting.\n\n'
        'The fixed six-feature log-target Ridge separates Conv2d/Linear MACs, retains FP32 parameter '
        'storage and saved logical activation IO, and uses batch-two/four indicators. '
        'Storage is four bytes per parameter, not measured traffic; Linear includes block MLPs. '
        'The seven-input common-data V4 reference is newly refitted on these same folds and labels; '
        'it is not frozen V4 or its original prospective score. Neither reference replaces V5.\n\n'
        '## Pooled held-out results\n\n'
        '| Target | Method | MAE | RMSE | MAPE (%) | R² | Equal-group MAE |\n'
        '|---|---|---:|---:|---:|---:|---:|\n')
    for row in evaluation['metrics']:
        if row['scope'] == 'pooled':
            r2 = 'unavailable' if row['r2'] is None else f"{row['r2']:.4f}"
            text += f"| {row['target']} | {row['method']} | {row['mae']:.4f} | {row['rmse']:.4f} | {row['mape_percent']:.2f} | {r2} | {row['equal_family_mae']:.4f} |\n"
    text += ('\nEnergy errors are in conditional software-estimated J/image; time errors are in measured '
        'pipeline wall ms/image. Inner selection minimizes original-unit equal-group MAE over alpha '
        '0.1/1/10/100 independently for each representation and target; exact ties favor larger alpha. '
        'Training scalers are fold-specific. Fits weight condition rows equally. Exp-only backtransform '
        'has no clipping, smearing or bias correction. Negative R² is retained.\n\n'
        '## V5 held-out groups\n\n| Target | Group | MAE | MAPE (%) | R² |\n|---|---|---:|---:|---:|\n')
    for row in evaluation['metrics']:
        if row['scope'] == 'family' and row['method'] == 'v5_compute_weights':
            r2 = 'unavailable' if row['r2'] is None else f"{row['r2']:.4f}"
            text += f"| {row['target']} | {row['group']} | {row['mae']:.4f} | {row['mape_percent']:.2f} | {r2} |\n"
    text += '\n## Selected outer-fold alpha\n\n| Group | Target | V5 | Common-data reference |\n|---|---|---:|---:|\n'
    for record in evaluation['fits']:
        text += f"| {record['held_out_family']} | {record['target']} | {record['selected_fits']['v5_compute_weights']['alpha']} | {record['selected_fits']['common_data_v4_reference']['alpha']} |\n"
    text += '\n## Batch-minimum matching (descriptive only)\n\n| Target | Method | Matches / 20 | Tied predictions |\n|---|---|---:|---:|\n'
    for target in model.TARGETS:
        for method in model.METHODS:
            rows = [r for r in evaluation['batch_selection'] if r['target'] == target and r['method'] == method]
            text += f"| {target} | {method} | {sum(r['match'] for r in rows)} / {len(rows)} | {sum(r['predicted_tie'] for r in rows)} |\n"
    primary = {target: final['targets'][target]['fits']['v5_compute_weights']['alpha'] for target in model.TARGETS}
    text += (f'\nAll-data exploratory V5 alpha: `{json.dumps(primary)}`. These fits use all known labels; '
        'their selection scores are not independent test scores. Coefficients are descriptive, not causal '
        'energy-per-operation values.\n\n'
        '## Interpretation and limits\n\n'
        'Compare representations only within this common dataset and grouping. Historical V3/V4 data '
        'partitions and scores cannot establish a controlled V5 improvement. Group choice was informed '
        'by previously observed outcomes; nested evaluation does not erase that selection history. '
        'Only eight groups are available, some containing one architecture. Batch rows and three repeats '
        'are not independent architectures. Pooling includes different campaign/kernel environments; '
        'their saved identities and repeat variation remain in `features.csv`. Range violations and all '
        'large residuals remain in `predictions.csv` and the figures.\n\n'
        'The energy target comes from PowerJoular nominal-write-time conditional software estimates. '
        'There is no local physical validation, known calibration error or observed per-layer energy. '
        'The model predicts these estimator-labelled pipeline costs. It does not predict validated '
        'whole-device energy, battery lifetime or carbon emissions. No same-window runtime or telemetry '
        'feature is used. Boundary frequency/utilization are not measured-interval time averages.\n\n'
        'V3/V4, negative prospective findings and thesis v11 remain unchanged. V5 is not a confirmed '
        'replacement. No feature/grid expansion, post-score tuning or exclusions followed this fit. '
        'Genuine prospective confirmation requires new untouched data and a separate fixed protocol.\n\n'
        'See `implementation_registration.json` for source paths/hashes and pre-fit choices; '
        '`evaluation.json` for every inner/outer fit; `verification.json` for independent arithmetic; '
        '`final_model.json` for exploratory coefficients. `metrics.csv` has group/model/batch scores. '
        'Plots show all held-out observations without deleting outliers.\n')
    return text


def run(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    model.require(output.is_relative_to(root / 'docs/analysis') or output.is_relative_to(root / 'artifacts/analysis'),
                  'Output must be within repository analysis directories')
    model.require(not output.exists(), 'Output exists; preserve it and use a new path')
    config = yaml.safe_load((root / CONFIG).read_text())
    directory = (root / config['dataset']['directory']).resolve()
    model.require(directory.is_relative_to(root), 'Dataset outside repository')
    verification = verify_package(directory / 'manifest.json', root)
    protected = verify_protected(root)
    dataset = json.loads((directory / 'dataset.json').read_text())
    rows = model.build_rows(dataset, config)
    sources = {name: digest(root / name) for name in IMPLEMENTATION}
    for path in (directory / 'manifest.json', directory / 'dataset.json'):
        sources[str(path.relative_to(root))] = digest(path)
    output.mkdir(parents=True)
    registered = datetime.now(timezone.utc).isoformat()
    write_json(output / 'implementation_registration.json', {
        'schema_version': '5.0', 'status': 'exploratory_known_outcomes_registered_before_new_fit',
        'created_at_utc': registered, 'all_outcomes_previously_observed': True,
        'hardware_execution_enabled': False, 'config': config,
        'source_hashes': sources, 'protected_hashes': protected,
        'saved_package_verification': verification, 'folds': model.historical.split_manifest(rows),
        'python': platform.python_version(), 'numpy': np.__version__, 'pyyaml': yaml.__version__,
        'frozen_v4_reference_refitted': False,
        'common_data_reference_is_separate_new_fit': True,
    })
    write_csv(output / 'features.csv', rows)
    evaluation = model.evaluate(rows)
    final = model.final_fit(rows)
    write_json(output / 'evaluation.json', {'schema_version': '5.0', 'status': 'exploratory_group_held_out',
        'completed_at_utc': datetime.now(timezone.utc).isoformat(), 'registered_at_utc': registered,
        'source_kind': 'model_estimate', 'local_physical_validation': False,
        'fresh_prospective_validation': False, **evaluation})
    write_json(output / 'final_model.json', {'schema_version': '5.0', **final})
    for name in ('predictions', 'metrics', 'batch_selection'):
        write_csv(output / (name + '.csv'), evaluation[name])
    (output / 'REPORT.md').write_text(report_text(evaluation, final), encoding='utf-8')
    model.require(protected == verify_protected(root), 'Protected records changed during fit')
    model.require(all(digest(root / name) == sha for name, sha in sources.items()), 'Registered source changed during fit')
    # Recheck underlying original files, not just the consolidated dataset.
    verify_package(directory / 'manifest.json', root)
    write_json(output / 'seal.json', {'schema_version': '5.0', 'status': 'exploratory_results_preserved',
        'source_hashes': sources, 'protected_hashes': protected, 'registered_at_utc': registered,
        'files': {str(p.relative_to(root)): digest(p) for p in sorted(output.iterdir()) if p.is_file()},
        'local_physical_validation': False, 'acquisition_performed': False})
    return {'output_directory': str(output), 'status': 'exploratory_results_preserved',
            'condition_count': len(rows), 'pooled_metrics': [r for r in evaluation['metrics'] if r['scope'] == 'pooled']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(ROOT, args.output), indent=2, allow_nan=False))
