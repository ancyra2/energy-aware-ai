"""Plot sealed V4 OOF predictions; no fitting, cost acquisition or CNN import."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {'residual': ('Residual', '#0072B2', 'o'), 'mbconv_mobile': ('MBConv / mobile', '#E69F00', 's'),
    'densenet': ('DenseNet', '#009E73', '^'), 'shufflenet': ('ShuffleNet', '#CC79A7', 'D'),
    'convnext': ('ConvNeXt', '#D55E00', 'P'), 'squeezenet': ('SqueezeNet', '#56B4E9', 'X')}


def digest(path: Path) -> str:
    with path.open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def build(evaluation: Path, output: Path) -> dict:
    evaluation, output = evaluation.resolve(), output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / 'docs/analysis'):
        raise ValueError('Choose a fresh separate docs/analysis figure directory')
    seal = json.loads((evaluation / 'seal.json').read_text())
    if seal['status'] != 'locked_before_cost_tests': raise ValueError('Missing V4 seal')
    for name, checksum in seal['files'].items():
        if digest(ROOT / name) != checksum: raise ValueError('Sealed artifact changed: ' + name)
    for name, checksum in seal['source_hashes'].items():
        if digest(ROOT / name) != checksum: raise ValueError('Sealed source changed: ' + name)
    result = json.loads((evaluation / 'evaluation.json').read_text())
    source = evaluation / 'out_of_fold_predictions.csv'
    if digest(source) != result['output_hashes'][source.name]: raise ValueError('OOF CSV changed')
    with source.open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['method'] == 'v4_joint_selection']
    if len(rows) != 102: raise ValueError('Expected 102 joint-selection OOF points')
    for row in rows:
        for key in ('actual', 'predicted', 'residual'): row[key] = float(row[key])
        if not all(math.isfinite(row[k]) for k in ('actual', 'predicted', 'residual')): raise ValueError('Nonfinite plot data')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    output.mkdir(parents=True)
    figures = []
    for target, stem, title, unit, x_label in (
        ('conditional_estimated_energy_j_per_image', 'conditional_energy', 'Conditional software-estimated energy', 'J/image', 'Observed conditional software estimate (J/image)'),
        ('pipeline_ms_per_image', 'pipeline_time', 'Measured pipeline time', 'ms/image', 'Observed pipeline time (ms/image)')):
        subset = [r for r in rows if r['target'] == target]
        if len({r['condition_id'] for r in subset}) != 51: raise ValueError('Missing OOF conditions')
        score = next(r for r in result['metrics'] if r['target'] == target and r['method'] == 'v4_joint_selection' and r['scope'] == 'pooled')
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.8))
        top = max(max(r['actual'], r['predicted']) for r in subset) * 1.08
        axes[0].plot([0, top], [0, top], '--', color='0.4', lw=1, label='Identity: y = x', zorder=1)
        axes[1].axhline(0, color='0.4', ls='--', lw=1, zorder=1)
        for group, (label, color, marker) in GROUPS.items():
            points = [r for r in subset if r['family_group'] == group]
            for ax, key in ((axes[0], 'predicted'), (axes[1], 'residual')):
                ax.scatter([r['actual'] for r in points], [r[key] for r in points], color=color, marker=marker,
                    label=label, s=42, edgecolors='black', linewidths=.35, alpha=.85, zorder=3)
        axes[0].set(xlabel=x_label, ylabel=f'Predicted ({unit})', xlim=(0, top), ylim=(0, top))
        axes[0].set_aspect('equal', adjustable='box')
        axes[0].text(.04, .96, f"MAE = {score['mae']:.3f} {unit}\nR² = {score['r2']:.3f}", transform=axes[0].transAxes,
            va='top', bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none'})
        residual_limit = max(abs(r['residual']) for r in subset) * 1.15 or 1.0
        axes[1].set(xlabel=x_label, ylabel=f'Predicted − observed ({unit})', ylim=(-residual_limit, residual_limit))
        for ax in axes: ax.grid(alpha=.2); ax.set_axisbelow(True)
        fig.suptitle(title + ' — registered V4 joint selection', fontsize=13)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .08), ncol=4, frameon=False, fontsize=9)
        fig.text(.5, .04, '51 condition means · six family-held-out folds · exploratory mixed-campaign data', ha='center', fontsize=9)
        fig.text(.5, .012, 'Energy axis contains software estimates without physical validation; no prospective test costs shown.', ha='center', fontsize=8)
        fig.subplots_adjust(left=.08, right=.98, bottom=.27, top=.87, wspace=.33)
        for extension in ('png', 'pdf', 'svg'):
            fig.savefig(output / f'{stem}.{extension}', dpi=180, facecolor='white')
        plt.close(fig)
        figures.append({'target': target, 'point_count': 51, 'method': 'v4_joint_selection', 'clipping_or_filtering': False})
    manifest = {'schema_version': '4.0', 'result_type': 'v4_oof_prediction_figures',
        'evaluation_seal_sha256': digest(evaluation / 'seal.json'), 'source_csv_sha256': digest(source),
        'script_sha256': digest(Path(__file__)), 'matplotlib_version': matplotlib.__version__, 'figures': figures,
        'fitting_performed': False, 'prospective_cost_labels_loaded': False, 'local_physical_validation': False,
        'output_hashes': {p.name: digest(p) for p in sorted(output.iterdir())}}
    with (output / 'manifest.json').open('x') as stream: stream.write(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--evaluation', type=Path, default=ROOT / 'docs/analysis/pi5-prediction-v4-20261014')
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/analysis/pi5-prediction-v4-figures-20261014')
    args = parser.parse_args()
    build(args.evaluation, args.output)
    print(args.output.resolve())
