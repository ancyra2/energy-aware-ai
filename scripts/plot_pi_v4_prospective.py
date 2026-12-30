"""Plot every sealed method's saved test errors, without fitting or clipping."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = [('v4_joint_selection', 'Frozen V4'), ('expanded_v3_reference', 'Expanded V3 reference'),
    ('training_median', 'Training median'), ('frozen_old_data_v3', 'Frozen old-data V3')]
STYLES = {'alexnet': ('AlexNet', '#0072B2', 'o'), 'vgg11_bn': ('VGG11-BN', '#D55E00', 's'),
    'googlenet': ('GoogLeNet', '#009E73', '^')}


def digest(path: Path) -> str:
    with path.open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def build(evaluation: Path, output: Path) -> dict:
    evaluation, output = evaluation.resolve(), output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / 'docs/analysis'): raise ValueError('Choose a fresh separate figure directory')
    value = json.loads(evaluation.read_text())
    if value['status'] != 'audited_completed_test' or value['refitting_performed'] is not False: raise ValueError('Expected preserved audited cost test')
    for path, checksum in value['source_hashes'].items():
        if digest(ROOT / path) != checksum: raise ValueError('Evaluation source changed: ' + path)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    output.mkdir(parents=True)
    figures = []
    for target, stem, title, unit in (
        ('conditional_estimated_energy_j_per_image', 'conditional_energy', 'Conditional software-estimated energy', 'J/image'),
        ('pipeline_ms_per_image', 'pipeline_time', 'pipeline time', 'ms/image')):
        selected = [r for r in value['compared_predictions'] if r['target'] == target]
        if len(selected) != 36: raise ValueError('Missing method/condition plot points')
        lower = min(0., min(min(r['actual'] - r['repeat_sample_sd'], r['predicted']) for r in selected))
        upper = max(max(r['actual'] + r['repeat_sample_sd'], r['predicted']) for r in selected)
        span = upper - lower or 1.
        low, high = lower - .06 * span, upper + .08 * span
        residual_bound = max(abs(r['residual_predicted_minus_actual']) for r in selected) * 1.1 or 1.
        fig, axes = plt.subplots(4, 2, figsize=(11.8, 13.2))
        for index, (method, label) in enumerate(METHODS):
            rows = [r for r in selected if r['method'] == method]
            if len({r['condition_id'] for r in rows}) != 9: raise ValueError('Missing unique method points')
            ax, residual = axes[index]
            ax.plot([low, high], [low, high], '--', color='0.4', lw=.8, zorder=1)
            residual.axhline(0, color='0.4', ls='--', lw=.8, zorder=1)
            for name, (model_label, color, marker) in STYLES.items():
                group = [r for r in rows if r['model'] == name]
                ax.errorbar([r['actual'] for r in group], [r['predicted'] for r in group],
                    xerr=[r['repeat_sample_sd'] for r in group], color=color, marker=marker, linestyle='none',
                    capsize=2, markersize=5, label=model_label, zorder=3)
                residual.scatter([r['actual'] for r in group], [r['residual_predicted_minus_actual'] for r in group],
                    color=color, marker=marker, s=30, zorder=3)
            score = next(r for r in value['metrics'] if r['target'] == target and r['method'] == method and r['scope'] == 'pooled')
            ax.set(xlim=(low, high), ylim=(low, high), ylabel=f'Prediction ({unit})', title=label)
            ax.text(.03, .96, f"MAE {score['mae']:.3f} {unit} · MAPE {score['mape_percent']:.1f}%\nR² {score['r2']:.3f}",
                transform=ax.transAxes, va='top', fontsize=8, bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none'})
            residual.set(xlim=(low, high), ylim=(-residual_bound, residual_bound), ylabel=f'Predicted − observed ({unit})', title=label + ' residuals')
            for panel in (ax, residual): panel.grid(alpha=.18); panel.set_axisbelow(True)
        xlabel = f'Observed conditional software estimate ({unit})' if target.startswith('conditional') else f'Observed pipeline wall time ({unit})'
        for panel in axes[-1]: panel.set_xlabel(xlabel)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .045), ncol=3, frameon=False)
        fig.suptitle('Preserved prospective test — ' + title, fontsize=13)
        fig.text(.5, .027, 'Nine condition means · three architectures · horizontal bars: three-repeat sample SD, not confidence intervals', ha='center', fontsize=8)
        fig.text(.5, .012, 'All frozen forecasts/errors retained, including negative references; energy labels lack physical validation.', ha='center', fontsize=8)
        fig.subplots_adjust(left=.08, right=.98, top=.94, bottom=.11, hspace=.38, wspace=.27)
        for ext in ('png', 'pdf', 'svg'): fig.savefig(output / f'{stem}.{ext}', dpi=160, facecolor='white')
        plt.close(fig)
        figures.append({'target': target, 'points_per_method': 9, 'methods': [m for m, _ in METHODS], 'clipping_or_exclusion': False})
    manifest = {'schema_version': '4.1', 'result_type': 'frozen_v4_prospective_figures',
        'evaluation_sha256': digest(evaluation), 'script_sha256': digest(Path(__file__)),
        'matplotlib_version': matplotlib.__version__, 'figures': figures,
        'refitting_performed': False, 'local_physical_validation': False,
        'caption': 'Sealed forecasts versus three-repeat cost means. Horizontal SD is descriptive. All methods, negative references and signed residuals retained. Conditional energy labels are software estimates, not physical measurements.',
        'output_hashes': {p.name: digest(p) for p in sorted(output.iterdir())}}
    with (output / 'manifest.json').open('x') as stream: stream.write(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--evaluation', type=Path, default=ROOT / 'docs/analysis/pi5-v4-prospective-20261014/evaluation.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/analysis/pi5-v4-prospective-figures-20261014')
    args = parser.parse_args(); build(args.evaluation, args.output); print(args.output.resolve())
