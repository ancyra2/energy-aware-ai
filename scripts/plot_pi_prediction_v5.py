"""Plot every saved exploratory V5 held-out value; never refit or exclude."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def plot(directory: Path) -> dict:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    saved = json.loads((directory / 'evaluation.json').read_text())
    rows = [r for r in saved['predictions'] if r['method'] == 'v5_compute_weights']
    groups = sorted({r['family_group'] for r in rows})
    colors = plt.get_cmap('tab10')
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
    plt.rcParams.update({'font.size': 9, 'svg.hashsalt': 'pi-static-v5'})
    outputs = []
    for target, name, unit in (
        ('conditional_estimated_energy_j_per_image', 'estimated_energy', 'Conditional estimated J/image'),
        ('pipeline_ms_per_image', 'pipeline_time', 'Measured pipeline ms/image'),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
        subset = [r for r in rows if r['target'] == target]
        for i, group in enumerate(groups):
            values = [r for r in subset if r['family_group'] == group]
            x = [r['actual'] for r in values]
            axes[0].scatter(x, [r['predicted'] for r in values], marker=markers[i], color=colors(i), label=group, s=40)
            axes[1].scatter(x, [r['residual'] for r in values], marker=markers[i], color=colors(i), s=40)
        maximum = max(max(r['actual'], r['predicted']) for r in subset) * 1.06
        axes[0].plot([0, maximum], [0, maximum], 'k--', lw=1, label='y = x')
        axes[0].set(xlabel='Observed (' + unit + ')', ylabel='Held-out prediction', xlim=(0, maximum), ylim=(0, maximum))
        axes[1].axhline(0, color='black', linestyle='--', lw=1)
        axes[1].set(xlabel='Observed (' + unit + ')', ylabel='Prediction − observed (' + unit + ')')
        for ax in axes: ax.grid(alpha=.2)
        axes[0].legend(fontsize=7)
        fig.suptitle('Exploratory V5: nested group-held-out; all prior outcomes known')
        for suffix in ('png', 'svg'):
            path = directory / f'v5_{name}_held_out.{suffix}'
            if path.exists(): raise ValueError('Preserve existing figure: ' + str(path))
            fig.savefig(path, dpi=180, metadata={'Date': None} if suffix == 'svg' else {})
            outputs.append(str(path.relative_to(ROOT)))
        plt.close(fig)
    return {'figure_paths': outputs, 'plotted_condition_rows_per_target': 60,
            'caption': 'All 60 condition means. Energy is conditional PowerJoular software-estimated J/image '
            'without local physical validation; pipeline time is measured wall ms/image. '
            'Groups use distinct markers. Residual = prediction minus observed. '
            'All outcomes were previously known; no outliers removed and no prospective V5 validation claimed.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'docs/analysis/pi5-prediction-v5-20261014')
    args = parser.parse_args(); print(json.dumps(plot(args.directory), indent=2))
