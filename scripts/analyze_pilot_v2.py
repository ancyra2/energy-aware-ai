"""Offline v2 analysis. Reads raw JSON only; never imports/runs inference.

Plotting requires optional matplotlib in the analysis environment, not benchmark
runtime. Example: python scripts/analyze_pilot_v2.py SUMMARY_JSON OUTPUT_DIRECTORY
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    if summary['result_type'] != 'performance_pilot_v2' or summary['status'] != 'completed':
        raise ValueError('This analysis requires a completed v2 summary')
    repeats = summary['options']['repeats']
    model_count = len(summary['options']['models'])
    if repeats not in (3, 4) or model_count not in (1, 4):
        raise ValueError('This report supports one/four-model, three/four-round duration pilots')
    sources = {args.summary.resolve(): digest(args.summary)}
    runs = []
    for entry in summary['execution_order']:
        path = Path(entry['result_file'])
        if not path.exists():
            path = args.summary.parent / path.name
        sources[path.resolve()] = digest(path)
        raw = json.loads(path.read_text())
        metadata = raw['runtime_metadata']
        assert raw['status'] == 'completed'
        assert raw['run_id'] == entry['run_id'] and metadata['pilot_id'] == summary['pilot_id']
        assert metadata['model_name'] == entry['model']
        assert metadata['repeat_index'] == entry['repeat_index']
        ns = raw['latencies_ns']
        assert len(ns) == metadata['measured_iterations'] and all(x > 0 for x in ns)
        values = [x / 1e6 for x in ns]
        stats = raw['statistics']
        assert stats['wall_clock_measured_duration_s'] >= metadata['target_duration_s']
        for key, calculated in [('mean_latency_ms', statistics.mean(values)),
                                ('median_latency_ms', statistics.median(values)),
                                ('p95_latency_ms', percentile(values, .95)),
                                ('summed_inference_duration_s', sum(ns) / 1e9)]:
            assert math.isclose(stats[key], calculated, rel_tol=1e-10, abs_tol=1e-10), key
        phases = {item['phase']: item['snapshot'] for item in raw['telemetry']}
        assert set(phases) == {'before_cooldown', 'before_warmup', 'after_warmup', 'after_measured'}
        assert phases['before_warmup']['cpu_temperature_c'] <= raw['cooldown']['cooldown_threshold_c']
        n = len(values)
        median = statistics.median(values)
        runs.append({
            'model': entry['model'], 'round': entry['round'], 'sequence_index': entry['sequence_index'],
            'run_id': raw['run_id'], 'iterations': n, 'statistics': stats,
            'temperatures_c': {key: phases[key]['cpu_temperature_c'] for key in phases},
            'cooldown_s': raw['cooldown']['cooldown_duration_actual_s'],
            'fifth_mean_latency_ms': [statistics.mean(values[n*i//5:n*(i+1)//5]) for i in range(5)],
            'above_1_5_median_iteration_indices': [i+1 for i, value in enumerate(values) if value > 1.5*median],
            'latencies_ms': values,
        })
    assert len(runs) == summary['completed_run_count'] == model_count * repeats
    for name, model in summary['models'].items():
        selected = [run for run in runs if run['model'] == name]
        assert len(selected) == repeats
        means = [run['statistics']['mean_latency_ms'] for run in selected]
        assert math.isclose(model['run_mean_latency_cv_percent'], 100*statistics.stdev(means)/statistics.mean(means))
        pooled = [x for run in selected for x in run['latencies_ms']]
        assert math.isclose(model['statistics']['p95_latency_ms'], percentile(pooled, .95))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    args.output.mkdir(parents=True, exist_ok=True)
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']
    models = summary['options']['models']
    fig, axes = plt.subplots(1 if model_count == 1 else 2, 1 if model_count == 1 else 2,
                             figsize=(12, 5) if model_count == 1 else (13, 8),
                             squeeze=False, constrained_layout=True)
    for ax, name in zip(axes.flat, models):
        for run in [r for r in runs if r['model'] == name]:
            ax.plot(range(1, run['iterations']+1), run['latencies_ms'], lw=.8, alpha=.85,
                    color=colors[run['round']-1], label=f"Round {run['round']} (n={run['iterations']})")
        ax.set(title=name, xlabel='Measured inference index (one-based)', ylabel='Latency (ms)')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle('Performance Pilot v2 — raw forward latencies\nDevelopment pilot; all samples retained; independent panel scales')
    for ext in ('png', 'svg'):
        fig.savefig(args.output/f'latency_sequences.{ext}', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    x = [r['sequence_index'] for r in runs]
    for phase, label, color in zip(('before_warmup','after_warmup','after_measured'),
                                   ('Before warm-up','After warm-up','After measured'), colors):
        axes[0].scatter(x, [r['temperatures_c'][phase] for r in runs], label=label, color=color, s=40)
    axes[0].axhline(summary['options']['start_temp_max'], color='#555555', ls='--', label=f"{summary['options']['start_temp_max']:g} C pre-warm-up threshold")
    axes[0].set(ylabel='Boundary temperature (C)', title='Discrete boundary readings — not continuous thermal traces')
    axes[0].legend(ncol=2, fontsize=9)
    axes[1].bar(x, [r['cooldown_s'] for r in runs], color='#0072B2')
    axes[1].set(ylabel='Actual cooldown (s)', xlabel='Execution sequence / model', title='Passive cooldown before each run')
    labels = [f"{r['sequence_index']}\n{r['model'].replace('mobilenet_v3_small','Mobile').replace('efficientnet_b0','EffNet').replace('resnet','R')}" for r in runs]
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.grid(axis='y', alpha=.2)
        for boundary in (model_count * i + .5 for i in range(1, repeats)): ax.axvline(boundary, color='gray', ls=':', alpha=.6)
    fig.suptitle('Performance Pilot v2 — thermal admission and cooldown\nDotted separators indicate rounds; development data')
    for ext in ('png', 'svg'):
        fig.savefig(args.output/f'thermal_boundaries.{ext}', dpi=160)
    plt.close(fig)
    # Store derived diagnostics, not another copy of all raw samples.
    for run in runs:
        del run['latencies_ms']
    output = {
        'analysis_schema_version': '1.0', 'pilot_id': summary['pilot_id'],
        'source_sha256': {str(path): sha for path, sha in sources.items()},
        'script_sha256': digest(Path(__file__)),
        'matplotlib_version': matplotlib.__version__,
        'notes': ['Offline descriptive analysis; no samples excluded.',
                  'Fifths partition inference indices, not elapsed wall time.',
                  '1.5 x within-run median is a post-hoc visual diagnostic, not an exclusion rule.',
                  'Operator reports applications open in v1, closed in v2; not recorded as an OS audit.',
                  'No causal v1-v2 performance comparison.'],
        'runs': runs,
    }
    for path, sha in sources.items():
        assert digest(path) == sha, f'Raw source changed: {path}'
    (args.output/'diagnostics.json').write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    print(f'Validated {len(runs)} runs; hashes unchanged; figures and diagnostics: {args.output}')


if __name__ == '__main__':
    main()
