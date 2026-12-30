"""Offline call-order diagnostics. Retain every repeat and every recorded latency."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics as st
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SELECTED = ('case-01', 'case-02', 'case-05', 'case-07')


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def describe(samples: list[int], bins: int = 10) -> dict[str, Any]:
    """Equal-count contiguous bins; >2x own-run median is descriptive, not exclusion."""
    if len(samples) < bins or any(type(x) is not int or x <= 0 for x in samples):
        raise ValueError('Require at least ten positive integer latency samples')
    median = st.median(samples)
    slow = [x > 2 * median for x in samples]
    longest = current = 0
    for flag in slow:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    blocks = []
    for i in range(bins):
        left, right = i * len(samples) // bins, (i + 1) * len(samples) // bins
        values = samples[left:right]
        blocks.append(dict(bin=i + 1, first_call=left + 1, last_call=right, call_count=len(values),
                           mean_us=st.mean(values) / 1000, median_us=st.median(values) / 1000,
                           p95_us=quantile(values, .95) / 1000,
                           slow_call_count=sum(slow[left:right]),
                           slow_percent=100 * sum(slow[left:right]) / len(values)))
    return dict(call_count=len(samples), mean_us=st.mean(samples) / 1000, median_us=median / 1000,
                p95_us=quantile(samples, .95) / 1000, max_us=max(samples) / 1000,
                first_decile_mean_us=blocks[0]['mean_us'], last_decile_mean_us=blocks[-1]['mean_us'],
                first_decile_median_us=blocks[0]['median_us'], last_decile_median_us=blocks[-1]['median_us'],
                slow_percent=100 * sum(slow) / len(samples), longest_slow_call_streak=longest,
                slow_threshold_us=2 * median / 1000, bins=blocks)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(source: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise ValueError('Output already exists; preserve previous analysis')
    manifest_path, summary_path = source / 'manifest.json', source / 'summary.json'
    manifest, summary = [json.loads(p.read_text()) for p in (manifest_path, summary_path)]
    if summary['manifest_sha256'] != digest(manifest_path):
        raise ValueError('Manifest hash mismatch')
    if summary['status'] != 'completed' or len(summary['execution_order']) != 36:
        raise ValueError('Expected the completed 36-repeat feasibility panel')
    hashes = {str(p.resolve()): digest(p) for p in (manifest_path, summary_path)}
    results, bin_rows, raw = [], [], []
    for attempt, planned in zip(summary['execution_order'], manifest['execution_order'], strict=True):
        path = source / attempt['result_file']
        run = json.loads(path.read_text())
        for field in ('case_id', 'run_id', 'round', 'sequence_index', 'repeat_index'):
            if run[field] != planned[field] or attempt[field] != planned[field]:
                raise ValueError(f'Execution identity mismatch: {path}: {field}')
        if run['manifest_sha256'] != digest(manifest_path) or run['status'] != 'completed':
            raise ValueError(f'Incomplete/unlinked run: {path}')
        if run['config'] != manifest['config']:
            raise ValueError(f'Configuration mismatch: {path}')
        values = describe(run['latency_ns'])
        if abs(values['mean_us'] - run['statistics']['mean_latency_us']) > 1e-8:
            raise ValueError(f'Mean mismatch: {path}')
        if len(run['latency_ns']) != run['statistics']['call_count']:
            raise ValueError(f'Count mismatch: {path}')
        if sum(run['latency_ns']) / 1e9 < run['config']['timing']['target_timed_s']:
            raise ValueError(f'Timed target not reached: {path}')
        phases = {x['phase']: x['snapshot'] for x in run['telemetry']}
        if not run['cooldown']['cooldown_threshold_met'] or phases['before_warmup']['cpu_temperature_c'] > 58:
            raise ValueError(f'Temperature admission failed: {path}')
        row = {key: run[key] for key in ('case_id', 'round', 'sequence_index', 'run_id')}
        row.update({key: value for key, value in values.items() if key != 'bins'})
        row.update(start_temperature_c=phases['before_warmup']['cpu_temperature_c'],
                   end_temperature_c=phases['after_measured']['cpu_temperature_c'],
                   frequency_before_hz=phases['after_warmup']['cpu_frequency_hz'],
                   frequency_after_hz=phases['after_measured']['cpu_frequency_hz'],
                   timer_control_fraction_percent=run['timer_control']['mean_latency_ns'] / (values['mean_us'] * 1000) * 100,
                   output_stride_matches_meta=run['observed_output']['stride_matches_meta_audit'])
        results.append(row)
        bin_rows.extend(dict(case_id=run['case_id'], round=run['round'], **b) for b in values['bins'])
        hashes[str(path.resolve())] = digest(path)
        raw.append(run)
    for case_id, expected in summary['cases'].items():
        means = [r['mean_us'] for r in results if r['case_id'] == case_id]
        if len(means) != 3 or abs(st.stdev(means) / st.mean(means) * 100 - expected['run_to_run_cv_percent']) > 1e-8:
            raise ValueError(f'Repeat CV mismatch: {case_id}')
    output.mkdir(parents=True)
    write_csv(output / 'repeat_diagnostics.csv', results)
    write_csv(output / 'call_order_deciles.csv', bin_rows)
    plot(raw, bin_rows, output)
    record = dict(schema_version='1.0', result_type='operation_latency_call_order_diagnostics',
                  source_directory=str(source.resolve()), source_hashes=hashes,
                  script_sha256=digest(Path(__file__)), selected_cases=list(SELECTED),
                  selection_reason='Four cases exceeding the pre-existing 10% repeat-CV review flag; post-outcome descriptive diagnostics.',
                  binning='Ten contiguous equal-count bins, not equal wall-time intervals.',
                  slow_definition='Call latency > 2 x own-run median; diagnostic only, no exclusions or corrected means.',
                  limitations=['Only durations and enclosing interval endpoints were recorded, not per-call start times.',
                               'Call order cannot identify exact wall-time or scheduler/DVFS events.',
                               'Correlated calls are not independent experimental repeats.',
                               'All three repeats and all calls are retained; no regression or protocol change.'],
                  outputs={p.name: digest(p) for p in output.iterdir()})
    (output / 'provenance.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def plot(raw: list[dict[str, Any]], bins: list[dict[str, Any]], output: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = {'case-01': 'Spatial Conv2d', 'case-02': 'Pointwise Conv2d', 'case-05': 'Linear', 'case-07': 'LayerNorm'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    for mode in ('deciles', 'raw'):
        fig, axes = plt.subplots(4, 3, figsize=(12, 11), sharey='row', constrained_layout=True)
        for i, case_id in enumerate(SELECTED):
            for j in range(3):
                ax = axes[i, j]
                run = next(r for r in raw if r['case_id'] == case_id and r['round'] == j + 1)
                values = [v / 1000 for v in run['latency_ns']]
                rows = [r for r in bins if r['case_id'] == case_id and r['round'] == j + 1]
                if mode == 'raw':
                    ax.scatter(range(1, len(values) + 1), values, s=2, alpha=.45, rasterized=True, color='#4c6a80')
                    ax.set_xlabel('Measured call index (all calls)')
                else:
                    for field, label, color in [('mean_us', 'Mean', '#0072B2'), ('median_us', 'Median', '#009E73'), ('p95_us', 'P95', '#D55E00')]:
                        ax.plot(range(1, 11), [r[field] for r in rows], marker='.', label=label, color=color)
                    ax.set_xlabel('Call-count decile (1–10)')
                ax.set_title(f'{names[case_id]} · repeat {j+1} · n={len(values):,}')
                if j == 0:
                    ax.set_ylabel('Latency (µs)')
                ax.set_ylim(bottom=0)
                ax.grid(alpha=.2)
        for i, case_id in enumerate(SELECTED):
            if mode == 'raw':
                maximum = max(max(r['latency_ns']) / 1000 for r in raw if r['case_id'] == case_id)
            else:
                maximum = max(max(r['mean_us'], r['median_us'], r['p95_us']) for r in bins if r['case_id'] == case_id)
            axes[i, 0].set_ylim(0, maximum * 1.08)
        if mode == 'deciles':
            axes[0, 0].legend(fontsize=8)
        fig.suptitle('Operation latency: call-order diagnostics\nAll calls retained; shared vertical scale within each operation', fontsize=13)
        for ext in ('png', 'pdf'):
            fig.savefig(output / f'call_order_{mode}.{ext}', dpi=160)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    analyze(args.source, args.output)
