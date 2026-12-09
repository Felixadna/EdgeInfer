"""Summarize the raw CSV, graph, RSS and score files from the two final hosts."""

import argparse
import csv
import json
from pathlib import Path
import re
import statistics


VARIANTS = ('independent', 'reuse', 'blas', 'fusion', 'combined')
LABELS = ('Legacy\nIndependent', 'Legacy\nReuse', 'Packed BLAS', 'BLAS + fusion', 'All + INT8')


def summarize(run, mode, scope):
    totals = []
    medians = []
    rss = []
    peaks = []
    classes = set()
    score_rounds = []
    for index in range(1, 4):
        stem = run / f'{mode}-{scope}-{index}'
        with stem.with_suffix('.csv').open(newline='', encoding='utf-8') as source:
            rows = list(csv.DictReader(source))
        if len(rows) != 35 or any(row['scope'] != scope for row in rows):
            raise ValueError(f'Unexpected sample count or scope in {stem}')
        samples = [float(row['total_ms']) for row in rows]
        totals.extend(samples)
        medians.append(statistics.median(samples))
        classes.update(int(row['top1']) for row in rows)
        match = re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)',
                          stem.with_suffix('.rss.txt').read_text(encoding='utf-8'))
        if not match:
            raise ValueError(f'No peak RSS found in {stem}')
        rss.append(int(match[1]))
        score_rounds.append([float(value) for value in
                             stem.with_suffix('.logits.txt').read_text().split()])
        graph_file = stem.with_suffix('.stats.json')
        if graph_file.exists():
            peaks.append(json.loads(graph_file.read_text(encoding='utf-8')))
    if any(len(scores) != 1000 for scores in score_rounds):
        raise ValueError(f'Expected 1000 scores for {run} / {mode} / {scope}')
    if peaks and (len(peaks) != 3 or any(entry != peaks[0] for entry in peaks)):
        raise ValueError(f'Inconsistent graph statistics for {run} / {mode} / {scope}')
    percentiles = statistics.quantiles(totals, n=100, method='inclusive')
    return ({'samples': len(totals), 'mean_ms': statistics.mean(totals),
             'p50_ms': statistics.median(totals), 'p95_ms': percentiles[94],
             'p99_ms': percentiles[98], 'round_p50_ms': medians, 'peak_rss_kib': rss,
             'top1': sorted(classes), 'graph': peaks[0] if peaks else None}, score_rounds)


def compare_scores(candidate, baseline):
    return max(abs(left - right) for x, y in zip(candidate, baseline, strict=True)
               for left, right in zip(x, y, strict=True))


def draw(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), sharey=True, layout='constrained')
    colors = ['#9BA9B6', '#71879C', '#397F89', '#24717C', '#123C52']
    for axis, platform in zip(axes, ('x86-64', 'ARM64'), strict=True):
        values = [summary[platform]['forward'][key] for key in VARIANTS]
        medians = [entry['p50_ms'] for entry in values]
        bars = axis.bar(range(len(medians)), medians, color=colors, width=0.66)
        for index, (height, entry) in enumerate(zip(medians, values, strict=True)):
            lower, upper = min(entry['round_p50_ms']), max(entry['round_p50_ms'])
            axis.vlines(index, lower, upper, linewidth=1.3, color='#20252B')
            axis.hlines([lower, upper], index - 0.08, index + 0.08, color='#20252B')
            axis.text(index, max(height, upper) + 8, f'{height:.1f}', ha='center', fontsize=9)
        axis.set_xticks(range(len(bars)), LABELS, fontsize=8)
        axis.set_title(platform, fontsize=12, loc='left', weight='bold')
        axis.grid(axis='y', color='#DFE5EA', linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right', 'left']].set_visible(False)
    axes[0].set_ylabel('Forward latency, P50 (ms)')
    axes[0].set_ylim(0, 315)
    figure.suptitle('ResNet18 CPU inference · cumulative ablation', weight='bold')
    figure.supxlabel('One pinned thread, 3 × 35 samples per variant. Whiskers show the range of round medians.',
                      fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor='white')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('x86', type=Path)
    parser.add_argument('arm64', type=Path)
    parser.add_argument('--m6', action='store_true', help='Summarize the FP32 and INT8 runs')
    parser.add_argument('--plot', type=Path)
    args = parser.parse_args()
    summary = {}
    for name, run in (('x86-64', args.x86), ('ARM64', args.arm64)):
        scopes = {'forward': ('fp32', 'int8')} if args.m6 else {
            'forward': VARIANTS, 'end_to_end': ('independent', 'combined')}
        summary[name] = {}
        for scope, variants in scopes.items():
            results = {}
            for variant in variants:
                metrics, logits = summarize(run, variant, scope)
                if variant == variants[0]:
                    baseline = logits
                metrics['max_abs_logit_vs_baseline'] = compare_scores(logits, baseline)
                results[variant] = metrics
            summary[name][scope] = results
    if args.plot:
        if args.m6:
            parser.error('--plot requires the final cumulative ablation')
        draw(summary, args.plot)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
