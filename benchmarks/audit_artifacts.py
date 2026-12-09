"""Recompute experiment claims from CSV, logits, labeled inputs and GoogleTest XML."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import tarfile
import xml.etree.ElementTree as ET


MODES = ('independent', 'reuse', 'blas', 'fusion', 'combined')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def forward(root):
    model_hashes = [line.split()[0] for line in (root / 'model-input.sha256').read_text().splitlines()]
    summary = {}
    for mode in MODES:
        values, rss, round_p50, plans, scores, top1 = [], [], [], [], [], set()
        for round_number in range(1, 4):
            stem = root / f'{mode}-forward-{round_number}'
            with stem.with_suffix('.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            if [int(row['sample']) for row in rows] != list(range(35)):
                raise ValueError(f'Invalid sample indices: {stem}')
            if any(row['scope'] != 'forward' or row['total_ms'] != row['forward_ms'] for row in rows):
                raise ValueError(f'Invalid scope: {stem}')
            times = [float(row['forward_ms']) for row in rows]
            if any(not math.isfinite(time) or time <= 0 for time in times):
                raise ValueError(f'Invalid timing: {stem}')
            values.extend(times)
            round_p50.append(statistics.median(times))
            top1.update(int(row['top1']) for row in rows)
            log = stem.with_suffix('.rss.txt').read_text()
            match = re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)', log)
            if not match or 'Exit status: 0' not in log:
                raise ValueError(f'Invalid process accounting: {stem}')
            rss.append(int(match.group(1)))
            plans.append(load_json(stem.with_suffix('.stats.json')))
            scores.append(read_vector(stem.with_suffix('.logits.txt')))
        if any(plan != plans[0] for plan in plans) or len(top1) != 1:
            raise ValueError(f'Inconsistent plan or top class: {root} / {mode}')
        if mode == 'independent':
            baseline_scores, baseline_rss = scores, statistics.median(rss)
        differences = [max(abs(a - b) for a, b in zip(baseline, result, strict=True))
                       for baseline, result in zip(baseline_scores, scores, strict=True)]
        summary[mode] = {'n': len(values), 'p50_ms': statistics.median(values),
                         'round_p50_ms': round_p50, 'peak_rss_kib': statistics.median(rss),
                         'rss_reduction_pct': 100 * (1 - statistics.median(rss) / baseline_rss),
                         'top1': next(iter(top1)), 'last_sample_max_abs_diff': max(differences),
                         'plan': plans[0]}
    return {'model_and_input_sha256': model_hashes, 'forward': summary}


def read_vector(path):
    vector = [float(score) for score in path.read_text().split()]
    if len(vector) != 1000 or not all(map(math.isfinite, vector)):
        raise ValueError(f'Invalid 1,000-class vector: {path}')
    return vector


def reselect_labels(dataset, class_index, sample):
    expected_labels = {value[0]: int(key) for key, value in load_json(class_index).items()}
    expected = {}
    with tarfile.open(dataset) as archive:
        files_by_class = {}
        for entry in archive.getmembers():
            path = PurePosixPath(entry.name)
            if entry.isfile() and len(path.parts) == 4 and path.parts[1] == 'val':
                if path.suffix.lower() in ('.jpeg', '.jpg', '.png'):
                    files_by_class.setdefault(path.parts[2], []).append(entry)
        for wnid, files in sorted(files_by_class.items()):
            for number, entry in enumerate(sorted(files, key=lambda item: item.name)[:5]):
                alias = f'{wnid}-{number}{PurePosixPath(entry.name).suffix.lower()}'
                with archive.extractfile(entry) as stream:
                    expected[alias] = {'wnid': wnid, 'label': expected_labels[wnid],
                                       'original_member': entry.name,
                                       'sha256': hashlib.sha256(stream.read()).hexdigest()}
    with tarfile.open(sample) as archive:
        members = {PurePosixPath(item.name).name: item for item in archive.getmembers() if item.isfile()}
        with archive.extractfile(members['validation.csv']) as stream:
            rows = list(csv.DictReader(stream.read().decode('utf-8-sig').splitlines()))
        if len(rows) != 50 or len(expected) != 50 or {row['image'] for row in rows} != set(expected):
            raise ValueError('Validation image set differs from the official archive selection')
        for row in rows:
            image = row['image']
            with archive.extractfile(members[image]) as stream:
                actual = hashlib.sha256(stream.read()).hexdigest()
            selected = expected[image]
            if (row['wnid'], int(row['label']), row['sha256'], actual) != (
                    selected['wnid'], selected['label'], selected['sha256'], selected['sha256']):
                raise ValueError(f'Mismatched evidence for {image}')
    return expected


def evaluate(raw, labels):
    top1 = [0, 0]
    top5 = [0, 0]
    agreements = 0
    for image, info in labels.items():
        ranks = []
        for idx, mode in enumerate(('fp32', 'int8')):
            scores = read_vector(raw / f'{Path(image).stem}-{mode}.logits.txt')
            rank = sorted(range(len(scores)), key=lambda index: -scores[index])[:5]
            top1[idx] += rank[0] == info['label']
            top5[idx] += info['label'] in rank
            ranks.append(rank[0])
        agreements += ranks[0] == ranks[1]
    return {'samples': len(labels), 'top1_correct_fp32_int8': top1, 'top5_correct_fp32_int8': top5,
            'top1_agreement': agreements}


def tests(roots):
    suites = {}
    for path in roots:
        root = ET.parse(path).getroot()
        case_ids = {f"{suite.get('name')}.{case.get('name')}" for suite in root.findall('testsuite')
                    for case in suite.findall('testcase')}
        failures = sum(1 for node in root.iter() if node.tag in ('failure', 'error', 'skipped'))
        if len(case_ids) != int(root.get('tests')) or failures:
            raise ValueError(f'Regression suite has missing or failed cases: {path}')
        suites[str(path)] = case_ids
    if suites and len({frozenset(cases) for cases in suites.values()}) != 1:
        raise ValueError('Regression suites do not contain the same case IDs')
    return {name: len(cases) for name, cases in suites.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forward', type=Path, nargs='+', default=[])
    parser.add_argument('--xml', type=Path, nargs='+', default=[])
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--class-index', type=Path)
    parser.add_argument('--sample', type=Path)
    parser.add_argument('--accuracy', type=Path, nargs='+', default=[])
    args = parser.parse_args()
    summary = {'benchmarks': {str(path): forward(path) for path in args.forward}, 'tests': tests(args.xml)}
    if args.accuracy:
        if not all((args.dataset, args.class_index, args.sample)):
            parser.error('accuracy requires the dataset, class index and sample archive')
        labels = reselect_labels(args.dataset, args.class_index, args.sample)
        summary['selected_images'] = labels
        summary['accuracy'] = {str(path): evaluate(path, labels) for path in args.accuracy}
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
