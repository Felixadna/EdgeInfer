"""Summarize raw ARM64 runs without altering the captured samples."""

import argparse
import csv
import json
import math
import re
import statistics
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


def percentile(values, fraction):
    index = (len(values) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (index - lower) * (values[upper] - values[lower])


def timings(rounds):
    values = sorted(value for samples in rounds.values() for value in samples)
    return {
        "count": len(values),
        "mean_ms": statistics.mean(values),
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "p99_ms": percentile(values, 0.99),
        "round_p50_ms": [statistics.median(samples) for samples in rounds.values()],
    }


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def kernel_summary(path):
    groups = defaultdict(list)
    for row in read_csv(path):
        key = (row["rows"], row["cols"], row["depth"], row["backend"], row["threads"])
        groups[key].append(row)
    results = {}
    for key, samples in groups.items():
        rounds = defaultdict(list)
        for row in samples:
            if row["time_ns"]:
                rounds[row["round"]].append(float(row["time_ns"]) / 1_000_000)
        result = timings(rounds)
        result["gflops_at_p50"] = 2 * math.prod(map(int, key[:3])) / result["p50_ms"] / 1e6
        for distribution in ("signed", "positive"):
            selected = [row for row in samples if row["distribution"] == distribution]
            result[distribution] = {
                field: max(float(row[field]) for row in selected)
                for field in ("max_abs", "mean_abs", "max_rel", "relative_l1")
            }
        results["/".join(key)] = result
    for key, result in results.items():
        shape = key.split("/")[:3]
        reference = results["/".join([*shape, "reference", "1"])]
        result["speedup_vs_scalar"] = reference["p50_ms"] / result["p50_ms"]
    return results


def model_summary(directory):
    rounds = defaultdict(dict)
    memory = defaultdict(list)
    labels = defaultdict(set)
    logits = defaultdict(list)
    for path in sorted(directory.glob("model-*.csv")):
        key, run = path.stem.rsplit("-", 1)
        rows = read_csv(path)
        if not rows:
            continue
        rounds[key][run] = [float(row["total_ms"]) for row in rows]
        labels[key].update(int(row["top1"]) for row in rows)
        resource_path = path.with_suffix(".rss.txt")
        match = re.search(r"Maximum resident set size \(kbytes\): (\d+)", resource_path.read_text())
        if match:
            memory[key].append(int(match.group(1)))
        logits_path = path.with_suffix(".logits.txt")
        if logits_path.exists():
            logits[key].append([float(value) for value in logits_path.read_text().splitlines()])
    results = {}
    for key, samples in rounds.items():
        reaction = timings(samples)
        reaction["throughput_images_s"] = 1000 / reaction["mean_ms"]
        reaction["peak_rss_kib_by_round"] = memory[key]
        reaction["top1"] = sorted(labels[key])
        scope = key.rsplit("-", 1)[-1]
        reference = logits.get(f"model-release-independent-legacy-{scope}")
        if logits[key] and reference:
            discrepancies = [
                abs(a - b)
                for sample in logits[key]
                for a, b in zip(sample, reference[0], strict=True)
            ]
            reaction["logits_max_abs_vs_release_independent_legacy"] = max(discrepancies)
            reaction["logits_mean_abs_vs_release_independent_legacy"] = statistics.mean(discrepancies)
        results[key] = reaction
    return results


def regression_summary(directory):
    result = {}
    for path in sorted(directory.glob("*.xml")):
        data = ET.parse(path).getroot()
        tests = data.findall(".//testcase")
        skipped = sum(test.find("skipped") is not None for test in tests)
        failed = sum(
            test.find("failure") is not None or test.find("error") is not None
            for test in tests
        )
        result[path.stem] = {
            "executed": len(tests) - skipped,
            "passed": len(tests) - skipped - failed,
            "failed": failed,
            "skipped": skipped,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    print(
        json.dumps(
            {
                "regression": regression_summary(directory),
                "kernel": kernel_summary(directory / "gemm-samples.csv"),
                "model": model_summary(directory),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
