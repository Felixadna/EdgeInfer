"""Compare the fixed ResNet18 model with and without an INT8 Linear epilogue."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
from pathlib import Path


def run(args, image, mode, path):
    logits = path.with_suffix(".logits.txt")
    env = {
        **os.environ,
        "EDGEINFER_CONV_KERNEL": "blas",
        "EDGEINFER_LINEAR_KERNEL": mode,
        "EDGEINFER_PROBE_LOGITS": str(logits),
    }
    with path.with_suffix(".csv").open("w") as timings, path.with_suffix(".log").open("w") as log:
        subprocess.run(
            [str(args.probe), str(args.param), str(args.weights), str(image), "forward", "0", "1"],
            env=env,
            stdout=timings,
            stderr=log,
            check=True,
        )
    vector = [float(value) for value in logits.read_text().splitlines()]
    if len(vector) != 1000 or not all(math.isfinite(value) for value in vector):
        raise ValueError(f"Invalid scores for {image.name} in {mode}")
    return vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "param", "weights", "manifest", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    summary = []
    with args.manifest.open(newline="", encoding="utf-8") as data:
        for row in csv.DictReader(data):
            image = args.manifest.parent / Path(row["image"]).name
            if hashlib.sha256(image.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Image hash mismatch for {image.name}")
            label = int(row["label"])
            reference, actual = [
                run(args, image, mode, args.output / f"{image.stem}-{mode}")
                for mode in ("fp32", "int8")
            ]
            ranking = [
                sorted(range(len(vector)), key=vector.__getitem__, reverse=True)[:5]
                for vector in (reference, actual)
            ]
            diff = [abs(a - b) for a, b in zip(reference, actual, strict=True)]
            summary.append(
                {
                    "image": image.name,
                    "label": label,
                    "fp32_top1": ranking[0][0],
                    "int8_top1": ranking[1][0],
                    "fp32_top5": ranking[0],
                    "int8_top5": ranking[1],
                    "max_abs": max(diff),
                    "mean_abs": statistics.mean(diff),
                    "relative_l1": sum(diff) / max(sum(map(abs, reference)), 1e-12),
                }
            )
    count = len(summary)
    print(json.dumps({
        "samples": count,
        "fp32_top1_correct": sum(item["fp32_top1"] == item["label"] for item in summary),
        "int8_top1_correct": sum(item["int8_top1"] == item["label"] for item in summary),
        "fp32_top5_correct": sum(item["label"] in item["fp32_top5"] for item in summary),
        "int8_top5_correct": sum(item["label"] in item["int8_top5"] for item in summary),
        "top1_agreement": sum(item["fp32_top1"] == item["int8_top1"] for item in summary),
        "max_abs_logit": max(item["max_abs"] for item in summary),
        "mean_abs_logit": statistics.mean(item["mean_abs"] for item in summary),
        "mean_relative_l1": statistics.mean(item["relative_l1"] for item in summary),
        "images": summary,
    }, indent=2))


if __name__ == "__main__":
    main()
