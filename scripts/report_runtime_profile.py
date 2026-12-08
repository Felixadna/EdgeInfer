"""Summarize EdgeInfer's per-Forward JSON Lines traces without a model or a compiler."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def timing(values):
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "total_ns": sum(ordered),
        "mean_ns": statistics.fmean(ordered),
        "p50_ns": statistics.median(ordered),
        "p95_ns": ordered[math.ceil(len(ordered) * 0.95) - 1],
        "p99_ns": ordered[math.ceil(len(ordered) * 0.99) - 1],
    }


def nonnegative_integer(value, field):
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return value


def read_traces(source):
    for line_number, line in enumerate(source, start=1):
        try:
            trace = json.loads(line)
            graph_ns = nonnegative_integer(trace["graph_ns"], "graph_ns")
            layers = trace["layers"]
            if not isinstance(layers, list):
                raise ValueError("layers must be an array")
            records = []
            for order, layer in enumerate(layers):
                name = layer["name"]
                layer_type = layer["type"]
                if not isinstance(name, str) or not isinstance(layer_type, str):
                    raise ValueError("layer name and type must be strings")
                inputs = tuple(tuple(shape) for shape in layer["input_shapes"])
                outputs = tuple(tuple(shape) for shape in layer["output_shapes"])
                if any(type(dim) is not int for shape in inputs + outputs for dim in shape):
                    raise ValueError("shape dimensions must be integers")
                elapsed = nonnegative_integer(layer["elapsed_ns"], "elapsed_ns")
                records.append(((order, name, layer_type, inputs, outputs), elapsed))
            if sum(elapsed for _, elapsed in records) > graph_ns:
                raise ValueError("sequential layer time exceeds graph time")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"line {line_number}: {error}") from error
        yield graph_ns, records


def collect_report(source):
    graphs = []
    per_node = defaultdict(list)
    per_type = defaultdict(list)
    for graph_ns, records in read_traces(source):
        graphs.append(graph_ns)
        for key, elapsed in records:
            per_node[key].append(elapsed)
            per_type[key[2]].append(elapsed)
    if not graphs:
        raise ValueError("profile is empty")

    nodes = []
    for (order, name, layer_type, inputs, outputs), samples in per_node.items():
        nodes.append({
            "order": order,
            "name": name,
            "type": layer_type,
            "input_shapes": inputs,
            "output_shapes": outputs,
            **timing(samples),
        })
    return {
        "graph": timing(graphs),
        "nodes": sorted(nodes, key=lambda item: (-item["total_ns"], item["order"])),
        "types": sorted(({"type": kind, **timing(samples)} for kind, samples in per_type.items()),
                        key=lambda item: (-item["total_ns"], item["type"])),
    }


def write_report(report, output):
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    columns = ("order", "name", "type", "input_shapes", "output_shapes", "count",
               "total_ns", "mean_ns", "p50_ns", "p95_ns", "p99_ns")
    with (output / "nodes.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=columns)
        writer.writeheader()
        for node in report["nodes"]:
            writer.writerow({**node,
                             "input_shapes": json.dumps(node["input_shapes"]),
                             "output_shapes": json.dumps(node["output_shapes"])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="one profiled Forward per JSON line")
    parser.add_argument("--output", required=True, type=Path, help="new output directory")
    args = parser.parse_args()
    try:
        with args.trace.open(encoding="utf-8") as source:
            report = collect_report(source)
        write_report(report, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Profile report failed: {error}\n")


if __name__ == "__main__":
    main()
