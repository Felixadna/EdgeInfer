import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from report_runtime_profile import collect_report, write_report


def trace(graph_ns, durations):
    return {
        "graph_ns": graph_ns,
        "layers": [{"name": name, "type": "nn.Conv2d", "input_shapes": [[1, 3, 8, 8]],
                    "output_shapes": [[1, 2, 8, 8]], "elapsed_ns": elapsed}
                   for name, elapsed in durations],
    }


class RuntimeProfileReportTest(unittest.TestCase):
    def test_counts_calls_per_node_and_type_and_preserves_shapes(self):
        source = io.StringIO("\n".join(json.dumps(item) for item in (
            trace(100, [("fast", 8), ('hot,"1"', 30)]),
            trace(120, [("fast", 10), ('hot,"1"', 40)]),
        )))
        report = collect_report(source)
        self.assertEqual(report["graph"]["p50_ns"], 110)
        self.assertEqual(report["graph"]["p99_ns"], 120)
        self.assertEqual(report["types"][0]["count"], 4)
        hot = report["nodes"][0]
        self.assertEqual((hot["name"], hot["order"], hot["mean_ns"]), ('hot,"1"', 1, 35))
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "report"
            write_report(report, output)
            with (output / "nodes.csv").open(encoding="utf-8", newline="") as file:
                row = next(csv.DictReader(file))
            self.assertEqual(row["name"], 'hot,"1"')
            self.assertEqual(json.loads(row["output_shapes"]), [[1, 2, 8, 8]])

    def test_rejects_trace_whose_layers_exceed_graph_time(self):
        with self.assertRaisesRegex(ValueError, "line 1: sequential layer time"):
            collect_report(io.StringIO(json.dumps(trace(4, [("layer", 5)]))))


if __name__ == "__main__":
    unittest.main()
