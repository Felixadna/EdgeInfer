import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "run_baseline", Path(__file__).resolve().parents[1] / "run_baseline.py"
)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


class BaselineToolTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "fixture"

    def write_samples(self, scope, values, *, flip_category=False):
        fields = ("scope", "sample", "load_ms", "preprocess_ms", "forward_ms",
                  "postprocess_ms", "total_ms", "top1")
        with self.path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(fields)
            for index, value in enumerate(values):
                category = 33 if flip_category and index == 0 else 42
                if scope == "forward":
                    writer.writerow((scope, index, 18, "", value, "", value, category))
                else:
                    writer.writerow((scope, index, 18, 2, 3, 1, value, category))

    def test_fixture_detection(self):
        self.assertFalse(baseline.fixture_present(self.path))
        self.path.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
        self.assertFalse(baseline.fixture_present(self.path))
        self.path.write_bytes(b"an actual fixture")
        self.assertTrue(baseline.fixture_present(self.path))

    def test_deterministic_input(self):
        baseline.write_input(self.path)
        data = self.path.read_bytes()
        self.assertTrue(data.startswith(b"P6\n224 224\n255\n"))
        self.assertEqual(len(data) - len(b"P6\n224 224\n255\n"), 224 * 224 * 3)
        digest = baseline.sha256(self.path)
        baseline.write_input(self.path)
        self.assertEqual(baseline.sha256(self.path), digest)

    def test_forward_summary(self):
        self.write_samples("forward", [4, 1, 3, 2])
        summary = baseline.summarize_csv(self.path, "forward", 4)
        self.assertEqual(summary["top1"], 42)
        self.assertEqual(summary["latency"]["total_ms"]["p50"], 2.5)
        self.assertEqual(summary["latency"]["total_ms"]["p95"], 4)
        self.assertEqual(summary["latency"]["total_ms"]["p99"], 4)
        self.assertEqual(summary["images_per_second_batch1"], 400.0)
        self.assertNotIn("preprocess_ms", summary["latency"])

    def test_end_to_end_phases(self):
        self.write_samples("end_to_end", [6, 7])
        summary = baseline.summarize_csv(self.path, "end_to_end", 2)
        self.assertEqual(summary["latency"]["preprocess_ms"]["mean"], 2)
        self.assertEqual(summary["latency"]["forward_ms"]["mean"], 3)
        self.assertEqual(summary["latency"]["postprocess_ms"]["mean"], 1)

    def test_rejects_invalid_data(self):
        self.write_samples("forward", [1, 2], flip_category=True)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            baseline.summarize_csv(self.path, "forward", 2)
        self.write_samples("forward", [1, "NaN"])
        with self.assertRaisesRegex(ValueError, "invalid timing"):
            baseline.summarize_csv(self.path, "forward", 2)
        with self.assertRaisesRegex(ValueError, "expected 3"):
            baseline.summarize_csv(self.path, "forward", 3)


if __name__ == "__main__":
    unittest.main()
