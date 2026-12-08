"""Build unchanged KuiperInfer and capture repeatable CPU baseline data on Linux."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shlex
import shutil
import statistics
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "64e9561b505431ce0720c800296e2c60e15bebae"
MODEL_COMMIT = "1e2dafaba60d183d4a5c946a40e3d4570cf01a21"
MODEL_PARAM = ROOT / "tmp/resnet/resnet18_batch1.param"
MODEL_BIN = ROOT / "tmp/resnet/resnet18_batch1.pnnx.bin"
WEIGHTS = (
    MODEL_PARAM,
    MODEL_BIN,
    ROOT / "tmp/resnet/1.csv",
    ROOT / "tmp/resnet/resnet18_batch8.pnnx.param",
    ROOT / "tmp/resnet/resnet18_batch8.pnnx.bin",
)
BENCHMARK_FILTER = r"^(BM_Resnet18_Batch8_224x224|BM_Convolution/64/32/160/160/3/3)$"


def capture(*args, cwd=ROOT):
    return subprocess.check_output(args, cwd=cwd, text=True, encoding="utf-8", errors="replace").strip()


def linux_x86():
    return platform.system() == "Linux" and platform.machine() in ("x86_64", "amd64")


def sha256(path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fixture_present(path):
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open("rb") as file:
        return not file.read(64).startswith(b"version https://git-lfs.github.com/spec/v1")


def preflight():
    revision = capture("git", "rev-parse", "HEAD")
    assets = (ROOT / "tmp/.git").exists()
    return {
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "linux_x86": linux_x86(),
        "tools": {tool: shutil.which(tool) for tool in ("git", "cmake", "c++", "lscpu", "dpkg-query", "ldd")},
        "process_time_tool": Path("/usr/bin/time").is_file(),
        "head": revision,
        "upstream_commit": UPSTREAM_COMMIT,
        "model_commit": capture("git", "-C", str(ROOT / "tmp"), "rev-parse", "HEAD") if assets else None,
        "fixtures": {str(path.relative_to(ROOT)): fixture_present(path) for path in WEIGHTS},
    }


def validate_baseline_source(info):
    if capture("git", "merge-base", UPSTREAM_COMMIT, "HEAD") != UPSTREAM_COMMIT:
        raise RuntimeError("HEAD must descend from the pinned KuiperInfer commit")
    if info["model_commit"] != MODEL_COMMIT or not all(info["fixtures"].values()):
        raise RuntimeError("Initialize the pinned model fixture: git submodule update --init --depth 1 tmp")
    if capture("git", "-C", str(ROOT / "tmp"), "status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("The model fixture submodule must match its pinned checkout")


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_input(path):
    # Fixed synthetic RGB gradient. The image is included with each set of samples.
    width = height = 224
    pixels = bytes(
        value
        for y in range(height)
        for x in range(width)
        for value in (x, y, (x + y) % 256)
    )
    path.write_bytes(f"P6\n{width} {height}\n255\n".encode("ascii") + pixels)


def run(command, env, stdout_path, stderr_path=None):
    command = [str(arg) for arg in command]
    print(shlex.join(command), flush=True)
    with stdout_path.open("wb") as stdout:
        if stderr_path is None:
            subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=subprocess.STDOUT, check=True)
        else:
            with stderr_path.open("wb") as stderr:
                subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr, check=True)


def summarize_csv(path, scope, expected_count):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"scope", "sample", "load_ms", "preprocess_ms", "forward_ms",
                    "postprocess_ms", "total_ms", "top1"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{scope}: missing timing columns")
        rows = list(reader)
    if len(rows) != expected_count or not rows:
        raise ValueError(f"{scope}: expected {expected_count} samples, got {len(rows)}")

    fields = ["total_ms", "forward_ms"]
    if scope == "end_to_end":
        fields.extend(("preprocess_ms", "postprocess_ms"))
    categories = set()
    for index, row in enumerate(rows):
        if any(value is None for value in row.values()) or row["scope"] != scope or int(row["sample"]) != index:
            raise ValueError(f"{scope}: unexpected scope or sample index")
        category = int(row["top1"])
        if not 0 <= category < 1000:
            raise ValueError(f"{scope}: invalid output class {category}")
        categories.add(category)
    if len(categories) != 1:
        raise ValueError(f"{scope}: fixed input produced inconsistent top-1 classes")

    summary = {}
    for field in fields:
        ordered = sorted(float(row[field]) for row in rows)
        if any(not math.isfinite(value) or value < 0 for value in ordered):
            raise ValueError(f"{scope}: invalid timing")
        summary[field] = {
            "mean": statistics.fmean(ordered),
            "p50": statistics.median(ordered),
            "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
            "p99": ordered[math.ceil(0.99 * len(ordered)) - 1],
            "population_stddev": statistics.pstdev(ordered),
        }
    mean_ms = summary["total_ms"]["mean"]
    build_ms = float(rows[0]["load_ms"])
    if not math.isfinite(build_ms) or build_ms < 0 or mean_ms <= 0:
        raise ValueError(f"{scope}: invalid build time or mean latency")
    return {
        "samples": expected_count,
        "top1": next(iter(categories)),
        "model_load_and_build_ms": build_ms,
        "images_per_second_batch1": 1000 / mean_ms,
        "latency": summary,
    }


def collect(args, info):
    if not linux_x86():
        raise RuntimeError("M0 collection requires an x86-64 Linux host")
    if any(not path for path in info["tools"].values()) or not info["process_time_tool"]:
        raise RuntimeError("Install the host tools in docs/ENVIRONMENT.md before collecting M0")
    validate_baseline_source(info)
    if not args.output:
        raise RuntimeError("Pass --output with a new directory for this run")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    build = output / "build"
    probe_build = output / "probe-build"
    image = output / "input.ppm"
    write_input(image)
    env = os.environ.copy()
    env.update(
        LC_ALL="C",
        CXX=info["tools"]["c++"],
        OMP_NUM_THREADS=str(args.threads),
        OMP_THREAD_LIMIT=str(args.threads),
        OMP_DYNAMIC="FALSE",
        OMP_MAX_ACTIVE_LEVELS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
    )
    timing_keys = ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OMP_DYNAMIC", "OMP_MAX_ACTIVE_LEVELS",
                   "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
    context = {
        **info,
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cpu": capture("lscpu"),
        "cmake_version": capture("cmake", "--version"),
        "compiler": capture("c++", "--version"),
        "package_versions": capture("dpkg-query", "-W", "libarmadillo-dev", "libopenblas-dev",
                                    "liblapack-dev", "libgoogle-glog-dev", "libgtest-dev",
                                    "libbenchmark-dev", "libopencv-dev"),
        "threads": {key: env[key] for key in timing_keys},
        "input_shape": [1, 3, 224, 224],
        "input_dtype": "FP32",
        "input_sha256": sha256(image),
        "fixtures_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in WEIGHTS},
        "warmups": args.warmups,
        "samples_per_scope": args.samples,
        "repetitions": args.repetitions,
        "build_type": "Release",
        "optimization": "unchanged upstream flags, including -march=native",
    }
    save_json(output / "manifest.json", context)

    try:
        snapshot = output / "upstream-source"
        snapshot.mkdir()
        archive = output / "upstream.tar"
        run(["git", "-c", "core.autocrlf=false", "archive", "--format=tar", f"--output={archive}", UPSTREAM_COMMIT,
             "CMakeLists.txt", "source", "include", "test", "bench", "LICENSE.md"],
            env, output / "source-archive.log")
        with tarfile.open(archive) as sources:
            for member in sources.getmembers():
                if Path(member.name).is_absolute() or ".." in Path(member.name).parts or not (member.isfile() or member.isdir()):
                    raise RuntimeError(f"Unexpected archive entry: {member.name}")
            sources.extractall(snapshot)
        # The upstream CMakeLists enumerates this empty directory, which Git cannot store.
        (snapshot / "source/utils/math").mkdir(exist_ok=True)
        run(["cmake", "-S", snapshot, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
             "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-DDEVELOPMENT=ON", "-DBUILD_DEMO=OFF",
             "-DBLA_VENDOR=OpenBLAS"], env, output / "configure.log")
        run(["cmake", "--build", build, "--parallel", args.jobs], env, output / "build.log")
        run(["ldd", snapshot / "lib/libkuiper.so"], env, output / "library-dependencies.txt")
        run([build / "test/test_kuiper", f"--gtest_output=xml:{output / 'gtest.xml'}"],
            env, output / "gtest.log")

        run([build / "bench/bench_kuiper", "--benchmark_list_tests=true",
             f"--benchmark_filter={BENCHMARK_FILTER}"], env, output / "benchmarks-selected.txt")
        selected = (output / "benchmarks-selected.txt").read_text(encoding="utf-8")
        if "BM_Resnet18_Batch8_224x224" not in selected or "BM_Convolution/64/32/160/160/3/3" not in selected:
            raise RuntimeError("The pinned benchmark cases were not registered")
        run([build / "bench/bench_kuiper", f"--benchmark_filter={BENCHMARK_FILTER}",
             f"--benchmark_out={output / 'upstream-benchmark.json'}", "--benchmark_out_format=json",
             f"--benchmark_repetitions={args.repetitions}"], env, output / "upstream-benchmark.log")

        run(["cmake", "-S", ROOT / "benchmarks/baseline", "-B", probe_build,
             "-DCMAKE_BUILD_TYPE=Release", f"-DUPSTREAM_ROOT={snapshot}"], env, output / "probe-configure.log")
        run(["cmake", "--build", probe_build, "--parallel", args.jobs], env, output / "probe-build.log")

        results = []
        for repetition in range(1, args.repetitions + 1):
            result = {"repetition": repetition}
            for scope in ("forward", "end_to_end"):
                prefix = output / f"resnet18-{scope}-{repetition}"
                run(["/usr/bin/time", "-v", "-o", prefix.with_suffix(".rss.txt"),
                     probe_build / "edgeinfer_resnet_probe", MODEL_PARAM, MODEL_BIN, image,
                     scope, args.warmups, args.samples], env, prefix.with_suffix(".csv"),
                    prefix.with_suffix(".log"))
                result[scope] = summarize_csv(prefix.with_suffix(".csv"), scope, args.samples)
            if result["forward"]["top1"] != result["end_to_end"]["top1"]:
                raise RuntimeError("The timing scopes returned different classifications for the same input")
            if results and result["forward"]["top1"] != results[0]["forward"]["top1"]:
                raise RuntimeError("The fixed input produced different classifications across repetitions")
            results.append(result)
        save_json(output / "summary.json", results)
        context["status"] = "passed"
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        context["status"] = "failed"
        context["error"] = str(error)
        raise
    finally:
        context["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save_json(output / "manifest.json", context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="inspect tools and pinned inputs without building")
    parser.add_argument("--output", type=Path, help="new report directory")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if (min(args.jobs, args.threads, args.repetitions) < 1
            or not 0 <= args.warmups <= 10000 or not 2 <= args.samples <= 10000):
        parser.error("Use positive job/thread/repetition counts, 0–10000 warmups and 2–10000 samples")

    try:
        info = preflight()
        if args.preflight:
            print(json.dumps(info, indent=2, ensure_ascii=False))
        else:
            collect(args, info)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Baseline failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
