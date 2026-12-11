"""Sequential local CPU pilot: thread/resolution sensitivity and stock IREE flags.

Uses a completed profile_detector.py run as the unchanged model/input reference.
This is a small, unlabeled, host-only experiment, not a mobile accuracy benchmark.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from time import perf_counter

import numpy as np
from shapely.geometry import Polygon

from reference_assets import ROOT, extract_boxes, sha256

SCALES = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1000.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "results/local_dbnet_verified")
    parser.add_argument("--mlir", type=Path, default=ROOT / "artifacts/iree_dbnet_verified/dbnet.mlir")
    parser.add_argument("--output", type=Path, default=ROOT / "results/initial_experiments")
    parser.add_argument("--timeout", type=int, default=180,
                        help="Maximum seconds per individual compiler/runtime subprocess.")
    parser.add_argument("--skip-pytorch", action="store_true")
    parser.add_argument("--iree-config", choices=("all", "stock", "channels_last", "im2col",
                                                "channels_last_im2col", "tiled_im2col"),
                        default="all")
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("timeout must be positive")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory.")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__), output / "runner_used.py")
    baseline = json.loads((args.baseline / "profile.json").read_text())
    expected = np.load(args.baseline / "probability.npy", allow_pickle=False)
    expected_boxes = json.loads((args.baseline / "detections.json").read_text())["regions"]
    image_path = json.loads((args.baseline / "detections.json").read_text())["image"]
    tools = Path(sys.executable).parent
    commands, pytorch_rows, iree_rows = [], [], []

    def run(command, name):
        command = [str(part) for part in command]
        print(f"Running {name}", flush=True)
        started = perf_counter()
        item = {"name": name, "command": command}
        commands.append(item)
        try:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, start_new_session=True)
            try:
                stdout, stderr = process.communicate(timeout=args.timeout)
            except subprocess.TimeoutExpired as error:
                # Tool entry points launch native child processes. Kill the entire
                # dedicated process group, not just its Python wrapper.
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    stdout, stderr = process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    stdout, stderr = process.communicate()
                item["timed_out"] = True
                (output / f"{name}.log").write_text(
                    stdout + stderr + "\nTIMEOUT: no valid timing result.\n")
                raise RuntimeError(
                    f"{name} timed out; excluded from timing comparison.") from error
            item["returncode"] = process.returncode
            (output / f"{name}.log").write_text(stdout + stderr)
            if process.returncode:
                raise RuntimeError(f"{name} exited {process.returncode}; see its log.")
            return stdout
        finally:
            item["elapsed_seconds"] = perf_counter() - started
            (output / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")

    def compare(probability):
        np.testing.assert_allclose(probability, expected, rtol=1e-4, atol=1e-4)
        boxes, _ = extract_boxes(probability, baseline["metadata"])
        if len(boxes) != len(expected_boxes):
            raise AssertionError("Region count differs.")
        ious = []
        for first, second in zip(boxes, expected_boxes):
            a, b = Polygon(first["quad"]), Polygon(second["quad"])
            iou = a.intersection(b).area / a.union(b).area
            if iou < 0.99:
                raise AssertionError(f"Region IoU below 0.99: {iou}")
            ious.append(iou)
        return {
            "max_probability_difference": float(np.abs(probability - expected).max()),
            "matching_regions": len(boxes),
            "minimum_region_iou": min(ious) if ious else None,
        }

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reference_metadata": baseline["metadata"],
        "reference_input_sha256": sha256(args.baseline / "input.npy"),
        "mlir_sha256": sha256(args.mlir),
        "runner_sha256": sha256(Path(__file__)),
        "iree_benchmark": "1-second minimum warmup, 1 invocation per repetition, 3 repetitions",
        "note": "Sequential local WSL CPU pilots; one unlabeled scene; no mobile or accuracy claim.",
    }

    def save():
        report = {"metadata": metadata, "pytorch": pytorch_rows, "iree": iree_rows}
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        lines = [
            "# Initial local CPU experiments", "",
            "One unchanged pretrained DBNet, one upstream scene image, float32.",
            f"CPU: {baseline['metadata']['cpu']}; WSL Linux; batch size 1.",
            "Timing jobs ran sequentially. These are small pilots, not final benchmarks.", "",
            "## PyTorch: thread count and input resolution", "",
            "| Configuration | Input H x W | Network median ms | Total median ms | Regions |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for row in pytorch_rows:
            if row["status"] != "PASS":
                continue
            height, width = row["input_shape"][-2:]
            lines.append(f"| {row['name']} | {height} x {width} | {row['network_median_ms']:.3f} | "
                         f"{row['total_median_ms']:.3f} | {row['regions']} |")
        lines += [
            "", "PyTorch uses 3 warmups and 10 uninstrumented timed frames; separate",
            "single-frame profiles identify blocks but are not used for latency.",
            "Smaller resolution is a different workload, not a compiler optimization.",
            "Region count is NOT accuracy: no ground-truth labels are available.", "",
            "## IREE: existing compiler settings", "",
            "| Configuration (4 workers) | Median ms | Max map difference | Regions | Minimum IoU |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for row in iree_rows:
            if row["status"] != "PASS":
                continue
            lines.append(f"| {row['name']} | {row['median_ms']:.3f} | "
                         f"{row['max_probability_difference']:.3g} | "
                         f"{row['matching_regions']} | {row['minimum_region_iou']:.6f} |")
        failures = [row for row in pytorch_rows + iree_rows if row["status"] != "PASS"]
        if failures:
            lines += ["", "Excluded runs:", ""]
            lines += [f"- {row['name']}: {row['error']}" for row in failures]
        lines += [
            "", "IREE uses one-second minimum warmup and 3 repetitions of one invocation.",
            "Raw repetition values, commands, compiler IR, logs and checksums are saved.",
            "All variants use the same normalized input and pretrained weights.",
            "IREE times a VM invocation including output allocation; PyTorch times its",
            "Python model forward. Cross-framework numbers are diagnostic, not a final",
            "apples-to-apples competition. No precision transformation is implemented.", "",
            "Channels-last variants explicitly resume compilation after input lowering",
            "and apply the existing layout pass to util.func. Inspect input_stage.mlir",
            "and layout_stage.mlir to verify NCHW -> NHWC convolution conversion.",
            "Channels-last controls also enable transpose propagation. The tiled",
            "variant instead disables aggressive transpose propagation and enables",
            "global data tiling plus existing CPU microkernels. See commands.json.",
            "The im2col flag is an existing compiler option, not our contribution.",
            "Do not sum isolated kernel times to estimate end-to-end latency.", "",
            "Next: use these observations to select a fair stock configuration, repeat",
            "on distinct labeled images, and confirm the expensive block on Android.", "",
        ]
        (output / "report.md").write_text("\n".join(lines))

    pytorch_configs = (
        ("full_1_thread", 1, 1333, 736), ("full_4_threads", 4, 1333, 736),
        ("full_8_threads", 8, 1333, 736), ("half_4_threads", 4, 667, 368),
    )
    for name, threads, long_side, short_side in (() if args.skip_pytorch else pytorch_configs):
        directory = output / name
        try:
            run([sys.executable, ROOT / "scripts/profile_detector.py",
                 "--image", image_path, "--output", directory, "--threads", threads,
                 "--warmup", 3, "--iterations", 10, "--profile-iterations", 1,
                 "--max-long", long_side, "--max-short", short_side], name)
            data = json.loads((directory / "profile.json").read_text())
            row = {"name": name, "status": "PASS", "threads": threads,
                   "input_shape": data["metadata"]["input_shape"], "regions": data["regions"],
                   "network_median_ms": data["timing"]["network"]["median_ms"],
                   "total_median_ms": data["timing"]["total"]["median_ms"],
                   "blocks": data["blocks"]}
            if short_side == 736:
                if sha256(directory / "input.npy") != metadata["reference_input_sha256"]:
                    raise AssertionError("Full-size input changed.")
                row.update(compare(np.load(directory / "probability.npy", allow_pickle=False)))
            pytorch_rows.append(row)
            print(f"{name}: {row['network_median_ms']:.3f} ms, {row['regions']} regions", flush=True)
        except (RuntimeError, AssertionError) as error:
            pytorch_rows.append({"name": name, "status": "FAILED", "error": str(error)})
        save()

    common = [tools / "iree-compile", args.mlir, "--iree-hal-target-backends=llvm-cpu",
              "--iree-llvmcpu-target-cpu=host", "--iree-opt-level=O3"]
    input_stage, layout_stage = output / "input_stage.mlir", output / "layout_stage.mlir"
    run([*common, "--compile-to=input", "-o", input_stage], "lower_input")
    layout_command = [
        tools / "iree-compile", input_stage, "--compile-from=input",
        "--iree-hal-target-backends=llvm-cpu", "--iree-llvmcpu-target-cpu=host", "--iree-opt-level=O3",
        "--iree-preprocessing-pass-pipeline=builtin.module(util.func(iree-preprocessing-convert-conv-to-channels-last))",
        "--compile-to=preprocessing", "-o", layout_stage,
    ]
    run(layout_command, "convert_layout")
    metadata["ir_counts"] = {
        "before_nchw_convolutions": input_stage.read_text().count("linalg.conv_2d_nchw_fchw"),
        "after_nhwc_convolutions": layout_stage.read_text().count("linalg.conv_2d_nhwc_hwcf"),
        "after_nchw_convolutions": layout_stage.read_text().count("linalg.conv_2d_nchw_fchw"),
    }

    for name, channels_last, im2col, tiled in (
        ("stock", False, False, False), ("channels_last", True, False, False),
        ("im2col", False, True, False), ("channels_last_im2col", True, True, False),
        ("tiled_im2col", True, True, True),
    ):
        if args.iree_config not in ("all", name):
            continue
        module = output / f"{name}.vmfb"
        try:
            if channels_last:
                command = [tools / "iree-compile", layout_stage, "--compile-from=preprocessing",
                           *common[2:]]
            else:
                command = common.copy()
            if im2col:
                command.append("--iree-global-opt-use-im2col-for-convs")
            if channels_last and not tiled:
                command.append("--iree-global-opt-propagate-transposes-through-conv")
            if tiled:
                command += ["--iree-global-opt-data-tiling", "--iree-llvmcpu-enable-ukernels=all",
                            "--iree-opt-aggressively-propagate-transposes=false"]
            command += [f"--iree-hal-dump-executable-sources-to={output / (name + '_sources')}",
                        "-o", module]
            run(command, name + "_compile")
            runtime = [f"--module={module}", "--device=local-task",
                       "--task_topology_group_count=4", "--function=dbnet",
                       f"--input=@{args.baseline / 'input.npy'}"]
            probability_path = output / f"{name}_probability.npy"
            run([tools / "iree-run-module", *runtime, f"--output=@{probability_path}"], name + "_check")
            agreement = compare(np.load(probability_path, allow_pickle=False)[0])
            bench_path = output / f"{name}_benchmark.json"
            run([tools / "iree-benchmark-module", *runtime, "--batch_size=1",
                 "--benchmark_min_warmup_time=1", "--benchmark_min_time=1x",
                 "--benchmark_repetitions=3", "--benchmark_format=json",
                 f"--benchmark_out={bench_path}"], name + "_benchmark")
            entries = json.loads(bench_path.read_text())["benchmarks"]
            median = next(row for row in entries if row.get("aggregate_name") == "median")
            row = {"name": name, "status": "PASS", "workers": 4, **agreement,
                   "module_sha256": sha256(module),
                   "median_ms": median["real_time"] * SCALES[median["time_unit"]],
                   "repetition_ms": [e["real_time"] * SCALES[e["time_unit"]]
                                     for e in entries if e.get("run_type") == "iteration"]}
            iree_rows.append(row)
            print(f"{name}: {row['median_ms']:.3f} ms, output checks PASS", flush=True)
        except (RuntimeError, AssertionError) as error:
            iree_rows.append({"name": name, "status": "FAILED", "error": str(error)})
            print(f"{name}: {error}", flush=True)
        save()
    print(f"Report: {output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
