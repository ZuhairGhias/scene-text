"""Compile unchanged DBNet, compare outputs, and benchmark stock IREE on CPU."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
from shapely.geometry import Polygon
import torch

from reference_assets import MODEL_PATH, ROOT, extract_boxes, load_model, sha256


def run(command, log):
    print("Running " + Path(command[0]).name, flush=True)
    result = subprocess.run(command, text=True, capture_output=True)
    log.write_text(result.stdout + result.stderr)
    if result.returncode:
        print(result.stderr, flush=True)
        raise subprocess.CalledProcessError(result.returncode, command)
    return result.stdout


def write_summary(output, report):
    """Render the completed run without changing its raw measurements."""
    scales = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1000.0}
    benchmark = json.loads((output / "module_benchmark.json").read_text())
    median = next(row for row in benchmark["benchmarks"]
                  if row.get("aggregate_name") == "median")
    median_ms = median["real_time"] * scales[median["time_unit"]]
    lines = [
        "# Initial stock-IREE CPU profile", "",
        f"Input: {report['input_shape']}; worker count: {report['workers']}",
        f"Whole-network median: {median_ms:.3f} ms",
        f"Matching demo regions: {report['matching_regions']}",
        f"Maximum probability-map difference: {report['max_probability_difference']:.6g}",
        f"Minimum matched-region IoU: {report['minimum_region_iou']}", "",
        "## Isolated kernel ranking", "",
        "| Kernel | Candidate model block | Median ms |",
        "| --- | --- | ---: |",
    ]
    height, width = report["input_shape"][-2:]
    for row in report["dispatches"][:10]:
        name = row["dispatch"].split("/process_time")[0].removeprefix("BM_")
        short = name.split("embedded_elf_x86_64_")[-1]
        candidate = "Not mapped"
        for level in range(4):
            h, w = height // (4 * 2**level), width // (4 * 2**level)
            if f"conv_64x{h}x{w}x256x3x3_f32" in name:
                source = Path(row["source"]).read_text()
                candidate = ("head.binarize[0]" if "arith.cmpf" in source
                             else f"neck.smooth_convs[{level}]")
        if f"conv_64x{height // 2}x{width // 2}x64x2x2_f32" in name:
            candidate = "head.binarize[3]"
        lines.append(f"| {short} | {candidate} | {row['median_ms']:.3f} |")
    lines += [
        "", "Candidate mappings use this fixed graph's tensor shapes and fused",
        "activation patterns; inspect generated IR when changing the model or flags.",
        "Standalone benchmarks use dummy buffers and are not an additive model profile.",
        "This is an initial stock O3/NCHW CPU control, not an exhaustively tuned one.",
        "Check existing layout/codegen options before selecting the final comparison baseline.",
        "These are local pilot timings; phone performance and labeled accuracy are pending.", "",
    ]
    (output / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "results" / "local_dbnet")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "iree_dbnet")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--summary-only", type=Path,
                        help="Render an existing completed comparison without rerunning it.")
    parser.add_argument("--dispatches", action="store_true",
                        help="Also benchmark isolated generated dispatches with dummy inputs.")
    args = parser.parse_args()
    if args.summary_only:
        report = json.loads((args.summary_only / "comparison.json").read_text())
        write_summary(args.summary_only, report)
        return
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory is not empty; choose another --output.")
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((args.baseline / "profile.json").read_text())
    model, weight_info = load_model(MODEL_PATH)
    if weight_info["checkpoint_sha256"] != baseline["metadata"]["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the reference run.")
    input_path = args.baseline / "input.npy"
    x = torch.from_numpy(np.load(input_path, allow_pickle=False))
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    onnx_path = args.output / "dbnet.onnx"
    mlir_path = args.output / "dbnet.mlir"
    module_path = args.output / "dbnet_cpu.vmfb"
    with torch.inference_mode():
        torch.onnx.export(model, x, str(onnx_path), input_names=["image"],
                          output_names=["probability"], opset_version=17,
                          dynamo=False, do_constant_folding=True)
    graph = onnx.load(onnx_path)
    graph.graph.name = "dbnet"
    onnx.checker.check_model(graph)
    onnx.save(graph, onnx_path)
    operators = Counter(node.op_type for node in graph.graph.node)
    tools = Path(sys.executable).parent
    run([str(tools / "iree-import-onnx"), str(onnx_path), "-o", str(mlir_path)],
        args.output / "import.log")
    compile_command = [
        str(tools / "iree-compile"), str(mlir_path),
        "--iree-hal-target-backends=llvm-cpu",
        "--iree-llvmcpu-target-cpu=host", "--iree-opt-level=O3",
        f"--iree-hal-dump-executable-sources-to={args.output / 'sources'}",
        f"--iree-hal-dump-executable-benchmarks-to={args.output / 'kernels'}",
        "-o", str(module_path),
    ]
    run(compile_command, args.output / "compile.log")
    runtime_args = [
        f"--module={module_path}", "--device=local-task",
        f"--task_topology_group_count={args.threads}",
    ]
    actual_path = args.output / "probability.npy"
    run([str(tools / "iree-run-module"), *runtime_args, "--function=dbnet",
         f"--input=@{input_path}", f"--output=@{actual_path}"],
        args.output / "run.log")
    actual = np.load(actual_path, allow_pickle=False)[0]
    expected = np.load(args.baseline / "probability.npy", allow_pickle=False)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    actual_boxes, _ = extract_boxes(actual, baseline["metadata"])
    expected_boxes = json.loads((args.baseline / "detections.json").read_text())["regions"]
    if len(actual_boxes) != len(expected_boxes):
        raise AssertionError("IREE and PyTorch region counts differ.")
    region_ious = []
    for actual_box, expected_box in zip(actual_boxes, expected_boxes):
        first, second = Polygon(actual_box["quad"]), Polygon(expected_box["quad"])
        iou = first.intersection(second).area / first.union(second).area
        region_ious.append(iou)
        if iou < 0.99:
            raise AssertionError(f"IREE/PyTorch region overlap below 0.99: {iou}")
    bench_args = [
        str(tools / "iree-benchmark-module"), *runtime_args,
        "--batch_size=1", "--benchmark_min_warmup_time=1",
        "--benchmark_repetitions=3", "--benchmark_format=json",
    ]
    run([*bench_args, "--function=dbnet", f"--input=@{input_path}",
         "--benchmark_min_time=5x",
         f"--benchmark_out={args.output / 'module_benchmark.json'}"],
        args.output / "module_benchmark.log")
    ranked = []
    if args.dispatches:
        scales = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1000.0}
        for source in sorted((args.output / "kernels").glob("*.mlir")):
            kernel_module = source.with_suffix(".vmfb")
            run([str(tools / "iree-compile"), str(source),
                 "--iree-hal-target-backends=llvm-cpu",
                 "--iree-llvmcpu-target-cpu=host", "-o", str(kernel_module)],
                source.with_suffix(".compile.log"))
            bench_json = source.with_suffix(".json")
            run([str(tools / "iree-benchmark-module"),
                 f"--module={kernel_module}", "--device=local-task",
                 f"--task_topology_group_count={args.threads}",
                 "--batch_size=1", "--benchmark_min_warmup_time=1",
                 "--benchmark_min_time=1x",
                 "--benchmark_repetitions=3", "--benchmark_format=json",
                 f"--benchmark_out={bench_json}"],
                source.with_suffix(".benchmark.log"))
            entries = json.loads(bench_json.read_text())["benchmarks"]
            for entry in entries:
                if entry.get("aggregate_name") == "median":
                    ranked.append({
                        "dispatch": entry.get("run_name", entry["name"]),
                        "median_ms": entry["real_time"] * scales[entry["time_unit"]],
                        "source": str(source),
                    })
        ranked.sort(key=lambda row: row["median_ms"], reverse=True)
        if ranked:
            with (args.output / "dispatches.csv").open("w", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=list(ranked[0]))
                writer.writeheader()
                writer.writerows(ranked)
    results = {
        "status": "PASS", "input_shape": list(x.shape), **weight_info,
        "input_sha256": sha256(input_path),
        "max_probability_difference": float(np.max(np.abs(actual - expected))),
        "mean_probability_difference": float(np.mean(np.abs(actual - expected))),
        "matching_regions": len(actual_boxes),
        "minimum_region_iou": min(region_ious) if region_ious else None,
        "onnx_operators": dict(operators), "compile_command": compile_command,
        "workers": args.threads, "precision": "float32",
        "timing_scope": "IREE VM invocation including output allocations; image processing excluded.",
        "dispatch_note": "Isolated dummy-input microbenchmarks; times are not an additive model breakdown.",
        "platform_note": "Host CPU only. Mobile measurements and labeled accuracy remain pending.",
        "dispatches": ranked,
    }
    (args.output / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    write_summary(args.output, results)
    print(f"PASS: IREE probability max difference {results['max_probability_difference']:.3g}; "
          f"{len(actual_boxes)} matching regions.", flush=True)
    for row in ranked[:5]:
        print(f"{row['median_ms']:.3f} ms  {row['dispatch']}", flush=True)
    print(f"Results: {args.output}", flush=True)


if __name__ == "__main__":
    main()
