"""Run unchanged DBNet on a real image and collect a local CPU profile."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile, record_function

from dbnet import (
    IMAGE_PATH, IMAGE_URL, MODEL_PATH, MODEL_URL, ROOT,
    extract_boxes, fetch_assets, load_model, prepare_image, sha256,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download pinned demo assets.")
    parser.add_argument("--image", type=Path, default=IMAGE_PATH)
    parser.add_argument("--checkpoint", type=Path, default=MODEL_PATH)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "local_dbnet")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--profile-iterations", type=int, default=3)
    parser.add_argument("--max-long", type=int, default=1333)
    parser.add_argument("--max-short", type=int, default=736)
    args = parser.parse_args()
    for name in ("threads", "iterations", "profile_iterations", "max_long", "max_short"):
        if getattr(args, name) < 1:
            parser.error(f"{name} must be positive")
    if args.warmup < 0:
        parser.error("warmup must be nonnegative")
    return args


def stats(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "mean_ms": float(array.mean()),
        "std_ms": float(array.std()),
        "samples_ms": array.tolist(),
    }


def shapes(value):
    if isinstance(value, torch.Tensor):
        return list(value.shape)
    if isinstance(value, (tuple, list)):
        return [shapes(item) for item in value]
    return None


@contextmanager
def block_regions(model):
    handles, active, io_shapes = [], {}, {}
    for name, module in model.profile_blocks().items():
        label = "block::" + name
        active[label] = []

        def before(module, inputs, label=label):
            scope = record_function(label)
            scope.__enter__()
            active[label].append(scope)
            io_shapes.setdefault(label, {})["input"] = shapes(inputs)

        def after(module, inputs, output, label=label):
            io_shapes.setdefault(label, {})["output"] = shapes(output)
            active[label].pop().__exit__(None, None, None)

        handles.append(module.register_forward_pre_hook(before))
        handles.append(module.register_forward_hook(after, always_call=True))
    try:
        yield io_shapes
    finally:
        for handle in handles:
            handle.remove()
        for scopes in active.values():
            for scope in reversed(scopes):
                scope.__exit__(None, None, None)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cpu_name():
    if platform.system() == "Darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.machine()


@torch.inference_mode()
def main():
    args = arguments()
    if args.fetch:
        fetch_assets()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory is not empty; choose a new --output path.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    model, weight_info = load_model(args.checkpoint)
    bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(f"Could not read image: {args.image}")
    tensor, image_meta = prepare_image(bgr, args.max_long, args.max_short)

    print(f"Input {tuple(tensor.shape)}; CPU threads={args.threads}", flush=True)
    for _ in range(args.warmup):
        probability = model(tensor)[0].numpy()
        extract_boxes(probability, image_meta)

    samples = {name: [] for name in ("prepare", "network", "postprocess", "total")}
    for _ in range(args.iterations):
        begin = perf_counter()
        tensor, image_meta = prepare_image(bgr, args.max_long, args.max_short)
        prepared = perf_counter()
        probability = model(tensor)[0].numpy()
        forwarded = perf_counter()
        boxes, mask = extract_boxes(probability, image_meta)
        finished = perf_counter()
        samples["prepare"].append((prepared - begin) * 1000)
        samples["network"].append((forwarded - prepared) * 1000)
        samples["postprocess"].append((finished - forwarded) * 1000)
        samples["total"].append((finished - begin) * 1000)

    if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
        raise ValueError("Invalid probability map.")
    args.output.mkdir(parents=True, exist_ok=True)
    with block_regions(model) as io_shapes:
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as profiler:
            for _ in range(args.profile_iterations):
                with record_function("detector.network"):
                    model(tensor)
    events = profiler.key_averages()
    total_us = next(e.cpu_time_total for e in events if e.key == "detector.network")
    blocks = [{
        "block": event.key.removeprefix("block::"),
        "profile_ms_per_image": event.cpu_time_total / args.profile_iterations / 1000,
        "profile_share_percent": event.cpu_time_total / total_us * 100,
        "input_shapes": json.dumps(io_shapes[event.key]["input"]),
        "output_shape": json.dumps(io_shapes[event.key]["output"]),
    } for event in events if event.key.startswith("block::")]
    blocks.sort(key=lambda row: row["profile_ms_per_image"], reverse=True)
    operators = [{
        "operator": event.key,
        "self_ms_per_image": event.self_cpu_time_total / args.profile_iterations / 1000,
        "calls_per_image": event.count / args.profile_iterations,
    } for event in events if event.key.startswith("aten::")]
    operators.sort(key=lambda row: row["self_ms_per_image"], reverse=True)
    write_csv(args.output / "blocks.csv", blocks)
    write_csv(args.output / "operators.csv", operators)
    profiler.export_chrome_trace(str(args.output / "trace.json"))

    np.save(args.output / "input.npy", tensor.numpy())
    np.save(args.output / "probability.npy", probability)
    resized_h, resized_w = image_meta["resized_hw"]
    cv2.imwrite(str(args.output / "probability.png"),
                np.round(probability[:resized_h, :resized_w] * 255).astype(np.uint8))
    cv2.imwrite(str(args.output / "mask.png"), mask[:resized_h, :resized_w])
    overlay = bgr.copy()
    for detection in boxes:
        quad = np.round(detection["quad"]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [quad], True, (0, 200, 0), 2)
    cv2.imwrite(str(args.output / "detections.png"), overlay)
    (args.output / "detections.json").write_text(
        json.dumps({"image": str(args.image), "regions": boxes}, indent=2) + "\n"
    )
    metadata = {
        "model": "MMOCR DBNet ResNet18 FPNC ICDAR2015",
        "source_version": "MMOCR v1.0.1",
        "adapter": "inference-only; upstream inference-module checks are separate from dataset evaluation",
        "checkpoint_url": MODEL_URL,
        **weight_info,
        "image_url": IMAGE_URL if args.image.resolve() == IMAGE_PATH.resolve() else None,
        "image_sha256": sha256(args.image),
        **image_meta,
        "precision": "float32",
        "mask_threshold": 0.3, "score_threshold": 0.3, "unclip_ratio": 1.5,
        "cpu": cpu_name(), "platform": platform.platform(),
        "logical_cpus": os.cpu_count(), "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(), "opencv_threads": 1,
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "versions": {name: version(name) for name in (
            "torch", "torchvision", "numpy", "opencv-python", "iree-base-compiler"
        )},
        "warmups": args.warmup, "iterations": args.iterations,
        "profile_iterations": args.profile_iterations,
        "timing_scope": "CPU warm inference; excludes downloads, model load and image decoding",
        "profile_note": "Disjoint block inclusive times; profiler adds overhead. Use uninstrumented timing for latency.",
        "accuracy_note": "Demo has no ground truth; no detection accuracy metric has been measured.",
        "mobile_note": "Local development machine only; not mobile performance.",
        "git_base_commit": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_sha256": {name: sha256(ROOT / "scripts" / name)
                          for name in ("dbnet.py", "profile_detector.py")},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    timing = {name: stats(values) for name, values in samples.items()}
    report = {"metadata": metadata, "timing": timing, "regions": len(boxes),
              "blocks": blocks, "operators": operators}
    (args.output / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
    summary = [
        "# Local DBNet CPU profile", "",
        f"Model: {metadata['model']}",
        f"CPU: {metadata['cpu']}; threads: {args.threads}",
        f"Input: {image_meta['input_shape']}; detected regions: {len(boxes)}", "",
        "## Uninstrumented warm timings", "",
        "| Component | Median ms | p95 ms |", "| --- | ---: | ---: |",
    ]
    summary += [f"| {name} | {data['median_ms']:.3f} | {data['p95_ms']:.3f} |"
                for name, data in timing.items()]
    summary += ["", "## Instrumented block ranking", "",
                "| Block | ms/image | Share |", "| --- | ---: | ---: |"]
    summary += [f"| {row['block']} | {row['profile_ms_per_image']:.3f} | "
                f"{row['profile_share_percent']:.1f}% |" for row in blocks]
    summary += [
        "", "Profiler overhead affects these numbers. Block shares exclude outer Python",
        "work; the blocks are disjoint, so parent/child timings are not double-counted.",
        "This is one local demo input, without labeled accuracy evaluation.",
        "IREE and phone profiling must confirm the eventual optimization target.", "",
    ]
    (args.output / "report.md").write_text("\n".join(summary))
    print(f"Detected {len(boxes)} regions; network median "
          f"{timing['network']['median_ms']:.3f} ms", flush=True)
    for row in blocks:
        print(f"  {row['block']:<20} {row['profile_ms_per_image']:8.3f} ms "
              f"({row['profile_share_percent']:5.1f}%)", flush=True)
    print(f"Report: {args.output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
