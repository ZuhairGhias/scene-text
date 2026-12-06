"""Time decoded ICDAR images through DBNet boxes in two opposite module-load orders."""

import argparse
import json
import os
from pathlib import Path
import platform
import random
import shlex
import subprocess
import sys
import time
from importlib.metadata import version


ROOT = Path(__file__).resolve().parents[2]
PRIMARY = ROOT.parent / "cs521-scene-text"
STAGES = ("preprocess_ms", "inference_ms", "postprocess_ms", "total_ms")


def run_session(args):
    cpu_ids = [int(value) for value in args.cpus.split(",")]
    os.sched_setaffinity(0, cpu_ids)
    import cv2
    import iree.runtime as rt
    import numpy as np
    import torch
    from quality import HEIGHT, WIDTH, INPUT_SHAPE, OUTPUT_SHAPE, digest

    frozen = args.validation / "scripts_used"
    sys.path.insert(0, str(frozen))
    from dbnet import extract_boxes, prepare_image
    from detector_evaluation import compare_boxes

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rt.flags.parse_flags(f"--task_topology_cpu_ids={args.cpus}")
    config = rt.Config("local-task")
    manifest_path = args.validation / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if not 1 <= args.count <= len(manifest):
        raise ValueError("Image count must fit the frozen dataset")
    indices = np.linspace(0, len(manifest) - 1, args.count, dtype=int)
    selected = [manifest[i] for i in indices]
    images = {}
    for entry in selected:
        image_path = args.dataset / "images" / (entry["id"] + ".jpg")
        if digest(image_path) != entry["image_sha256"]:
            raise ValueError(f"Image hash mismatch: {image_path}")
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise ValueError(f"Could not decode {image_path}")
        images[entry["id"]] = bgr

    mapping_order = list(args.variants)
    if args.session == 1:
        mapping_order.reverse()
    modules, hashes = {}, {}
    for name in mapping_order:
        path = args.run_dir / f"{name}.vmfb"
        hashes[name] = digest(path)
        modules[name] = rt.load_vm_module(rt.VmModule.mmap(config.vm_instance, str(path)), config)
    if "stock_copy" in hashes and hashes["stock_copy"] != hashes["stock"]:
        raise ValueError("The A/A control differs from the stock binary")

    def invoke(name, image):
        start = time.perf_counter_ns()
        limits = (WIDTH, HEIGHT) if image.shape[1] >= image.shape[0] else (HEIGHT, WIDTH)
        resized, meta = prepare_image(image, max_long=limits[0], max_short=limits[1])
        tensor = np.zeros(INPUT_SHAPE, dtype=np.float32)
        height, width = resized.shape[2:]
        tensor[:, :, :height, :width] = resized.numpy()
        prepared = time.perf_counter_ns()
        # Includes host input handoff and synchronized host-readable probability map.
        result = modules[name].dbnet(tensor).to_host()
        inferred = time.perf_counter_ns()
        valid_height, valid_width = meta["resized_hw"]
        boxes, _ = extract_boxes(result[0, :valid_height, :valid_width], meta)
        finished = time.perf_counter_ns()
        if result.shape != OUTPUT_SHAPE or result.dtype != np.float32 or not np.isfinite(result).all():
            raise ValueError(f"{name} produced an invalid probability map")
        elapsed = {
            "preprocess_ms": (prepared - start) / 1e6, "inference_ms": (inferred - prepared) / 1e6,
            "postprocess_ms": (finished - inferred) / 1e6, "total_ms": (finished - start) / 1e6,
        }
        return elapsed, boxes

    for _ in range(args.warmups):
        for name in mapping_order:
            invoke(name, images[selected[0]["id"]])
    rng = random.Random(args.seed)
    rows = []
    block = 0
    for repeat in range(args.repeats):
        ids = list(images)
        rng.shuffle(ids)
        order = list(args.variants)
        rng.shuffle(order)
        for pos, image_id in enumerate(ids):
            offset = pos % len(order)
            scheduled = order[offset:] + order[:offset]
            if args.session == 1:
                scheduled = list(reversed(scheduled))
            outputs = {}
            for position, name in enumerate(scheduled):
                elapsed, boxes = invoke(name, images[image_id])
                outputs[name] = boxes
                rows.append({"session": args.session, "block": block, "repeat": repeat,
                             "image_id": image_id, "position": position, "variant": name,
                             "boxes": len(boxes), **elapsed})
            for name in scheduled:
                if compare_boxes(outputs["stock"], outputs[name])["status"] != "PASS":
                    raise ValueError(f"{name} changed boxes on {image_id}")
            block += 1
    model_name = next((line.partition(":")[2].strip() for line in
                       Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), "")
    return {
        "session": args.session, "load_order": mapping_order, "cpu": model_name,
        "affinity": sorted(os.sched_getaffinity(0)), "logical_worker_cpus": cpu_ids,
        "iree_runtime": version("iree-base-runtime"), "opencv": cv2.__version__,
        "torch": str(torch.__version__), "opencv_threads": cv2.getNumThreads(),
        "torch_threads": torch.get_num_threads(), "manifest_sha256": digest(manifest_path),
        "module_sha256": hashes, "images": selected,
        "evaluator_sha256": {s: digest(frozen / s) for s in ["dbnet.py", "detector_evaluation.py"]},
        "raw": rows,
    }


def summarize(rows, variants):
    import numpy as np
    stock = {(r["session"], r["block"]): r["total_ms"] for r in rows if r["variant"] == "stock"}
    stats = {}
    for name in variants:
        group = [r for r in rows if r["variant"] == name]
        ratios = [stock[r["session"], r["block"]] / r["total_ms"] for r in group]
        stats[name] = {
            "n": len(group), "paired_median_total_speedup": float(np.median(ratios)),
            "faster_pairs": sum(ratio > 1.0 for ratio in ratios),
            **{stage: {"median": float(np.median([r[stage] for r in group])),
                       "p95": float(np.percentile([r[stage] for r in group], 95))} for stage in STAGES},
        }
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/cpu_dispatch")
    parser.add_argument("--dataset", type=Path, default=PRIMARY / "data/icdar2015")
    parser.add_argument("--validation", type=Path, default=PRIMARY / "results/icdar2015_validation")
    parser.add_argument("--variants", nargs="+", default=["stock", "stock_copy", "combined"])
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=2, help="repeats per image in each of two processes")
    parser.add_argument("--warmups", type=int, default=2, help="untimed complete calls per variant per process")
    parser.add_argument("--cpus", default="0,2")
    parser.add_argument("--seed", type=int, default=521)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--session", type=int, choices=[0, 1], help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.variants = list(dict.fromkeys(["stock", *args.variants]))
    if min(args.count, args.repeats, args.warmups) < 1:
        parser.error("--count, --repeats and --warmups must be positive")
    if args.session is not None:
        print(json.dumps(run_session(args), allow_nan=False))
        return
    output = args.output or args.run_dir / "pipeline.json"
    if output.exists():
        parser.error(f"Choose a new output path: {output}")
    sessions = []
    command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    for index in range(2):
        completed = subprocess.run([*command, "--session", str(index)], stdout=subprocess.PIPE,
                                   text=True, check=True)
        session = json.loads(completed.stdout)
        session["summary"] = summarize(session["raw"], args.variants)
        sessions.append(session)
    rows = [row for session in sessions for row in session["raw"]]
    report = {
        "scope": "in-memory decoded BGR through original-coordinate boxes; loading/JPEG decode excluded",
        "contract": {"input": [1, 3, 192, 320], "mask_threshold": 0.3,
                     "box_extraction_score_threshold": 0.3,
                     "coordinates": "crop to valid resized extent, then invert rounded x/y scales"},
        "timing": "Input handoff and synchronized host output are included in inference; warm wall-clock calls.",
        "schedule": "Two fresh processes; reversed VMFB load order and reversed per-image variant order.",
        "command": shlex.join(command), "cwd": os.getcwd(), "kernel": platform.release(),
        "seed": args.seed, "warmups_per_variant_per_process": args.warmups,
        "repeats_per_image_per_process": args.repeats, "sessions": sessions,
        "summary": summarize(rows, args.variants),
    }
    with output.open("x") as dst:
        json.dump(report, dst, indent=2, allow_nan=False)
        dst.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
