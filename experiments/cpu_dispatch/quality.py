"""Check CPU DBNet modules against the Pixel fixture and a frozen ICDAR 2015 subset."""
import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import cv2
import iree.runtime as rt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
PRIMARY = ROOT.parent / "cs521-scene-text"
HEIGHT, WIDTH = 192, 320
INPUT_SHAPE = (1, 3, HEIGHT, WIDTH)
OUTPUT_SHAPE = (1, HEIGHT, WIDTH)
MASK_THRESHOLD = 0.30
SCORE_THRESHOLD = 0.50
ATOL, RTOL = 1e-4, 1e-4


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def probability(module, tensor):
    if tensor.shape != INPUT_SHAPE or tensor.dtype != np.float32 or not np.isfinite(tensor).all():
        raise ValueError("Expected a finite float32 input with shape (1, 3, 192, 320)")
    result = module.dbnet(np.ascontiguousarray(tensor)).to_host()
    if result.shape != OUTPUT_SHAPE or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("Expected a finite float32 output with shape (1, 192, 320)")
    return result[0].copy()


def differences(actual, reference):
    error = np.abs(actual - reference)
    return {
        "max_abs": float(error.max()),
        "outside_tolerance": int(np.count_nonzero(error > ATOL + RTOL * np.abs(reference))),
        "mask_flips": int(np.count_nonzero((actual > MASK_THRESHOLD) != (reference > MASK_THRESHOLD))),
    }


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/cpu_dispatch")
    parser.add_argument("--variants", nargs="+", default=["stock", "gemm", "phase", "combined"],
                        help="VMFB stems in --run-dir. The stock control is always included.")
    parser.add_argument("--dataset", type=Path, default=PRIMARY / "data/icdar2015")
    parser.add_argument("--validation", type=Path, default=PRIMARY / "results/icdar2015_validation",
                        help="Saved evaluator snapshot and dataset_manifest.json")
    parser.add_argument("--fixture-dir", type=Path, required=True,
                        help="Directory containing Pixel input.f32 and PyTorch reference.f32")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, help="Defaults to quality-N.json in the run directory")
    return parser.parse_args()


def main():
    args = arguments()
    manifest_path = args.validation / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if not 1 <= args.count <= len(manifest) or args.workers < 1:
        raise ValueError("count must fit the dataset and workers must be positive")
    indices = np.linspace(0, len(manifest) - 1, args.count, dtype=int)
    selected = [manifest[i] for i in indices]
    frozen = args.validation / "scripts_used"
    sys.path.insert(0, str(frozen))
    from dbnet import extract_boxes, prepare_image
    from detector_evaluation import compare_boxes, evaluate_predictions, parse_gt, quality_guard

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rt.flags.parse_flags(f"--task_topology_group_count={args.workers}")
    config = rt.Config("local-task")
    names = list(dict.fromkeys(["stock", *args.variants]))
    paths = {name: args.run_dir / f"{name}.vmfb" for name in names}
    modules = {
        name: rt.load_vm_module(rt.VmModule.mmap(config.vm_instance, str(path)), config)
        for name, path in paths.items()
    }

    input_path = args.fixture_dir / "input.f32"
    reference_path = args.fixture_dir / "reference.f32"
    fixture = np.fromfile(input_path, dtype="<f4").reshape(INPUT_SHAPE)
    expected = np.fromfile(reference_path, dtype="<f4").reshape(OUTPUT_SHAPE)[0]
    if not np.isfinite(expected).all():
        raise ValueError("Pixel reference contains a nonfinite value")
    fixture_checks = {
        name: differences(probability(module, fixture), expected) for name, module in modules.items()
    }

    predictions = {name: {} for name in names}
    comparisons = {name: {} for name in names if name != "stock"}
    records = []
    for row in selected:
        image_id = row["id"]
        image_path = args.dataset / "images" / f"{image_id}.jpg"
        annotation_path = args.dataset / "annotations" / f"gt_{image_id}.txt"
        if digest(image_path) != row["image_sha256"] or digest(annotation_path) != row["annotation_sha256"]:
            raise ValueError(f"Data hash mismatch for {image_id}")
        labels = parse_gt(annotation_path.read_text(encoding="utf-8-sig"))
        records.append({"id": image_id, "gt": labels})
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f"Unable to decode {image_path}")
        # Preserve aspect ratio, then zero-pad the normalized input to the mobile ABI.
        max_long, max_short = (WIDTH, HEIGHT) if image.shape[1] >= image.shape[0] else (HEIGHT, WIDTH)
        resized, meta = prepare_image(image, max_long=max_long, max_short=max_short)
        tensor = np.zeros(INPUT_SHAPE, dtype=np.float32)
        height, width = resized.shape[2:]
        tensor[:, :, :height, :width] = resized.numpy()
        stock_map = probability(modules["stock"], tensor)
        valid_height, valid_width = meta["resized_hw"]
        stock_boxes, _ = extract_boxes(stock_map[:valid_height, :valid_width], meta)
        predictions["stock"][image_id] = stock_boxes
        for name in comparisons:
            candidate = probability(modules[name], tensor)
            boxes, _ = extract_boxes(candidate[:valid_height, :valid_width], meta)
            predictions[name][image_id] = boxes
            comparisons[name][image_id] = {
                **differences(candidate, stock_map),
                "box_match": compare_boxes(stock_boxes, boxes),
            }

    scores = {
        name: evaluate_predictions(records, boxes, score_threshold=SCORE_THRESHOLD)["fixed"]
        for name, boxes in predictions.items()
    }
    guards = {}
    for name in names:
        pairs = list(comparisons.get(name, {}).values())
        guard = quality_guard(scores["stock"], scores[name])
        guards[name] = {
            "passes": (fixture_checks[name]["outside_tolerance"] == 0
                       and guard["status"] == "PASS"
                       and all(p["outside_tolerance"] == 0 and p["box_match"]["status"] == "PASS"
                               for p in pairs)),
            "quality_vs_stock": guard,
            "labeled_max_abs_vs_stock": max((p["max_abs"] for p in pairs), default=0.0),
            "labeled_mask_flips_vs_stock": sum(p["mask_flips"] for p in pairs),
            "labeled_pixels_outside_tolerance": sum(p["outside_tolerance"] for p in pairs),
            "labeled_box_match_failures": sum(p["box_match"]["status"] != "PASS" for p in pairs),
        }
    evidence = {
        "manifest_sha256": digest(manifest_path),
        "subset_selection": "Equally spaced indices in the frozen manifest, inclusive endpoints",
        "subset": selected,
        "evaluator_sha256": {name: digest(frozen / name) for name in ["dbnet.py", "detector_evaluation.py"]},
        "iree_runtime": version("iree-base-runtime"),
        "workers": args.workers,
        "module_sha256": {name: digest(path) for name, path in paths.items()},
        "fixture_sha256": {"input": digest(input_path), "pytorch_reference": digest(reference_path)},
        "shapes": {"input": INPUT_SHAPE, "output": OUTPUT_SHAPE},
        "coordinates": "Stored image orientation, crop padding before contours, undo rounded x/y resize scales",
        "thresholds": {"pixel_mask": MASK_THRESHOLD, "region_score": SCORE_THRESHOLD,
                       "map_atol": ATOL, "map_rtol": RTOL, "paired_minimum_box_iou": 0.99},
        "pixel_vs_pytorch": fixture_checks, "labeled_scores": scores,
        "labeled_vs_stock": comparisons, "guards": guards,
    }
    output = args.output or args.run_dir / f"quality-{args.count}.json"
    output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "scores": scores, "guards": guards}, indent=2))
    return 0 if all(guard["passes"] for guard in guards.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
