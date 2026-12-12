"""One command: labeled DBNet accuracy, profiling, and prediction-regression guards."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

from reference_assets import ROOT, extract_boxes, fetch_assets, load_model, prepare_image, sha256
from detector_evaluation import (
    PUBLISHED, compare_boxes, dataset_fingerprint, evaluate_predictions,
    prepare_dataset, quality_guard, require_evaluable_ground_truth,
)
from profile_detector import cpu_name, stats

PREPROCESSING = {"max_long": 1333, "max_short": 736, "mask_threshold": 0.3,
                 "minimum_region_score": 0.3, "unclip_ratio": 1.5}
PROTOCOL = {"metric": "MMEval HmeanIoU", "version": "0.2.1", "strategy": "vanilla",
            "match_iou": 0.5, "ignore_precision": 0.5,
            "score_thresholds": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}


def verify_reference(reference, metadata):
    for key in ("dataset_fingerprint", "checkpoint_sha256", "preprocessing",
                "evaluation_protocol", "operating_score_threshold"):
        if reference["metadata"].get(key) != metadata[key]:
            raise ValueError(f"Reference differs in {key}; cannot claim a comparable result.")


def valid_map(probability, tensor):
    if probability.shape != tuple(tensor.shape[-2:]):
        raise ValueError("Wrong probability-map shape.")
    if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
        raise ValueError("Invalid probability-map values.")


def format_metrics(metrics):
    return (f"P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, "
            f"F1={metrics['hmean']:.4f}")


def write_report(output, report):
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# DBNet accuracy and profiling", "", f"Overall status: {report['status']}"]
    if "metadata" in report:
        meta = report["metadata"]
        lines += [
            f"Dataset: {meta['dataset']['name']}; {meta['evaluated_images']}/{meta['dataset']['available_images']} images.",
            f"Full 500-image ICDAR2015 test evaluation: {meta['full_icdar2015_test']}.",
            f"Hardware: {meta['cpu']}; {meta['threads']} threads; desktop WSL CPU only.",
            f"Fixed operating confidence threshold: {meta['operating_score_threshold']}.", "",
            "## Labeled detection quality", "",
            "| Run | Images | Precision | Recall | F1 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        if "pytorch_accuracy" in report:
            fixed = report["pytorch_accuracy"]["fixed"]
            lines.append(f"| PyTorch reference | {meta['evaluated_images']} | "
                         f"{fixed['precision']:.4f} | {fixed['recall']:.4f} | {fixed['hmean']:.4f} |")
            best = report["pytorch_accuracy"]["best"]
            threshold = report["pytorch_accuracy"]["best_threshold"]
            lines.append(f"| PyTorch published-protocol best (threshold {threshold:.1f}) | "
                         f"{meta['evaluated_images']} | {best['precision']:.4f} | "
                         f"{best['recall']:.4f} | {best['hmean']:.4f} |")
        if "iree_accuracy" in report:
            fixed = report["iree_accuracy"]["fixed"]
            lines.append(f"| IREE candidate | {meta['iree_images']} | "
                         f"{fixed['precision']:.4f} | {fixed['recall']:.4f} | {fixed['hmean']:.4f} |")
            ref = report["iree_reference_subset_accuracy"]["fixed"]
            lines.append(f"| Same-image PyTorch subset | {meta['iree_images']} | "
                         f"{ref['precision']:.4f} | {ref['recall']:.4f} | {ref['hmean']:.4f} |")
        lines += ["", "F1 measures text-region detection, not transcription.",
                  "Ignore regions marked ### are handled by the official polygon metric.",
                  "The published reference uses the best score-threshold result; the safety",
                  "guard uses the SAME fixed threshold for reference and candidate.",
                  "Never compare a candidate subset with a full-dataset aggregate.", ""]
    if "published_reproduction" in report:
        item = report["published_reproduction"]
        lines += ["## Published-checkpoint reproduction", "",
                  f"Status: {item['status']}; published F1: 0.8169.",
                  f"Measured best-threshold F1: {item['measured_best_f1']:.6f}; "
                  f"threshold: {item['best_threshold']}.",
                  f"Predeclared allowed reproduction shortfall: {item['tolerance']:.4f}.", ""]
    if "pytorch_latency" in report:
        lines += ["## Timings", "", "| Scope | Median ms | p95 ms |",
                  "| --- | ---: | ---: |"]
        for name, values in report["pytorch_latency"].items():
            lines.append(f"| PyTorch dataset {name} | {values['median_ms']:.3f} | {values['p95_ms']:.3f} |")
        if "pytorch_profile" in report:
            item = report["pytorch_profile"]["timing"]["network"]
            lines.append(f"| PyTorch representative warm network | {item['median_ms']:.3f} | {item['p95_ms']:.3f} |")
        if "iree_profile" in report:
            lines.append(f"| IREE representative warm VM invocation | {report['iree_profile']['median_ms']:.3f} | - |")
        lines += ["", "Dataset timings vary with scene/input shape and exclude image decoding.",
                  "Representative profiling uses the first labeled scene, not the unlabeled demo.",
                  "Instrumented block/operator times are separate from uninstrumented latency.",
                  "IREE timing excludes file IO and compilation, but includes VM/output allocation.",
                  "This is not a phone measurement.", ""]
    if report.get("gates"):
        lines += ["## Safety checks", ""]
        for name, result in report["gates"].items():
            lines.append(f"- {name}: {result['status']}")
            lines += [f"  - {message}" for message in result.get("failures", [])]
    if report.get("failure"):
        lines += ["", "Execution failure: " + report["failure"]]
    lines += ["", "Predictions, image/annotation hashes, raw timing samples, commands, tool",
              "versions, compiler flags, and script snapshots are retained.",
              "A nonzero exit code rejects a failed quality/numerical/integrity gate.",
              "Use separate training/calibration data for tuning; do not tune on test labels.", ""]
    (output / "report.md").write_text("\n".join(lines))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("icdar2015", "mini"), default="icdar2015")
    parser.add_argument("--fetch-data", action="store_true")
    parser.add_argument("--dataset-transport", choices=("https", "http"), default="https",
                        help="HTTP opt-in for checksum-pinned public data only; never disables TLS.")
    parser.add_argument("--output", type=Path, default=ROOT / "results/validated_baseline")
    parser.add_argument("--limit", type=int, help="Explicit smoke subset; not published-score reproduction.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--reference", type=Path, help="Prior predictions.json for same-data regression guard.")
    parser.add_argument("--iree-images", type=int, default=0,
                        help="Also compile/evaluate IREE on this many identical labeled images.")
    parser.add_argument("--compile-flag", action="append", default=[])
    parser.add_argument("--allow-numeric-drift", action="store_true",
                        help="Approximation mode: keep quality guards but allow map/box differences.")
    parser.add_argument("--max-f1-drop", type=float, default=0)
    parser.add_argument("--max-precision-drop", type=float, default=0)
    parser.add_argument("--max-recall-drop", type=float, default=0)
    parser.add_argument("--published-tolerance", type=float, default=0.005,
                        help="Full-baseline reproduction floor: 0.8169 minus this fraction.")
    args = parser.parse_args()
    if args.threads < 1 or args.iree_images < 0 or (args.limit is not None and args.limit < 1):
        parser.error("threads/limit must be positive and iree-images nonnegative.")
    if args.score_threshold not in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        parser.error("score-threshold must be 0.3, 0.4, ..., 0.8.")
    for name in ("max_f1_drop", "max_precision_drop", "max_recall_drop", "published_tolerance"):
        if not np.isfinite(getattr(args, name)) or not 0 <= getattr(args, name) <= 1:
            parser.error(f"{name} must be a finite fraction in [0,1].")
    if (args.compile_flag or args.allow_numeric_drift) and not args.iree_images:
        parser.error("IREE flags/approximation mode require --iree-images.")
    return args


@torch.inference_mode()
def main():
    args = arguments()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a fresh --output directory; existing results are never overwritten.")
    output.mkdir(parents=True, exist_ok=True)
    report = {"status": "RUNNING", "gates": {}}

    def guard(first, second):
        return quality_guard(first, second, args.max_f1_drop,
                             args.max_precision_drop, args.max_recall_drop)

    try:
        snapshots = output / "scripts_used"
        snapshots.mkdir()
        for name in (
            "dbnet.py", "preprocess.py", "postprocess.py", "reference_assets.py",
            "detector_evaluation.py", "benchmark_detector.py", "iree_detector.py",
            "profile_detector.py",
        ):
            (snapshots / name).write_bytes((ROOT / "scripts" / name).read_bytes())
        for source in sorted((ROOT / "tests").glob("test_*.py")):
            (snapshots / source.name).write_bytes(source.read_bytes())
        unit = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s",
                               str(ROOT / "tests"), "-v"], cwd=ROOT, capture_output=True, text=True)
        (output / "tests.log").write_text(unit.stdout + unit.stderr)
        if unit.returncode:
            raise RuntimeError("Evaluation/quality-guard unit tests failed.")
        report["gates"]["unit_tests"] = {"status": "PASS"}
        records, dataset_info = prepare_dataset(args.dataset, args.fetch_data, args.dataset_transport)
        if args.limit is not None:
            records = records[:args.limit]
        evaluable_gt = require_evaluable_ground_truth(records)
        if args.iree_images > len(records):
            raise ValueError("iree-images exceeds the evaluated dataset.")
        digest, manifest = dataset_fingerprint(records)
        if args.fetch_data:
            fetch_assets()
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        cv2.setNumThreads(1)
        model, weights = load_model()
        metadata = {
            **weights, "dataset": dataset_info, "dataset_fingerprint": digest,
            "evaluated_images": len(records),
            "evaluable_gt_regions": evaluable_gt,
            "full_icdar2015_test": args.dataset == "icdar2015" and len(records) == 500,
            "iree_images": args.iree_images, "cpu": cpu_name(), "threads": args.threads,
            "preprocessing": PREPROCESSING, "evaluation_protocol": PROTOCOL,
            "operating_score_threshold": args.score_threshold, "precision": "float32 reference",
            "compile_flags": args.compile_flag, "allow_numeric_drift": args.allow_numeric_drift,
            "command": [sys.executable, *sys.argv],
            "prediction_tolerances": {"map_rtol": 1e-4, "map_atol": 1e-4,
                                      "minimum_matched_box_iou": 0.99},
            "quality_budgets": {"f1": args.max_f1_drop, "precision": args.max_precision_drop,
                                "recall": args.max_recall_drop},
            "versions": {name: version(name) for name in
                         ("torch", "numpy", "mmeval", "scipy", "iree-base-compiler", "iree-base-runtime")},
            "source_sha256": {p.name: sha256(p) for p in snapshots.iterdir()},
            "git_base_commit": subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        report["metadata"] = metadata
        (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        reference = None
        if args.reference:
            reference = json.loads(args.reference.read_text())
            verify_reference(reference, metadata)
            if reference.get("status") != "PASS":
                raise ValueError("A failed/incomplete reference cannot be used as a quality baseline.")
        predictions, timings = {}, {name: [] for name in ("prepare", "network", "postprocess", "total")}
        first = cv2.imread(str(records[0]["image"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if first is None:
            raise ValueError("Unreadable first dataset image.")
        first_tensor, _ = prepare_image(first)
        for _ in range(3):
            model(first_tensor)
        for index, row in enumerate(records, 1):
            bgr = cv2.imread(str(row["image"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if bgr is None:
                raise ValueError(f"Unreadable dataset image: {row['image']}")
            start = perf_counter()
            tensor, meta = prepare_image(bgr)
            prepared = perf_counter()
            probability = model(tensor)[0].numpy()
            forwarded = perf_counter()
            valid_map(probability, tensor)
            regions, _ = extract_boxes(probability, meta)
            finished = perf_counter()
            predictions[row["id"]] = regions
            for key, value in (("prepare", prepared - start), ("network", forwarded - prepared),
                               ("postprocess", finished - forwarded), ("total", finished - start)):
                timings[key].append(value * 1000)
            if index % 25 == 0 or index == len(records):
                print(f"PyTorch: {index}/{len(records)} labeled images", flush=True)
        accuracy = evaluate_predictions(records, predictions, args.score_threshold)
        report["pytorch_accuracy"] = accuracy
        report["pytorch_latency"] = {key: stats(values) for key, values in timings.items()}
        print("PyTorch fixed: " + format_metrics(accuracy["fixed"]), flush=True)
        print("PyTorch published-protocol best: " + format_metrics(accuracy["best"]), flush=True)
        if metadata["full_icdar2015_test"]:
            passed = accuracy["best"]["hmean"] + args.published_tolerance + 0.00005 >= PUBLISHED["hmean"]
            report["published_reproduction"] = {
                "status": "PASS" if passed else "FAIL", "published": PUBLISHED,
                "measured_best_f1": accuracy["best"]["hmean"], "best_threshold": accuracy["best_threshold"],
                "tolerance": args.published_tolerance,
            }
            report["gates"]["published_baseline_floor"] = {
                "status": "PASS" if passed else "FAIL",
                "failures": [] if passed else ["Full test F1 is below the predeclared reproduction floor."]}
        else:
            report["published_reproduction_note"] = "Partial/mini data: no published-score reproduction claim."
        if reference:
            previous = evaluate_predictions(records, reference["predictions"], args.score_threshold)
            report["gates"]["previous_reference_quality"] = guard(previous["fixed"], accuracy["fixed"])
        # Real-label negative control: removing every prediction must be rejected.
        empty = {row["id"]: [] for row in records}
        empty_accuracy = evaluate_predictions(records, empty, args.score_threshold)
        negative = quality_guard(accuracy["fixed"], empty_accuracy["fixed"])
        if negative["status"] != "FAIL":
            raise RuntimeError("Negative control did not reject empty predictions.")
        report["gates"]["empty_prediction_negative_control"] = {"status": "PASS",
                                                               "rejected_f1": empty_accuracy["fixed"]["hmean"]}
        (output / "predictions.json").write_text(json.dumps(
            {"status": "RUNNING", "metadata": metadata, "predictions": predictions}, indent=2) + "\n")
        write_report(output, report)

        # One representative warm profile is distinct from dataset-loop timings.
        command = [sys.executable, str(ROOT / "scripts/profile_detector.py"), "--image",
                   str(records[0]["image"]), "--output", str(output / "pytorch_profile"),
                   "--threads", str(args.threads)]
        profiled = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        (output / "pytorch_profile.log").write_text(profiled.stdout + profiled.stderr)
        (output / "profile_command.json").write_text(json.dumps(command, indent=2) + "\n")
        if profiled.returncode:
            raise RuntimeError("Representative PyTorch profile failed.")
        report["pytorch_profile"] = json.loads((output / "pytorch_profile/profile.json").read_text())

        if args.iree_images:
            from iree_detector import IreeDetector
            candidate = IreeDetector(model, output / "iree", args.threads, args.compile_flag)
            subset, actual, agreement = records[:args.iree_images], {}, []
            for index, row in enumerate(subset, 1):
                bgr = cv2.imread(str(row["image"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                tensor, meta = prepare_image(bgr)
                expected_map = model(tensor)[0].numpy()
                actual_map = candidate.predict(tensor, row["id"])
                valid_map(actual_map, tensor)
                regions, _ = extract_boxes(actual_map, meta)
                actual[row["id"]] = regions
                numerical = bool(np.allclose(actual_map, expected_map, rtol=1e-4, atol=1e-4))
                boxes = compare_boxes(predictions[row["id"]], regions)
                agreement.append({"id": row["id"], "maps_close": numerical,
                                  "max_absolute_difference": float(np.max(np.abs(actual_map - expected_map))),
                                  "boxes": boxes, "input_shape": list(tensor.shape)})
                print(f"IREE: {index}/{len(subset)} labeled images; map error "
                      f"{agreement[-1]['max_absolute_difference']:.3g}", flush=True)
            subset_predictions = {row["id"]: predictions[row["id"]] for row in subset}
            ref_accuracy = evaluate_predictions(subset, subset_predictions, args.score_threshold)
            candidate_accuracy = evaluate_predictions(subset, actual, args.score_threshold)
            report["iree_reference_subset_accuracy"] = ref_accuracy
            report["iree_accuracy"] = candidate_accuracy
            report["prediction_agreement"] = agreement
            report["gates"]["iree_quality"] = guard(ref_accuracy["fixed"], candidate_accuracy["fixed"])
            strict_failed = [row["id"] for row in agreement
                             if not row["maps_close"] or row["boxes"]["status"] != "PASS"]
            report["gates"]["iree_prediction_agreement"] = {
                "status": "SKIPPED_APPROXIMATION_MODE" if args.allow_numeric_drift else
                          ("FAIL" if strict_failed else "PASS"),
                "failures": [] if args.allow_numeric_drift else
                            [f"Prediction equivalence failed: {name}" for name in strict_failed],
            }
            (output / "iree_predictions.json").write_text(json.dumps(
                {"metadata": metadata, "predictions": actual}, indent=2) + "\n")
            report["iree_profile"] = candidate.benchmark(first_tensor)
            report["iree_modules"] = [{"shape": list(shape), "module_sha256": item["module_sha256"]}
                                      for shape, item in candidate.modules.items()]
            print("IREE same-subset fixed: " + format_metrics(candidate_accuracy["fixed"]), flush=True)

        report["status"] = "FAIL" if any(result["status"] == "FAIL"
                                         for result in report["gates"].values()) else "PASS"
        # A baseline artifact cannot be marked PASS if any overall gate failed.
        baseline_artifact = json.loads((output / "predictions.json").read_text())
        baseline_artifact["status"] = report["status"]
        (output / "predictions.json").write_text(json.dumps(baseline_artifact, indent=2) + "\n")
        write_report(output, report)
        print(f"{report['status']}: {output / 'report.md'}", flush=True)
        return 0 if report["status"] == "PASS" else 1
    except Exception as error:
        report["status"], report["failure"] = "FAIL", f"{type(error).__name__}: {error}"
        artifact = output / "predictions.json"
        if artifact.exists():
            old = json.loads(artifact.read_text())
            old["status"] = "FAIL"
            artifact.write_text(json.dumps(old, indent=2) + "\n")
        write_report(output, report)
        print(report["failure"], file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
