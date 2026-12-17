"""Prepare, capture, or score detector maps for all 500 ICDAR 2015 Challenge 4 images."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from repeat import runner

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
NAMES = [f"img_{i}" for i in range(1, 501)]
SHAPES = {"craft": "1x3x96x160xf32", "dbnet": "1x3x192x320xf32"}


def prepare(args):
    import cv2
    from craft.inputs import prepare_image as prepare_craft
    from preprocess import prepare_image as prepare_dbnet

    args.inputs.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for name in NAMES:
        path = args.images / (name + ".jpg")
        if args.detector == "craft":
            tensor, metadata[name] = prepare_craft(path)
        else:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            limits = (320, 192) if image.shape[1] >= image.shape[0] else (192, 320)
            resized, metadata[name] = prepare_dbnet(image, *limits)
            tensor = np.zeros((1, 3, 192, 320), dtype=np.float32)
            tensor[:, :, :resized.shape[2], :resized.shape[3]] = resized.numpy()
        tensor.tofile(args.inputs / (name + ".f32"))
    (args.inputs / "metadata.json").write_text(json.dumps(metadata))


def tensor_digest(folder):
    """Hash the 500 fixed-size tensors in image ID order."""
    digest = hashlib.sha256()
    for name in NAMES:
        digest.update((folder / f"{name}.f32").read_bytes())
    return digest.hexdigest()


def capture(args):
    """Run one model per image. This path measures quality only."""
    args.maps.mkdir(parents=True, exist_ok=False)
    function = "main" if args.detector == "craft" else "dbnet"
    files = {"model.vmfb": args.model, "inputs": args.inputs}
    receipt = {
        "detector": args.detector,
        "device": args.device,
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(args.runner.read_bytes()).hexdigest(),
        "inputs_sha256": tensor_digest(args.inputs),
    }
    with runner(args.runner, args.serial, files) as (binary, paths, adb):
        if adb:
            remote = paths["model.vmfb"].rsplit("/", 1)[0]
            script = (
                'set -e; cd ' + remote + '; mkdir maps; '
                'for input in inputs/img_*.f32; do '
                './run --device=vulkan --module=model.vmfb --function=' + function +
                ' --input=' + SHAPES[args.detector] + '=@"$input" --output=@"maps/${input##*/}"; done'
            )
            subprocess.run([*adb, "shell", script], stdout=subprocess.DEVNULL, check=True)
            subprocess.run([*adb, "pull", remote + "/maps/.", str(args.maps)], check=True)
        else:
            for name in NAMES:
                filename = f"{name}.f32"
                subprocess.run([
                    binary, f"--device={args.device}", f"--module={args.model}",
                    f"--function={function}", f"--input={SHAPES[args.detector]}=@{args.inputs / filename}",
                    f"--output=@{args.maps / filename}",
                ], stdout=subprocess.DEVNULL, check=True)
    receipt["outputs_sha256"] = tensor_digest(args.maps)
    (args.maps / "capture.json").write_text(json.dumps(receipt, indent=2) + "\n")


def score(args):
    if args.baseline.samefile(args.candidate):
        raise ValueError("Choose separate baseline and candidate map directories.")

    from detector_evaluation import evaluate_predictions, parse_gt
    from postprocess import extract_boxes

    if args.detector == "craft":
        sys.path.insert(0, str(args.easyocr / "easyocr"))
        from craft_utils import getDetBoxes_core

    metadata = json.loads((args.inputs / "metadata.json").read_text())
    records, first, second = [], {}, {}
    max_error, equal_maps, mask_flips = 0.0, 0, 0
    changed_images = []
    for name in NAMES:
        annotation = (args.gt / f"gt_{name}.txt").read_text(encoding="utf-8-sig")
        records.append({"id": name, "gt": parse_gt(annotation)})
        baseline, candidate = [
            np.fromfile(folder / f"{name}.f32", "<f4") for folder in (args.baseline, args.candidate)
        ]
        for raw, predictions in ((baseline, first), (candidate, second)):
            if not np.isfinite(raw).all():
                raise ValueError(f"Nonfinite {args.detector} output for {name}")
            if args.detector == "craft":
                oh, ow, rh, rw = metadata[name]
                scores = raw.reshape(48, 80, 2)[:(rh + 1) // 2, :(rw + 1) // 2]
                boxes, _, _ = getDetBoxes_core(scores[:, :, 0], scores[:, :, 1], 0.7, 0.4, 0.4)
                scale = [2 * ow / rw, 2 * oh / rh]
                predictions[name] = [{"quad": (box * scale).tolist(), "score": 1.0} for box in boxes]
            else:
                if raw.min() < 0 or raw.max() > 1:
                    raise ValueError(f"Invalid DBNet probabilities for {name}")
                height, width = metadata[name]["resized_hw"]
                predictions[name], _ = extract_boxes(raw.reshape(192, 320)[:height, :width], metadata[name])

        max_error = max(max_error, float(np.max(np.abs(baseline - candidate))))
        equal_maps += baseline.tobytes() == candidate.tobytes()
        if args.detector == "dbnet":
            mask_flips += int(np.count_nonzero((baseline > 0.3) != (candidate > 0.3)))
        if sorted(b["quad"] for b in first[name]) != sorted(b["quad"] for b in second[name]):
            changed_images.append(name)

    result = {
        "images": len(records), "identical_maps": equal_maps, "max_abs": max_error,
        "images_with_changed_boxes": len(changed_images), "changed_images": changed_images,
    }
    if args.detector == "dbnet":
        result["mask_flips"] = mask_flips
    for label, predictions in (("baseline", first), ("candidate", second)):
        result[label] = {"boxes": sum(map(len, predictions.values())),
                         "scores": evaluate_predictions(records, predictions)["fixed"]}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, paths in [("prepare", ["images"]), ("capture", ["model", "runner", "maps"]),
                        ("score", ["gt", "baseline", "candidate", "out"])]:
        cmd = commands.add_parser(name)
        cmd.add_argument("--detector", choices=SHAPES, required=True)
        for flag in ["inputs", *paths]:
            cmd.add_argument("--" + flag, type=Path, required=True)
        if name == "capture":
            target = cmd.add_mutually_exclusive_group()
            target.add_argument("--serial", help="ADB serial for physical Android capture")
            target.add_argument("--device", default="vulkan", help="Desktop Vulkan device URI")
        if name == "score":
            cmd.add_argument("--easyocr", type=Path, help="Pinned source checkout for CRAFT box decoding")
    args = parser.parse_args()
    if args.command == "score" and args.detector == "craft" and not args.easyocr:
        parser.error("CRAFT scoring requires --easyocr")
    {"prepare": prepare, "capture": capture, "score": score}[args.command](args)
