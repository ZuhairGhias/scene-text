"""Prepare, capture, or score detector maps for all 500 ICDAR 2015 Challenge 4 images."""
import argparse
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


def capture(args):
    """Use the patched Android run-module CLI; model load time is outside the quality metric."""
    args.maps.mkdir(parents=True, exist_ok=False)
    function = "main" if args.detector == "craft" else "dbnet"
    files = {"model.vmfb": args.model, "inputs": args.inputs}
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
                filename = name + ".f32"
                subprocess.run([binary, "--device=vulkan", "--module=" + paths["model.vmfb"],
                                "--function=" + function, "--input=" + SHAPES[args.detector] +
                                "=@" + str(args.inputs / filename), "--output=@" + str(args.maps / filename)],
                               stdout=subprocess.DEVNULL, check=True)


def score(args):
    from detector_evaluation import evaluate_predictions, parse_gt
    from postprocess import extract_boxes

    if args.detector == "craft":
        sys.path.insert(0, str(args.easyocr / "easyocr"))
        from craft_utils import getDetBoxes_core
    metadata = json.loads((args.inputs / "metadata.json").read_text())
    records, first, second = [], {}, {}
    max_error, equal_maps, changed_boxes = 0.0, 0, 0
    for name in NAMES:
        records.append({"id": name, "gt": parse_gt((args.gt / ("gt_" + name + ".txt")).read_text(encoding="utf-8-sig"))})
        maps = [np.fromfile(folder / (name + ".f32"), "<f4") for folder in (args.baseline, args.candidate)]
        max_error = max(max_error, float(np.max(np.abs(maps[0] - maps[1]))))
        equal_maps += int(maps[0].tobytes() == maps[1].tobytes())
        for raw, predictions in zip(maps, (first, second)):
            assert np.isfinite(raw).all()
            if args.detector == "craft":
                oh, ow, rh, rw = metadata[name]
                scores = raw.reshape(48, 80, 2)[:(rh+1)//2, :(rw+1)//2]
                boxes, _, _ = getDetBoxes_core(scores[:, :, 0], scores[:, :, 1], 0.7, 0.4, 0.4)
                predictions[name] = [{"quad": (box * [2*ow/rw, 2*oh/rh]).tolist(), "score": 1.0} for box in boxes]
            else:
                height, width = metadata[name]["resized_hw"]
                predictions[name], _ = extract_boxes(raw.reshape(192, 320)[:height, :width], metadata[name])
        changed_boxes += int([b["quad"] for b in first[name]] != [b["quad"] for b in second[name]])
    result = {"images": len(records), "identical_maps": equal_maps, "max_abs": max_error,
              "images_with_changed_boxes": changed_boxes}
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
            cmd.add_argument("--serial", help="ADB serial for physical Android capture")
        if name == "score":
            cmd.add_argument("--easyocr", type=Path, help="Pinned source checkout for CRAFT box decoding")
    args = parser.parse_args()
    if args.command == "score" and args.detector == "craft" and not args.easyocr:
        parser.error("CRAFT scoring requires --easyocr")
    {"prepare": prepare, "capture": capture, "score": score}[args.command](args)
