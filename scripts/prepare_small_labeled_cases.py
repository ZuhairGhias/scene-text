"""Prepare a fixed 192x320 labeled DBNet subset from the pinned mini ICDAR archive.

These inputs are for paired candidate evaluation, not for tuning a candidate.
The 192x320 fit-and-pad workload differs from the published full-size protocol.
"""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dbnet import load_model
from preprocess import image_to_tensor

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SHA256 = "00177c12358cf133649005e08f38811ad965efa9ef075ea31aebbb108d632cc9"
CHECKPOINT_SHA256 = "7c0e94f2f52e014fa423f489e059640e10f765f3c34f38b80454d7b850174cfb"


def prepare_fixed(image):
    """Preserve aspect ratio, then pad right/bottom to the APK's fixed shape."""
    height, width = image.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("Empty image")
    scale = min(192 / height, 320 / width)
    resized_height = max(1, min(192, int(height * scale + 0.5)))
    resized_width = max(1, min(320, int(width * scale + 0.5)))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    tensor = F.pad(image_to_tensor(resized), (0, 320 - resized_width, 0, 192 - resized_height))
    metadata = {"original_hw": [height, width], "resized_hw": [resized_height, resized_width],
                "input_shape": [1, 3, 192, 320],
                "scale_xy": [resized_width / width, resized_height / height]}
    return tensor, metadata


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_records(records, offset, limit):
    if offset < 0 or limit < 1 or offset + limit > len(records):
        raise ValueError("Requested range exceeds available records")
    return records[offset:offset + limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/cache/mini_icdar2015.tar.gz")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.limit <= 64:
        parser.error("limit must be between 1 and 64")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output directory must be new or empty")
    if digest(args.archive) != ARCHIVE_SHA256 or digest(args.checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Archive or checkpoint checksum mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    model = load_model(args.checkpoint)
    pack_rows, compare_rows = [], []
    with tarfile.open(args.archive) as archive:
        annotation_bytes = archive.extractfile("mini_icdar2015/textdet_test.json").read()
        annotation_sha = hashlib.sha256(annotation_bytes).hexdigest()
        records = json.loads(annotation_bytes)["data_list"]
        records.sort(key=lambda row: int(Path(row["img_path"]).stem.removeprefix("img_")))
        for row in select_records(records, args.offset, args.limit):
            relative = Path(row["img_path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe image path")
            member = archive.getmember("mini_icdar2015/" + relative.as_posix())
            if not member.isfile() or member.size > 8 * 1024 * 1024:
                raise ValueError("Invalid image archive member")
            image_bytes = archive.extractfile(member).read()
            image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None:
                raise ValueError("Cannot decode image")
            tensor, metadata = prepare_fixed(image)
            with torch.inference_mode():
                probability = model(tensor)[0].numpy()
            if probability.shape != (192, 320):
                raise ValueError("Unexpected DBNet output shape")
            image_id = relative.stem
            input_name, reference_name = image_id + "-input.f32", image_id + "-reference.f32"
            np.asarray(tensor.numpy(), dtype="<f4").tofile(args.output / input_name)
            np.asarray(probability, dtype="<f4").tofile(args.output / reference_name)
            source_hash = hashlib.sha256(image_bytes).hexdigest()
            pack_rows.append({"id": image_id, "name": image_id, "contract": "dbnet-small-v1",
                              "inputs": [input_name], "reference": reference_name,
                              "provenance": {"source": f"mini ICDAR2015 {image_id} SHA256 {source_hash}",
                                             "reference_model": f"MMOCR DBNet checkpoint SHA256 {CHECKPOINT_SHA256}",
                                             "preprocessing": "aspect-preserving fit to 192x320, RGB mean/std, zero-pad right/bottom"}})
            gt = [{"quad": np.asarray(item["polygon"]).reshape(4, 2).tolist(),
                   "ignored": bool(item["ignore"])} for item in row["instances"]]
            compare_rows.append({"id": image_id, "fp32": f"fp32/{image_id}.f32",
                                 "candidate": f"candidate/{image_id}.f32",
                                 "metadata": metadata, "gt": gt,
                                 "source_sha256": source_hash})
    (args.output / "pack-definition.json").write_text(json.dumps({"pack_id": f"mini-icdar-fixed-192x320-{args.offset}-v1",
        "name": "Mini ICDAR paired DBNet evaluation", "fixtures": pack_rows}, indent=2) + "\n")
    (args.output / "labeled-manifest.json").write_text(json.dumps({"cases": compare_rows,
        "archive_sha256": ARCHIVE_SHA256, "annotation_sha256": annotation_sha,
        "checkpoint_sha256": CHECKPOINT_SHA256, "workload": "fit-and-pad 192x320"}, indent=2) + "\n")
    print(f"Prepared {len(compare_rows)} labeled cases in {args.output}")


if __name__ == "__main__":
    main()
