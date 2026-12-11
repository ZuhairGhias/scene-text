"""Labeled data, official polygon metrics, and fail-closed quality guards."""
import hashlib
import json
from pathlib import Path
import re
import tarfile
import zipfile

import numpy as np
from mmeval import HmeanIoU
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

from reference_assets import ROOT, download, sha256

ARCHIVES = {
    "ch4_test_images.zip": "97e4c1ddcf074ffcc75feff2b63c35dd",
    "Challenge4_Test_Task4_GT.zip": "8bce173b06d164b98c357b0eb96ef430",
}
MINI_URL = "https://download.openmmlab.com/mmocr/data/icdar2015/mini_icdar2015.tar.gz"
MINI_SHA = "00177c12358cf133649005e08f38811ad965efa9ef075ea31aebbb108d632cc9"
THRESHOLDS = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
PUBLISHED = {"precision": 0.8853, "recall": 0.7583, "hmean": 0.8169}


def parse_gt(text):
    instances = []
    for line in text.lstrip("\ufeff").splitlines():
        if not line.strip():
            continue
        fields = line.split(",", 8)
        if len(fields) != 9:
            raise ValueError("ICDAR annotation must contain 8 coordinates and text.")
        points = np.array([float(value) for value in fields[:8]]).reshape(4, 2)
        if not np.isfinite(points).all() or Polygon(points).area <= 0:
            raise ValueError("Invalid ground-truth polygon.")
        instances.append({"quad": points.tolist(), "ignored": fields[8].strip() == "###"})
    return instances


def checked_extract_zip(path, destination, pattern):
    with zipfile.ZipFile(path) as archive:
        entries = [item for item in archive.infolist() if not item.is_dir()]
        names = [item.filename for item in entries]
        if len(entries) != 500 or len(set(names)) != 500:
            raise ValueError("Expected exactly 500 unique archive entries.")
        for item in entries:
            if not re.fullmatch(pattern, item.filename) or item.file_size > 8 * 1024**2:
                raise ValueError(f"Unexpected/oversized archive entry: {item.filename}")
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Archive symlinks are not accepted.")
        destination.mkdir(parents=True, exist_ok=True)
        for item in entries:
            target = destination / item.filename
            data = archive.read(item)
            if target.exists():
                if target.read_bytes() != data:
                    raise ValueError(f"Existing dataset file differs: {target}")
            else:
                target.write_bytes(data)


def prepare_dataset(name, fetch, transport):
    cache = ROOT / "data/cache"
    if name == "icdar2015":
        root = ROOT / "data/icdar2015"
        sources = []
        for filename, digest in ARCHIVES.items():
            path = cache / filename
            url = f"{transport}://rrc.cvc.uab.es/downloads/{filename}"
            if fetch:
                download(url, path)
            if not path.exists():
                raise FileNotFoundError(f"Missing {path}. Use --fetch-data or supply the official ZIPs.")
            if hashlib.md5(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Archive differs from MMOCR's published checksum: {path}")
            sources.append({"url": url, "md5": digest, "sha256": sha256(path)})
            if filename.startswith("ch4"):
                checked_extract_zip(path, root / "images", r"img_\d+\.jpg")
            else:
                checked_extract_zip(path, root / "annotations", r"gt_img_\d+\.txt")
        records = []
        for index in range(1, 501):
            image = root / "images" / f"img_{index}.jpg"
            gt = root / "annotations" / f"gt_img_{index}.txt"
            if not image.is_file() or not gt.is_file():
                raise ValueError(f"Missing image/annotation pair {index}.")
            records.append({"id": f"img_{index}", "image": image,
                            "gt": parse_gt(gt.read_text(encoding="utf-8-sig")),
                            "annotation_sha256": sha256(gt), "image_sha256": sha256(image)})
    else:
        path = cache / "mini_icdar2015.tar.gz"
        if fetch:
            download(MINI_URL, path)
        if not path.exists() or sha256(path) != MINI_SHA:
            raise ValueError("Missing or mismatched official mini archive; use --fetch-data.")
        root = ROOT / "data/mini_icdar2015"
        with tarfile.open(path) as archive:
            # Only extract the test JSON and the test images it names; no extractall.
            json_member = archive.getmember("mini_icdar2015/textdet_test.json")
            annotations = archive.extractfile(json_member).read()
            dataset = json.loads(annotations)
            records = []
            for row in dataset["data_list"]:
                relative = Path(row["img_path"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Unsafe mini image path.")
                image = root / relative
                member = archive.getmember("mini_icdar2015/" + relative.as_posix())
                if not member.isfile() or member.size > 8 * 1024**2:
                    raise ValueError("Unexpected mini image entry.")
                data = archive.extractfile(member).read()
                image.parent.mkdir(parents=True, exist_ok=True)
                if image.exists() and image.read_bytes() != data:
                    raise ValueError("Existing mini image differs.")
                if not image.exists():
                    image.write_bytes(data)
                instances = [{"quad": np.array(item["polygon"]).reshape(-1, 2).tolist(),
                              "ignored": bool(item["ignore"])} for item in row["instances"]]
                records.append({"id": image.stem, "image": image, "gt": instances,
                                "annotation_sha256": hashlib.sha256(annotations).hexdigest(),
                                "image_sha256": sha256(image)})
        records.sort(key=lambda row: int(row["id"].removeprefix("img_")))
        sources = [{"url": MINI_URL, "sha256": MINI_SHA}]
    if len({row["id"] for row in records}) != len(records):
        raise ValueError("Duplicate dataset image identifiers.")
    return records, {"name": name, "available_images": len(records), "sources": sources,
                     "http_note": "HTTP public-data downloads use pinned upstream MD5 plus recorded SHA-256; TLS verification is never disabled."}


def require_evaluable_ground_truth(records):
    count = sum(not item["ignored"] for row in records for item in row["gt"])
    if count == 0:
        raise ValueError("Selected images have no non-ignored text regions; use a larger/different subset.")
    return count


def dataset_fingerprint(records):
    manifest = [{"id": row["id"], "image_sha256": row["image_sha256"],
                 "annotation_sha256": row["annotation_sha256"]} for row in records]
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return digest, manifest


def evaluate_predictions(records, predictions, score_threshold=0.5):
    expected_ids = [row["id"] for row in records]
    if list(predictions) != expected_ids:
        raise ValueError("Prediction IDs/order do not exactly match the evaluation dataset.")
    metric = HmeanIoU(strategy="vanilla", match_iou_thr=0.5, ignore_precision_thr=0.5)
    # Explicit thresholds avoid floating arange endpoint differences across NumPy versions.
    metric.pred_score_thrs = THRESHOLDS.copy()
    for row in records:
        regions = predictions[row["id"]]
        polygons, scores = [], []
        for item in regions:
            quad, score = np.asarray(item["quad"]), float(item["score"])
            if quad.shape != (4, 2) or not np.isfinite(quad).all() or not 0 <= score <= 1:
                raise ValueError("Invalid prediction geometry or confidence.")
            if not Polygon(quad).is_valid or Polygon(quad).area <= 0:
                raise ValueError("Invalid prediction polygon.")
            polygons.append(quad.reshape(-1))
            scores.append(score)
        metric.add([polygons], [scores],
                   [[np.asarray(item["quad"]).reshape(-1) for item in row["gt"]]],
                   [[item["ignored"] for item in row["gt"]]])
    raw = metric.compute()
    per_threshold = {f"{float(key):.1f}": dict(value)
                     for key, value in raw.items() if key != "best"}
    selected = f"{score_threshold:.1f}"
    if selected not in per_threshold:
        raise ValueError("Operating threshold must be one of 0.3, 0.4, ..., 0.8.")
    best_threshold = max(per_threshold, key=lambda key: per_threshold[key]["hmean"])
    return {"fixed_threshold": score_threshold, "fixed": per_threshold[selected],
            "best_threshold": float(best_threshold), "best": per_threshold[best_threshold],
            "per_threshold": per_threshold}


def quality_guard(reference, candidate, max_f1_drop=0.0,
                  max_precision_drop=0.0, max_recall_drop=0.0):
    budgets = {"hmean": max_f1_drop, "precision": max_precision_drop,
               "recall": max_recall_drop}
    failures, drops = [], {}
    for name, budget in budgets.items():
        old, new = float(reference[name]), float(candidate[name])
        if not np.isfinite([old, new, budget]).all() or not 0 <= old <= 1 or not 0 <= new <= 1 or budget < 0:
            raise ValueError("Invalid quality scores/budgets.")
        drop = old - new
        drops[name] = drop
        if drop > budget + 1e-12:
            failures.append(f"{name} dropped by {drop:.6f}; allowed {budget:.6f}")
    return {"status": "FAIL" if failures else "PASS", "drops": drops, "failures": failures}


def compare_boxes(first, second):
    if len(first) != len(second):
        return {"status": "FAIL", "count_difference": len(second) - len(first),
                "minimum_iou": None}
    if not first:
        return {"status": "PASS", "count_difference": 0, "minimum_iou": None}
    ious = np.empty((len(first), len(second)))
    for i, a in enumerate(first):
        p = Polygon(a["quad"])
        for j, b in enumerate(second):
            q = Polygon(b["quad"])
            ious[i, j] = p.intersection(q).area / p.union(q).area
    rows, cols = linear_sum_assignment(-ious)
    minimum = float(ious[rows, cols].min())
    return {"status": "PASS" if minimum >= 0.99 else "FAIL",
            "count_difference": 0, "minimum_iou": minimum}
