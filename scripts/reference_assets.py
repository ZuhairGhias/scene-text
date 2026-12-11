"""Pinned assets and verified model metadata used by the original benchmark suite."""
import hashlib
from pathlib import Path
import urllib.request

import torch

from dbnet import DBNet
from preprocess import MEAN, STD, prepare_image
from postprocess import extract_boxes

ROOT = Path(__file__).resolve().parents[1]
MODEL_URL = (
    "https://download.openmmlab.com/mmocr/textdet/dbnet/"
    "dbnet_resnet18_fpnc_1200e_icdar2015/"
    "dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth"
)
MODEL_HASH = "7c0e94f2f52e014fa423f489e059640e10f765f3c34f38b80454d7b850174cfb"
MODEL_PATH = ROOT / "models" / Path(MODEL_URL).name
IMAGE_URL = (
    "https://raw.githubusercontent.com/open-mmlab/mmocr/v1.0.1/"
    "demo/demo_text_det.jpg"
)
IMAGE_BLOB_SHA = "320e8d424847c5121b99927c7068201946e118e0"
IMAGE_PATH = ROOT / "data" / "demo_text_det.jpg"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, path):
    """Explicit asset setup; existing assets are never overwritten."""
    path = Path(path)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    print(f"Downloading {path.name}", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            with partial.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
        partial.rename(path)
    finally:
        partial.unlink(missing_ok=True)


def fetch_assets():
    download(MODEL_URL, MODEL_PATH)
    check_checkpoint(MODEL_PATH)
    download(IMAGE_URL, IMAGE_PATH)
    content = IMAGE_PATH.read_bytes()
    blob_hash = hashlib.sha1(
        f"blob {len(content)}".encode() + b"\0" + content
    ).hexdigest()
    if blob_hash != IMAGE_BLOB_SHA:
        raise ValueError("Demo image differs from the pinned upstream Git blob.")
    return MODEL_PATH, IMAGE_PATH


def check_checkpoint(path):
    digest = sha256(path)
    if digest != MODEL_HASH:
        raise ValueError(f"Checkpoint hash mismatch: {digest}")
    return digest


def load_model(path=MODEL_PATH):
    check_checkpoint(path)
    # The exact-hash-verified upstream checkpoint contains mmengine log metadata.
    # This loader accepts only the pinned official artifact, never arbitrary weights.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"].copy()
    for name, expected in (("mean", MEAN), ("std", STD)):
        actual = state.pop("data_preprocessor." + name).flatten()
        torch.testing.assert_close(actual, torch.from_numpy(expected), rtol=0, atol=0)
    # The upstream head computes this branch only in loss/both (training) modes.
    ignored = {key for key in state if key.startswith("det_head.threshold.")}
    inference_state = {key: value for key, value in state.items() if key not in ignored}
    model = DBNet()
    model.load_state_dict(inference_state, strict=True)
    model.eval()
    return model, {
        "checkpoint_sha256": sha256(path),
        "loaded_tensors": len(inference_state),
        "excluded_training_branch_tensors": len(ignored),
    }
