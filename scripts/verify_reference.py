"""Check the adapter against pinned upstream inference classes and postprocessing.

Run with: uv run --locked --group validation python scripts/verify_reference.py
Only upstream class/function definitions are loaded. Registry/loss/data-container
wrappers are supplied locally; the original inference computations remain intact.
This checks the adapter, not reproduction of the published dataset-level score.
"""

import ast
import json
from types import SimpleNamespace
import typing
import warnings

import cv2
import mmcv
from mmcv.cnn import ConvModule, build_conv_layer, build_norm_layer, build_plugin_layer
from mmengine.model import BaseModule, ModuleList, Sequential
from mmengine.registry import Registry
from mmengine.structures import InstanceData
import numpy as np
import pyclipper
from shapely.geometry import Polygon
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils import checkpoint as cp

from reference_assets import (
    IMAGE_PATH, MEAN, MODEL_PATH, ROOT, STD, download, extract_boxes,
    load_model, prepare_image, sha256,
)

SOURCES = {
    "res_layer.py": ("https://raw.githubusercontent.com/open-mmlab/mmdetection/v3.1.0/mmdet/models/layers/res_layer.py", "e41317c7a56b3dd10409d2801aa34532b39457152124e9c0e981398f8e80040a"),
    "resnet.py": ("https://raw.githubusercontent.com/open-mmlab/mmdetection/v3.1.0/mmdet/models/backbones/resnet.py", "9478b11db179a7c96c0dffb9ec0b9c345fc8f419ba874c9cf70e044c81d5a8fe"),
    "fpn_cat.py": ("https://raw.githubusercontent.com/open-mmlab/mmocr/v1.0.1/mmocr/models/textdet/necks/fpn_cat.py", "493d4369e4ca42eafba42c8d671782aba3cdfc8fd5aa04a921b599ca5459c3fe"),
    "db_head.py": ("https://raw.githubusercontent.com/open-mmlab/mmocr/v1.0.1/mmocr/models/textdet/heads/db_head.py", "eb4706acb249ca9592e1157dfc616fc283ad181e7fb5307fae27a09f73bd342a"),
    "db_postprocessor.py": ("https://raw.githubusercontent.com/open-mmlab/mmocr/v1.0.1/mmocr/models/textdet/postprocessors/db_postprocessor.py", "9bfff8aaaca103dd08d7565f2b7a5410ab20a6427fe1f0baad5a5d04d207c8b8"),
    "polygon_utils.py": ("https://raw.githubusercontent.com/open-mmlab/mmocr/v1.0.1/mmocr/utils/polygon_utils.py", "88bea8348a3ebbe0be5b8c42dae2a19aa939d7afa58c6c18853170e843112e3d"),
}


class InferenceHeadBase(BaseModule):
    def __init__(self, module_loss=None, postprocessor=None, init_cfg=None):
        super().__init__(init_cfg=init_cfg)


class PostprocessorBase:
    def __init__(self, text_repr_type="quad", rescale_fields=None, **kwargs):
        self.text_repr_type = text_repr_type


def original_definitions(filename, names, namespace):
    url, digest = SOURCES[filename]
    path = ROOT / ".tools" / "reference_sources" / filename
    download(url, path)
    if sha256(path) != digest:
        raise ValueError(f"Upstream source checksum mismatch: {filename}")
    parsed = ast.parse(path.read_text())
    definitions = [
        node for node in parsed.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    ]
    if {node.name for node in definitions} != set(names):
        raise ValueError(f"Missing reference definitions: {filename}")
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"),
         namespace)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    model, weight_info = load_model()
    namespace = dict(vars(typing))
    namespace.update({
        "__name__": "pinned_upstream_reference",
        "torch": torch, "nn": nn, "F": F, "cp": cp, "warnings": warnings,
        "np": np, "cv2": cv2, "pyclipper": pyclipper, "Polygon": Polygon,
        "Tensor": torch.Tensor, "_BatchNorm": nn.modules.batchnorm._BatchNorm,
        "BaseModule": BaseModule, "ModuleList": ModuleList, "Sequential": Sequential,
        "ConvModule": ConvModule, "build_conv_layer": build_conv_layer,
        "build_norm_layer": build_norm_layer, "build_plugin_layer": build_plugin_layer,
        "MODELS": Registry("reference_inference", scope="reference"),
        "BaseTextDetHead": InferenceHeadBase,
        "BaseTextDetPostProcessor": PostprocessorBase,
        "TextDetDataSample": SimpleNamespace, "DetSampleList": list,
        "InstanceData": InstanceData, "ArrayLike": typing.Any,
        "ConfigType": dict, "OptConfigType": typing.Optional[dict],
    })
    original_definitions("res_layer.py", ["ResLayer"], namespace)
    original_definitions("resnet.py", ["BasicBlock", "Bottleneck", "ResNet"], namespace)
    original_definitions("fpn_cat.py", ["FPNC", "ScaleChannelSpatialAttention"], namespace)
    original_definitions("db_head.py", ["DBHead"], namespace)
    original_definitions("polygon_utils.py", ["offset_polygon"], namespace)
    original_definitions("db_postprocessor.py", ["DBPostprocessor"], namespace)

    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)["state_dict"]
    reference_backbone = namespace["ResNet"](
        depth=18, out_indices=(0, 1, 2, 3), style="caffe", norm_eval=False
    )
    reference_backbone.eval()
    reference_neck = namespace["FPNC"](
        in_channels=[64, 128, 256, 512], lateral_channels=256
    ).eval()
    reference_head = namespace["DBHead"](in_channels=256).eval()
    for prefix, module in (("backbone", reference_backbone), ("neck", reference_neck),
                           ("det_head", reference_head)):
        module.load_state_dict({
            key.removeprefix(prefix + "."): value
            for key, value in state.items() if key.startswith(prefix + ".")
        }, strict=True)

    bgr = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    tensor, meta = prepare_image(bgr)
    resized = mmcv.imrescale(bgr, (1333, 736))
    expected = torch.from_numpy(
        np.ascontiguousarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))
    ).unsqueeze(0).float()
    expected = (expected - torch.from_numpy(MEAN).reshape(1, 3, 1, 1))
    expected = expected / torch.from_numpy(STD).reshape(1, 3, 1, 1)
    expected = F.pad(expected, (0, tensor.shape[3] - expected.shape[3],
                                0, tensor.shape[2] - expected.shape[2]))
    torch.testing.assert_close(tensor, expected, rtol=0, atol=0)

    generator = torch.Generator().manual_seed(0)
    inputs = [torch.randn(1, 3, 64, 96, generator=generator),
              torch.randn(1, 3, 96, 64, generator=generator), tensor]
    checks = []
    for x in inputs:
        actual = model(x)
        original = reference_head(reference_neck(reference_backbone(x)), mode="predict")
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
        checks.append({"input_shape": list(x.shape),
                       "max_absolute_difference": (actual - original).abs().max().item()})

    reference_postprocessor = namespace["DBPostprocessor"](text_repr_type="quad")
    reference_sample = reference_postprocessor.get_text_instances(
        original[0], SimpleNamespace()
    )
    actual_boxes, _ = extract_boxes(actual[0].numpy(), meta)
    expected_boxes = [
        np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        / np.asarray(meta["scale_xy"], dtype=np.float32)
        for poly in reference_sample.pred_instances.polygons
    ]
    if len(actual_boxes) != len(expected_boxes):
        raise AssertionError("Reference and adapter region counts differ.")
    for actual_box, expected_box, expected_score in zip(
        actual_boxes, expected_boxes, reference_sample.pred_instances.scores
    ):
        np.testing.assert_allclose(actual_box["quad"], expected_box, rtol=0, atol=1e-5)
        np.testing.assert_allclose(actual_box["score"], expected_score.item(), atol=1e-7)

    report = {
        "status": "PASS", **weight_info,
        "method": "Original pinned inference class definitions with framework metadata/loss wrappers omitted.",
        "preprocessing": "Exact match to upstream resize and normalization configuration.",
        "tensor_checks": checks, "matching_regions": len(actual_boxes),
        "scope": "Selected inference computations; not a full MMOCR dataset evaluation.",
        "source_hashes": {name: digest for name, (_, digest) in SOURCES.items()},
    }
    output = ROOT / "results" / "reference_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: upstream probability maps match exactly on {len(inputs)} inputs; "
          f"{len(actual_boxes)} matching regions.")
    print(output)


if __name__ == "__main__":
    main()
