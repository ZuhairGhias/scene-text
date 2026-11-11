"""Export the two ResNet-18 layer3 variants for the ApproxMLIR experiment."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torchvision.models.resnet import BasicBlock

from capture_stage_reference import sha256
from dbnet import load_model


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    dtype: str

    @property
    def mlir_type(self):
        return "tensor<" + "x".join([*(str(d) for d in self.shape), self.dtype]) + ">"


class StageBody:
    def __init__(self, dtype):
        self.dtype = dtype
        self.lines = []

    def emit(self, op, shape, dtype=None):
        value = Tensor(f"%v{len(self.lines)}", tuple(shape), dtype or self.dtype)
        self.lines.append(f"    {value.name} = {op}")
        return value

    def constant(self, tensor):
        # MLIR dense hex literals store the little-endian bytes in row-major order.
        dtype = "<f2" if self.dtype == "f16" else "<f4"
        array = np.ascontiguousarray(tensor.detach().numpy(), dtype=dtype)
        mlir_type = Tensor("", array.shape, self.dtype).mlir_type
        literal = array.tobytes().hex().upper()
        return self.emit(
            f'stablehlo.constant dense<"0x{literal}"> : {mlir_type}', array.shape
        )

    def convert(self, value, dtype):
        target = Tensor("", value.shape, dtype).mlir_type
        return self.emit(
            f"stablehlo.convert {value.name} : ({value.mlir_type}) -> {target}",
            value.shape,
            dtype,
        )

    def barrier(self, value):
        return self.emit(
            f"stablehlo.optimization_barrier {value.name} : {value.mlir_type}",
            value.shape,
            value.dtype,
        )

    def conv_bn(self, value, conv, bn):
        if conv.dilation != (1, 1) or conv.groups != 1 or conv.padding_mode != "zeros":
            raise ValueError("Only the ungrouped layer3 convolutions are supported")
        fused = fuse_conv_bn_eval(conv, bn)
        weight = self.constant(fused.weight)
        bias = self.constant(fused.bias)
        stride_h, stride_w = conv.stride
        pad_h, pad_w = conv.padding
        kernel_h, kernel_w = conv.kernel_size
        batch, _, height, width = value.shape
        shape = (
            batch,
            conv.out_channels,
            (height + 2 * pad_h - kernel_h) // stride_h + 1,
            (width + 2 * pad_w - kernel_w) // stride_w + 1,
        )
        result_type = Tensor("", shape, self.dtype).mlir_type
        conv_result = self.emit(
            f"stablehlo.convolution({value.name}, {weight.name}) "
            "dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], "
            f"window = {{stride = [{stride_h}, {stride_w}], "
            f"pad = [[{pad_h}, {pad_h}], [{pad_w}, {pad_w}]], "
            "lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} "
            "{batch_group_count = 1 : i64, feature_group_count = 1 : i64} "
            f": ({value.mlir_type}, {weight.mlir_type}) -> {result_type}",
            shape,
        )
        bias_broadcast = self.emit(
            f"stablehlo.broadcast_in_dim {bias.name}, dims = [1] "
            f": ({bias.mlir_type}) -> {result_type}",
            shape,
        )
        return self.add(conv_result, bias_broadcast)

    def add(self, left, right):
        if left.mlir_type != right.mlir_type:
            raise ValueError(f"Incompatible layer3 add: {left} and {right}")
        return self.emit(
            f"stablehlo.add {left.name}, {right.name} : {left.mlir_type}", left.shape
        )

    def relu(self, value):
        zero = self.emit(f"stablehlo.constant dense<0.0> : {value.mlir_type}", value.shape)
        return self.emit(
            f"stablehlo.maximum {value.name}, {zero.name} : {value.mlir_type}",
            value.shape,
        )


def stage_function(layer, name, input_shape, output_shape, dtype):
    """Lower just this torchvision stage, with a common FP32 interface."""
    body = StageBody(dtype)
    argument = Tensor("%input", input_shape, "f32")
    value = argument
    if dtype == "f16":
        value = body.barrier(body.convert(value, dtype))

    for block in layer:
        if not isinstance(block, BasicBlock):
            raise ValueError("Expected the ResNet-18 BasicBlock")
        residual = value
        if block.downsample is not None:
            projection, projection_bn = block.downsample
            residual = body.conv_bn(value, projection, projection_bn)
        value = body.relu(body.conv_bn(value, block.conv1, block.bn1))
        value = body.conv_bn(value, block.conv2, block.bn2)
        value = body.relu(body.add(value, residual))

    if dtype == "f16":
        value = body.convert(body.barrier(value), "f32")
    if value.shape != output_shape:
        raise ValueError(f"Stage output shape {value.shape} differs from {output_shape}")
    ops = "\n".join(body.lines)
    return (
        f"  func.func private @{name}({argument.name}: {argument.mlir_type}) "
        f"-> {value.mlir_type} {{\n{ops}\n"
        f"    return {value.name} : {value.mlir_type}\n  }}\n"
    )


def stage_module(original, substitute, input_shape, output_shape, knob=None):
    input_type = Tensor("%input", input_shape, "f32").mlir_type
    output_type = Tensor("%result", output_shape, "f32").mlir_type
    transform = ""
    if knob is not None:
        # The wrapper already contains an explicit call, so this is the input to
        # the transform pass after the usual annotation/wrapper preparation.
        transform = (
            f'    "approx.transform"() <{{knob_val = {knob} : i32, '
            'transform_type = "func_substitute"}> : () -> ()\n'
        )
    return (
        f"module {{\n{original}{substitute}"
        f"  func.func @stage3(%input: {input_type}) -> {output_type} {{\n"
        f"    %result = func.call @__internal_stage3(%input) "
        f": ({input_type}) -> {output_type}\n{transform}"
        f"    return %result : {output_type}\n  }}\n}}\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference = json.loads((args.reference / "reference.json").read_text(encoding="utf-8"))
    if reference["stage"] != "backbone.layer3" or reference["dtype"] != "float32":
        raise ValueError("Expected an FP32 layer3 reference")
    if sha256(args.checkpoint) != reference["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint differs from the one used to capture the reference")

    input_shape = tuple(reference["input_shape"])
    output_shape = tuple(reference["output_shape"])
    layer = load_model(args.checkpoint).backbone.layer3
    original = stage_function(layer, "__internal_stage3", input_shape, output_shape, "f32")
    substitute = stage_function(layer, "approx_stage3_1", input_shape, output_shape, "f16")
    args.output.mkdir(parents=True)
    for name, knob in (("stock", None), ("knob0", 0), ("knob1", 1)):
        module = stage_module(original, substitute, input_shape, output_shape, knob)
        (args.output / f"{name}.mlir").write_text(module, encoding="utf-8")
    print(f"Exported stock and both knob inputs to {args.output}")


if __name__ == "__main__":
    main()
