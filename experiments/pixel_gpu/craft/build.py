"""Export pretrained CRAFT with FP32 or selected mixed convolutions and compile for Vulkan."""
import argparse
import hashlib
import io
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legalize_grid import grids_in_vm, remap
from inputs import prepare_image

SELECTED = {
    "basenet.slice1.3", "basenet.slice1.7", "basenet.slice1.10",
    "basenet.slice2.17", "basenet.slice3.20", "basenet.slice3.27", "basenet.slice4.30",
}
WEIGHT_SHA256 = "8dc6a1c703a89ed56308ef742d26ebd45c656248cbbbda6e7fe60e569f873e65"


def export(model, selected, image, destination):
    names = {layer: name for name, layer in model.named_modules()}
    assert selected <= set(names.values())

    def array(tensor):
        return jnp.asarray(tensor.detach().numpy())

    def sequential(x, layers):
        for layer in layers:
            if isinstance(layer, nn.Conv2d):
                weight = array(layer.weight)
                if names[layer] in selected:
                    x, weight = x.astype(jnp.float16), weight.astype(jnp.float16)
                x = lax.conv_general_dilated(
                    x, weight, layer.stride, [(p, p) for p in layer.padding],
                    rhs_dilation=layer.dilation, dimension_numbers=("NCHW", "OIHW", "NCHW"),
                    preferred_element_type=jnp.float32,
                )
                if layer.bias is not None:
                    x = x + array(layer.bias)[None, :, None, None]
            elif isinstance(layer, nn.BatchNorm2d):
                scale = array(layer.weight) * lax.rsqrt(array(layer.running_var) + layer.eps)
                bias = array(layer.bias) - array(layer.running_mean) * scale
                x = x * scale[None, :, None, None] + bias[None, :, None, None]
            elif isinstance(layer, nn.ReLU):
                x = jax.nn.relu(x)
            elif isinstance(layer, nn.MaxPool2d):
                k, s, p = layer.kernel_size, layer.stride, layer.padding
                x = lax.reduce_window(x, -jnp.inf, lax.max, (1, 1, k, k), (1, 1, s, s),
                                      ((0, 0), (0, 0), (p, p), (p, p)))
            else:
                raise TypeError(type(layer))
        return x

    def forward(x):
        skips = []
        backbone = model.basenet
        for block in (backbone.slice1, backbone.slice2, backbone.slice3, backbone.slice4, backbone.slice5):
            x = sequential(x, block)
            # EasyOCR's next block applies an in-place ReLU to the first three saved tensors.
            skips.append(jax.nn.relu(x) if len(skips) < 3 else x)
        for i, block in enumerate((model.upconv1, model.upconv2, model.upconv3, model.upconv4)):
            skip = skips[-2-i]
            if i:
                x = jax.image.resize(x, (*x.shape[:2], *skip.shape[2:]), "linear", antialias=False)
            x = sequential(jnp.concatenate((x, skip), axis=1), block.conv)
        return sequential(x, model.conv_cls).transpose(0, 2, 3, 1)

    graph = jax.jit(forward).lower(jax.ShapeDtypeStruct(image.shape, jnp.float32))
    destination.write_text(str(graph.compiler_ir("stablehlo")))


def compile_model(source, model, compiler):
    flags = ["--iree-hal-target-backends=vulkan-spirv", "--iree-global-opt-use-im2col-for-convs"]
    with TemporaryDirectory(dir=model.parent) as temp:
        path = Path(temp)
        global_ir, target = path / "global.mlir", path / "target.mlir"
        subprocess.run([compiler, *flags, source, "--compile-to=global-optimization", "-o", global_ir], check=True)
        ir = global_ir.read_text()
        old = "compute = fp32|int32, storage = b32,"
        assert ir.count(old) == 1
        global_ir.write_text(ir.replace(old, "compute = fp16|fp32|int32, storage = b16|b32,"))
        subprocess.run([compiler, *flags, global_ir, "--compile-from=global-optimization",
                        "--compile-to=executable-targets", "-o", target], check=True)
        ir, _ = remap(target.read_text())
        target.write_text(ir)
        subprocess.run([compiler, *flags, target, "--compile-from=executable-targets", "-o", model], check=True)
        dump = path / "module.dis"
        with dump.open("w") as stream:
            subprocess.run([Path(compiler).with_name("iree-dump-module"), "--output=disassembly", model],
                           stdout=stream, check=True)
        for launch in grids_in_vm(dump):
            assert max(launch["grid"]) <= 65535
            assert max(launch["binding_sizes"]) <= 128 * 1024**2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--easyocr", type=Path, required=True, help="EasyOCR source checkout")
    parser.add_argument("--weights", type=Path, required=True, help="craft_mlt_25k.zip")
    parser.add_argument("--image", type=Path, required=True, help="ICDAR img_1.jpg")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compiler", default="iree-compile")
    args = parser.parse_args()
    # Load only the detector modules; EasyOCR's reader imports unrelated OCR dependencies.
    import types
    package = types.ModuleType("easyocr")
    package.__path__ = [str(args.easyocr.resolve() / "easyocr")]
    sys.modules["easyocr"] = package
    from easyocr.craft import CRAFT

    assert hashlib.sha256(args.weights.read_bytes()).hexdigest() == WEIGHT_SHA256
    torch.set_num_threads(3)
    with zipfile.ZipFile(args.weights) as archive:
        weights = torch.load(io.BytesIO(archive.read(archive.namelist()[0])), map_location="cpu", weights_only=True)
    model = CRAFT().eval()
    model.load_state_dict({name.removeprefix("module."): value for name, value in weights.items()})
    args.out.mkdir(parents=True, exist_ok=True)
    image, _ = prepare_image(args.image)
    image.tofile(args.out / "input.f32")
    for variant, selected in [("baseline", set()), ("mixed", SELECTED)]:
        source = args.out / (variant + ".mlir")
        export(model, selected, image, source)
        compile_model(source, args.out / (variant + ".vmfb"), args.compiler)
        with torch.inference_mode():
            for name, layer in model.named_modules():
                if name in selected:
                    layer.weight.copy_(layer.weight.half().float())
                    layer.register_forward_pre_hook(lambda module, args: (args[0].half().float(),))
            result = model(torch.from_numpy(image))[0].numpy()
            result.tofile(args.out / (variant + "-reference.f32"))


if __name__ == "__main__":
    main()
