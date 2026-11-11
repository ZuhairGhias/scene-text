"""JAX version of the pretrained DBNet in scripts/dbnet.py.

ApproxMLIR takes JAX (StableHLO) models, so this file repeats the PyTorch
model with the same layers, the same layout (batch, channels, height, width)
and the same weight names. `weights` is a dict of NumPy arrays made by
convert_weights.py; its keys are the PyTorch names, such as
"backbone.layer1.0.conv1.weight".

Every function runs in the dtype of its input. Passing a float16 tensor to a
block runs that block in FP16, which is how the experiments lower precision.
"""

import jax.numpy as jnp
import numpy as np
from jax import lax

BN_EPS = 1e-5  # PyTorch BatchNorm2d default


def load_weights(path):
    """Read the .npz file written by convert_weights.py into a dict."""
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def conv(x, weight, stride=1, padding=0):
    """2D convolution without bias, like nn.Conv2d(bias=False)."""
    return lax.conv_general_dilated(
        x,
        jnp.asarray(weight, x.dtype),
        window_strides=(stride, stride),
        padding=[(padding, padding), (padding, padding)],
    )


def batchnorm(x, weights, name):
    """Inference-time BatchNorm2d: a fixed scale and shift per channel."""
    scale = weights[f"{name}.weight"] / np.sqrt(weights[f"{name}.running_var"] + BN_EPS)
    shift = weights[f"{name}.bias"] - weights[f"{name}.running_mean"] * scale
    scale = jnp.asarray(scale.reshape(1, -1, 1, 1), x.dtype)
    shift = jnp.asarray(shift.reshape(1, -1, 1, 1), x.dtype)
    return x * scale + shift


def relu(x):
    # jnp.maximum instead of jax.nn.relu: jax.nn.relu is exported as a separate
    # helper function, which ApproxMLIR's export code does not copy.
    return jnp.maximum(x, jnp.zeros((), x.dtype))


def upsample(x, factor):
    """Nearest-neighbor upsampling by a whole-number factor."""
    if factor == 1:
        return x
    return jnp.repeat(jnp.repeat(x, factor, axis=2), factor, axis=3)


def conv_transpose_2x(x, weights, name):
    """nn.ConvTranspose2d(kernel_size=2, stride=2) with bias.

    Written as a normal convolution over an input with zeros inserted between
    pixels (lhs_dilation). PyTorch stores this weight as (in, out, kh, kw), so
    swap the first two axes and flip the kernel to get the same result.
    """
    weight = weights[f"{name}.weight"].transpose(1, 0, 2, 3)[:, :, ::-1, ::-1]
    bias = weights[f"{name}.bias"].reshape(1, -1, 1, 1)
    out = lax.conv_general_dilated(
        x,
        jnp.asarray(weight, x.dtype),
        window_strides=(1, 1),
        padding=[(1, 1), (1, 1)],
        lhs_dilation=(2, 2),
    )
    return out + jnp.asarray(bias, x.dtype)


def stem(x, weights):
    """First layers of ResNet-18: 7x7 conv, BatchNorm, ReLU, 3x3 max pool."""
    x = conv(x, weights["backbone.conv1.weight"], stride=2, padding=3)
    x = relu(batchnorm(x, weights, "backbone.bn1"))
    return lax.reduce_window(
        x,
        -jnp.inf,
        lax.max,
        window_dimensions=(1, 1, 3, 3),
        window_strides=(1, 1, 2, 2),
        padding=[(0, 0), (0, 0), (1, 1), (1, 1)],
    )


def basic_block(x, weights, name, stride):
    """One ResNet basic block: two 3x3 convs plus a skip connection."""
    out = conv(x, weights[f"{name}.conv1.weight"], stride=stride, padding=1)
    out = relu(batchnorm(out, weights, f"{name}.bn1"))
    out = conv(out, weights[f"{name}.conv2.weight"], padding=1)
    out = batchnorm(out, weights, f"{name}.bn2")

    # The first block of stages 2-4 halves the size, so the skip path needs a
    # 1x1 conv to match shapes.
    if f"{name}.downsample.0.weight" in weights:
        x = conv(x, weights[f"{name}.downsample.0.weight"], stride=stride)
        x = batchnorm(x, weights, f"{name}.downsample.1")
    return relu(out + x)


def stage(x, weights, number):
    """Backbone stage 1-4 (backbone.layer1 ... backbone.layer4 in PyTorch)."""
    name = f"backbone.layer{number}"
    first_stride = 1 if number == 1 else 2
    x = basic_block(x, weights, f"{name}.0", first_stride)
    return basic_block(x, weights, f"{name}.1", 1)


def neck(features, weights):
    """FPNC neck: merge the four stage outputs into one 256-channel map."""
    laterals = [
        conv(feature, weights[f"neck.lateral_convs.{i}.conv.weight"])
        for i, feature in enumerate(features)
    ]

    # Add each coarser map into the next finer one. Each stage halves the
    # size, so the coarser map is upsampled by 2.
    for i in range(3, 0, -1):
        laterals[i - 1] = laterals[i - 1] + upsample(laterals[i], 2)

    outputs = [
        conv(lateral, weights[f"neck.smooth_convs.{i}.conv.weight"], padding=1)
        for i, lateral in enumerate(laterals)
    ]

    # Bring all four maps to the finest size and join their channels.
    outputs = [upsample(output, 2**i) for i, output in enumerate(outputs)]
    return jnp.concatenate(outputs, axis=1)


def head(x, weights):
    """DB head: turn neck features into a text probability map."""
    name = "det_head.binarize"
    x = conv(x, weights[f"{name}.0.weight"], padding=1)
    x = relu(batchnorm(x, weights, f"{name}.1"))
    x = conv_transpose_2x(x, weights, f"{name}.3")
    x = relu(batchnorm(x, weights, f"{name}.4"))
    x = conv_transpose_2x(x, weights, f"{name}.6")
    return jnp.squeeze(1 / (1 + jnp.exp(-x)), axis=1)


def dbnet(image, weights, run_stage=stage):
    """Full detector.

    Args:
        image: float32 array (batch, 3, height, width), prepared by
            scripts/preprocess.py (height and width are multiples of 32).
        weights: dict from load_weights.
        run_stage: function (x, weights, number) used for the four backbone
            stages. The experiments replace it to run a stage in FP16 or to
            route a stage through an ApproxMLIR knob.

    Returns:
        float32 probabilities shaped (batch, height, width).
    """
    x = stem(image, weights)
    features = []
    for number in (1, 2, 3, 4):
        x = run_stage(x, weights, number)
        features.append(x)
    return head(neck(features, weights), weights)
