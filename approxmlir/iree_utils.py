"""Small helpers shared by the experiment scripts: export, compile, time."""

from time import perf_counter

import iree.compiler
import iree.runtime
import jax
import jax.numpy as jnp
import numpy as np

from dbnet_jax import stage

MASK_THRESHOLD = 0.3  # same pixel cutoff as scripts/postprocess.py

# iree-compile flags and the matching runtime driver for each device.
DEVICES = {
    "cpu": (
        [
            "--iree-hal-target-device=local",
            "--iree-hal-local-target-device-backends=llvm-cpu",
            "--iree-llvmcpu-target-cpu=host",
        ],
        "local-task",
    ),
    "cuda": (["--iree-hal-target-device=cuda"], "cuda"),
}


def fp16_stage(x, weights, number):
    """Run one backbone stage in FP16. Input and output stay FP32."""
    x = stage(x.astype(jnp.float16), weights, number)
    return x.astype(jnp.float32)


def export_mlir(function, example_input):
    """Export a JAX function to StableHLO MLIR text for a fixed input shape."""
    shape = jax.ShapeDtypeStruct(example_input.shape, example_input.dtype)
    return str(jax.export.export(jax.jit(function))(shape).mlir_module())


def compile_and_load(mlir, device, cuda_target="sm_80"):
    """Compile StableHLO text with IREE and return its "main" function."""
    flags, driver = DEVICES[device]
    if device == "cuda":
        flags = flags + [f"--iree-cuda-target={cuda_target}"]

    compiled = iree.compiler.compile_str(mlir, input_type="stablehlo", extra_args=flags)

    context = iree.runtime.SystemContext(config=iree.runtime.Config(driver))
    context.add_vm_module(iree.runtime.VmModule.copy_buffer(context.instance, compiled))
    module = list(context.modules.values())[-1]
    return module["main"]


def time_function(run, x, warmups=3, repeats=10):
    """Return the output and the median latency in milliseconds.

    The time includes copying the result back to NumPy, which also waits for
    the GPU to finish.
    """
    for _ in range(warmups):
        output = np.asarray(run(x))

    samples = []
    for _ in range(repeats):
        start = perf_counter()
        output = np.asarray(run(x))
        samples.append((perf_counter() - start) * 1000)
    return output, float(np.median(samples))


def compare(output, reference):
    """Compare a probability map with the FP32 reference.

    Returns the largest probability difference and the percentage of pixels
    whose text / not-text label changed.
    """
    difference = float(np.abs(output - reference).max())
    changed = (output > MASK_THRESHOLD) != (reference > MASK_THRESHOLD)
    return difference, float(changed.mean() * 100)
