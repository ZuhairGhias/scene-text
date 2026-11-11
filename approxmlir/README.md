# ApproxMLIR track (tasks S1 and S2)

This folder holds the compiler-side work: building ApproxMLIR, a JAX version of
our pretrained DBNet, and two experiments that run backbone stages in FP16.

## Why a JAX model

ApproxMLIR's ML path takes JAX programs exported as StableHLO. The ONNX import
used elsewhere in this repository does not fit it for two reasons:

- `iree-import-onnx` produces the `torch` MLIR dialect, which `approx-opt` does
  not register, so it cannot read the file.
- The import is one flat function. ApproxMLIR's function substitution works by
  redirecting a call, so the block to approximate must be its own function.

`dbnet_jax.py` therefore repeats `scripts/dbnet.py` in JAX, with the same layers
and the same weight names, and loads the same pretrained weights.
`check_jax_port.py` compares the two models on one image.

## Files

| File | Purpose |
| --- | --- |
| `build_approxmlir.sh` | Builds `approx-opt` from source, with three fixes the upstream repository needs |
| `dbnet_jax.py` | DBNet (ResNet-18, FPNC, DB head) in JAX |
| `convert_weights.py` | Saves the PyTorch checkpoint's weights as `.npz` for JAX |
| `check_jax_port.py` | Checks JAX output against PyTorch on `img_5` and saves the prepared input |
| `iree_utils.py` | Shared helpers: export to StableHLO, compile with IREE, time, compare |
| `run_precision.py` | Plain IREE: speed and output change for FP16 backbone stages |
| `run_knob.py` | ApproxMLIR: swaps one stage for its FP16 version with function substitution |
| `requirements.txt` | Python packages for these scripts |

## Tool versions

| Tool | Version |
| --- | --- |
| ApproxMLIR | commit `2bb01c4` (April 23, 2026) |
| LLVM / MLIR | commit `5e14916fa6ab`, the one ApproxMLIR's StableHLO asks for |
| StableHLO | commit `0dc0fd71ccb5`, pinned by ApproxMLIR |
| IREE compiler and runtime | 3.13.0 |
| JAX | 0.12.0.1 |
| Python | 3.12 |

IREE version matters for the JAX path. Compiling a JAX convolution for the CPU
gave these results:

| IREE | JAX convolution | FP16 stage next to FP32 convolution | CUDA target `sm_89` |
| --- | --- | --- | --- |
| 3.9.0 | compiles | compile error unless an `optimization_barrier` follows each cast | rejected |
| 3.10.0, 3.11.0 | compile error (`linalg.conv_2d_nhwc_hwcf` attribute constraint) | not reached | rejected |
| 3.12.0 | compiles | compiles | accepted |
| 3.13.0 | compiles | compiles | accepted |

The repository currently pins IREE 3.11.0, which cannot compile the JAX model.
`scripts/smoke_test.py` passes on 3.13.0. `sm_90` (Hopper) is rejected by every
version tested, so the GH200 uses `sm_80`.

## How to run

Tested layout: one Python 3.12 virtual environment, commands run from the
repository root.

```bash
python -m venv .venv-approxmlir && source .venv-approxmlir/bin/activate
pip install -r approxmlir/requirements.txt

sh setup_assets.sh                                # checkpoint and ICDAR2015 images
python approxmlir/convert_weights.py              # writes models/dbnet_resnet18_weights.npz
python approxmlir/check_jax_port.py               # must print PASS
python approxmlir/run_precision.py --device cuda  # add --all for all 16 choices
```

For the ApproxMLIR experiment, build the tool once and point the runtime at it:

```bash
bash approxmlir/build_approxmlir.sh               # run it where the build should live
pip install -e <build folder>/approxMLIR/runtime
export APPROX_OPT_ML=<build folder>/approxMLIR/build/bin/approx-opt
python approxmlir/run_knob.py --stage 3 --device cuda
```

Use `--device cpu` on a machine without an NVIDIA GPU, and `--cuda-target sm_89`
on an RTX 40-series card. `run_knob.py --no-approx-opt` redirects the call by
hand; it only checks the rest of the script on a machine without `approx-opt`.

## Status

- [x] `approx-opt` builds on a DeltaAI GH200 node (LLVM and MLIR in about 5.5
  minutes on 72 cores) and lists the ApproxMLIR passes.
- [x] JAX model matches the PyTorch model on random weights stored in the
  checkpoint's format: largest probability difference 1.3e-06 on a 736x1312
  input, in JAX and after compiling with IREE 3.13.0 for the CPU.
- [ ] JAX model matches PyTorch with the pretrained checkpoint on `img_5`.
- [x] `run_precision.py` runs all 16 stage choices on the CPU.
- [ ] `run_precision.py` GPU numbers with the pretrained weights.
- [x] `run_knob.py --no-approx-opt` runs for stages 1 and 3 on the CPU.
- [ ] `run_knob.py` with the real `approx-opt` on the GH200.

## Limits of these experiments

- "Max diff" and "pixels changed" compare one image's probability map against
  the FP32 output. They show how much FP16 changes the output, not detection
  accuracy. Precision, recall and F1 need the shared ICDAR2015 evaluator (Z3).
- Each FP16 stage keeps FP32 inputs and outputs, so the casts at its borders
  are part of the measured time. This is the same boundary ApproxMLIR's
  function substitution uses.
- The knobs are static: the choice is fixed at compile time. ApproxMLIR's
  runtime decision trees need an integer state input, which DBNet does not have.
- ApproxMLIR's bundled tests and examples are out of date (they miss the
  required `state_function` attribute), so inputs are generated with its
  Python runtime instead.
- `run_knob.py` uses `_extract_and_rename_func`, a private helper of
  `approx_runtime`. The helper copies only the top-level function of an export,
  so the FP16 stage must not create helper functions (this is why `dbnet_jax.py`
  uses `jnp.maximum` instead of `jax.nn.relu`).

AI assistance (Claude) was used to write and test this code. Srijan reviewed
it and is responsible for the results reported from it.
