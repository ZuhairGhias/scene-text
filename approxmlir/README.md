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
| `build_approxmlir.sh` | Builds `approx-opt` from source, with three fixes the upstream repository needs, and applies our `precision_reduce` patch |
| `patches/precision_reduce.patch` | S4: new ApproxMLIR transform that generates the FP16 version of a knob function, plus a lit test |
| `dbnet_jax.py` | DBNet (ResNet-18, FPNC, DB head) in JAX |
| `convert_weights.py` | Saves the PyTorch checkpoint's weights as `.npz` for JAX |
| `check_jax_port.py` | Checks JAX output against PyTorch on `img_5` and saves the prepared input |
| `iree_utils.py` | Shared helpers: export to StableHLO, compile with IREE, time, compare |
| `run_precision.py` | Plain IREE: speed and output change for FP16 backbone stages |
| `run_knob.py` | ApproxMLIR: swaps one stage for its FP16 version with function substitution |
| `profile_dispatches.py` | Times every compiled IREE kernel in the FP32 and FP16 versions (S3) |
| `T2_DECISION.md` | Provisional target and design for the FP16 approximation (T2) |
| `run_stacked.py` | ApproxMLIR: `precision_reduce` knobs on all four stages at once, one configuration per run |
| `run_precision_reduce.py` | ApproxMLIR: lets `precision_reduce` generate the FP16 stage, compared with the hand-written one |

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

The project now pins IREE 3.13.0 in pyproject.toml (it previously pinned 3.11.0, which cannot compile the JAX model).
`scripts/smoke_test.py` passes on 3.13.0. `sm_90` (Hopper) is rejected by every
version tested, so the GH200 uses `sm_80`.

## How to run

Commands run from the repository root, in the project's uv environment
(`pyproject.toml` / `uv.lock`, which pin IREE 3.13.0 and JAX for the whole
project).

```bash
uv sync --locked
sh setup_assets.sh                                         # checkpoint and ICDAR2015 images (needs unzip)
uv run --locked python approxmlir/convert_weights.py       # writes models/dbnet_resnet18_weights.npz
uv run --locked python approxmlir/check_jax_port.py        # must print PASS
uv run --locked python approxmlir/run_precision.py --device cuda   # add --all for all 16 choices
```

For the ApproxMLIR experiment, build the tool once and point the runtime at it:

```bash
bash approxmlir/build_approxmlir.sh               # run it where the build should live
uv pip install -e <build folder>/approxMLIR/runtime   # not on PyPI, so not in uv.lock
export APPROX_OPT_ML=<build folder>/approxMLIR/build/bin/approx-opt
uv run python approxmlir/run_knob.py --stage 3 --device cuda
```

Use `--device cpu` on a machine without an NVIDIA GPU, and `--cuda-target sm_89`
on an RTX 40-series card. `run_knob.py --no-approx-opt` redirects the call by
hand; it only checks the rest of the script on a machine without `approx-opt`.

## Status

- [x] `approx-opt` builds on a DeltaAI GH200 node (LLVM and MLIR in about 5.5
  minutes on 72 cores) and lists the ApproxMLIR passes.
- [x] JAX model matches the PyTorch model with the pretrained checkpoint on
  `img_5` (input 1x3x736x1312, CPU): largest probability difference 1.25e-06,
  0 of 965,632 mask pixels differ.
- [x] `run_precision.py` runs on an RTX 4060 Laptop GPU (CUDA, WSL) with the
  pretrained weights; results below.
- [x] `run_knob.py --no-approx-opt` swaps each of stages 1-4 on the CPU, and its
  output matches the same configuration in `run_precision.py`.
- [ ] `run_knob.py` with the real `approx-opt` on the GH200.

## First GPU results (pretrained weights, img_5)

RTX 4060 Laptop GPU, WSL2, IREE 3.13.0, `--iree-cuda-target=sm_89`, input
1x3x736x1312, median of 10 runs after 3 warmups.

Each digit is one backbone stage (1 to 4); 1 means that stage runs in FP16.

| Stages in FP16 | Latency (ms) | Speedup | Max diff | Pixels changed |
| --- | --- | --- | --- | --- |
| 0000 | 181.98 | 1.00x | 0 | 0.000% |
| 0001 | 171.58 | 1.06x | 3.0e-01 | 0.010% |
| 0010 | 201.17 | 0.90x | 3.0e-01 | 0.009% |
| 0011 | 190.38 | 0.96x | 4.1e-01 | 0.018% |
| 0100 | 230.32 | 0.79x | 7.8e-01 | 0.028% |
| 0101 | 216.43 | 0.84x | 7.4e-01 | 0.024% |
| 0110 | 233.44 | 0.78x | 7.2e-01 | 0.032% |
| 0111 | 227.74 | 0.80x | 6.5e-01 | 0.028% |
| 1000 | 265.71 | 0.68x | 1.7e-03 | 0.000% |
| 1001 | 259.50 | 0.70x | 3.0e-01 | 0.010% |
| 1010 | 296.47 | 0.61x | 3.0e-01 | 0.009% |
| 1011 | 273.69 | 0.66x | 4.1e-01 | 0.018% |
| 1100 | 300.82 | 0.60x | 7.8e-01 | 0.028% |
| 1101 | 297.14 | 0.61x | 7.4e-01 | 0.024% |
| 1110 | 324.99 | 0.56x | 7.1e-01 | 0.032% |
| 1111 | 304.13 | 0.60x | 6.5e-01 | 0.027% |

Only stage 4 alone is faster (1.06x); every choice that includes stage 1 is
0.56x to 0.70x. No choice changes more than 0.032% of mask pixels. The FP32
baseline is also slow for a 4060. "Where the FP16 time goes" below profiles
the compiled kernels: on CPU the casts are a small part of the cost.

## S4: ApproxMLIR generates the FP16 stage (`precision_reduce`)

`run_knob.py` needs an FP16 copy of the stage written by hand in JAX. The new
`precision_reduce` transform (`patches/precision_reduce.patch`, in
`lib/approx/Passes/TransformApprox.cpp`) removes that step. Given the knob
function, `approx-opt` clones it, rewrites the copy and points the call at it:

- every f32 value, constant (weights) and nested block argument becomes f16;
- the copy keeps the f32 signature: arguments are converted to f16 on entry
  and results back to f32 before return, each behind
  `stablehlo.optimization_barrier`;
- knob 0 keeps the exact function, knob 1 is FP16 throughout, knob 2 keeps
  convolution and dot accumulation in f32 (f16 inputs, f32 result, then f16);
- bodies it cannot rewrite safely (calls to other functions,
  `bitcast_convert`, `dense_resource` constants) and other knob values are an
  error, and the pass fails instead of leaving the transform in place.

The lit test `test/approxMLIR/precision_reduce.mlir` covers knobs 0, 1 and 2,
the redirected call and the error case (`llvm-lit -v
build/test/approxMLIR/precision_reduce.mlir`, passes on the GH200 build).

Whole detector, stage 3, `img_5` (1 x 3 x 736 x 1312), GH200 Grace CPU,
IREE 3.13, `target-cpu=host`, December 9, 2026
(`python approxmlir/run_precision_reduce.py --stage 3 --device cpu`):

| Variant | Latency (ms) | Speedup | Max diff vs FP32 | Pixels changed |
| --- | ---: | ---: | ---: | ---: |
| knob 0: exact FP32 | 524.92 | 1.00x | 0 | 0% |
| knob 1: generated FP16 | 485.14 | 1.08x | 6.35e-3 | 0% |
| knob 2: generated FP16, f32 accumulation | 498.17 | 1.05x | 1.05e-3 | 0% |
| manual: hand-written FP16 (`run_knob.py`) | 485.74 | 1.08x | 6.35e-3 | 0% |

- The generated knob 1 matches the hand-written FP16 stage: same latency and
  the same maximum difference, so the transform reproduces it without any
  FP16 code written by hand.
- Knob 2 has about 6x less error for a smaller speedup, which gives the tuner
  a second accuracy point per stage.
- The whole-detector speedup is smaller than the 1.78x stage-only speedup
  from S3 because stage 3 is one part of the 525 ms. Converting more stages
  is the next step (the Arm stage sweep in `T2_DECISION.md`).
- "Pixels changed" is the share of probability-map pixels that cross the 0.3
  threshold on this one image. It is not F1.

Same run for every stage (`--stage 1`, `2`, `4`; stage 3 from the table
above). Latency saved is knob 0 minus the variant; each stage is its own
run, so knob 0 varies by a few ms.

| Stage | knob 0 (ms) | knob 1 saves | knob 1 max diff | knob 2 saves | knob 2 max diff | manual saves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 535.57 | 30.2 ms (1.06x) | 5.44e-3 | 19.2 ms (1.04x) | 6.37e-4 | 33.4 ms |
| 2 | 527.52 | 38.8 ms (1.08x) | 4.57e-3 | 23.2 ms (1.05x) | 8.39e-4 | 33.8 ms |
| 3 | 524.92 | 39.8 ms (1.08x) | 6.35e-3 | 26.8 ms (1.05x) | 1.05e-3 | 39.2 ms |
| 4 | 529.74 | 21.8 ms (1.04x) | 4.55e-3 | 7.9 ms (1.02x) | 5.22e-4 | 13.8 ms |

- In every stage the generated knob 1 has exactly the hand-written stage's
  maximum difference; latencies agree within run-to-run noise.
- No stage changes any thresholded pixel on this image, with either knob.
- Stages 2 and 3 save the most; stage 4 (smallest feature map) the least.
- Converting all four stages would save roughly 130 ms (about 525 to 395 ms,
  1.33x) if the savings add up. That needs several knob functions in one
  module and is the next experiment.

## S5: all four stages together (`run_stacked.py`)

Every backbone stage is its own knob function, so one module carries four
`precision_reduce` knobs. A configuration is four digits, stage 1 to 4
(0 exact, 1 FP16, 2 FP16 with f32 accumulation). Whole detector, `img_5`,
GH200 Grace CPU, IREE 3.13, `target-cpu=host`, December 9, 2026
(`python approxmlir/run_stacked.py --device cpu`):

| Config | Latency (ms) | Speedup | Max diff vs 0000 | Pixels changed |
| --- | ---: | ---: | ---: | ---: |
| 0000 | 538.38 | 1.00x | 0 | 0% |
| 0110 | 444.09 | 1.21x | 9.33e-3 | 0% |
| 1110 | 410.45 | 1.31x | 8.23e-3 | 0% |
| 0111 | 410.40 | 1.31x | 1.18e-2 | 0% |
| **1111** | **378.45** | **1.42x** | 1.18e-2 | 0% |
| **2222** | 395.55 | 1.36x | **1.81e-3** | 0% |
| 1221 | 400.74 | 1.34x | 5.58e-3 | 0% |
| 2112 | 386.26 | 1.39x | 7.89e-3 | 0% |

- All four stages in FP16 make the whole detector 1.42x faster on the Arm
  CPU with no thresholded pixel changed on this image.
- The single-stage savings above add up to about 1.33x; the combined run is
  at least that. Part of the gap is run-to-run noise (this run's 0000 is
  about 13 ms slower than the single-stage runs).
- 2222 keeps 1.36x with about 6.5x less error than 1111, so FP32
  accumulation is the first fallback if F1 drops too much.
- The configurations form a speed/accuracy curve (1111, 2112, 1221, 2222)
  for the F1-budget search. F1 on ICDAR 2015 for these configurations, and
  timing on top of the PR #9 FP32 rewrite, are still to do.

## CUDA notes

- **Casts need `optimization_barrier`.** Without it, an FP16 stage followed by
  an FP32 stage compiles with IREE 3.13 but fails at runtime on CUDA with
  `hal.device.queue.dealloca: INVALID_ARGUMENT` (IREE 3.9 rejects the same
  program at compile time). `iree_utils.fp16_stage` adds the barriers.
- **Async allocations are turned off.** `iree_utils` sets
  `--cuda_async_allocations=false` for CUDA; set
  `IREE_CUDA_ASYNC_ALLOCATIONS=1` to turn them back on.
- **One process per configuration.** `run_precision.py` runs each choice in
  its own process, so a runtime failure is reported as `FAILED` instead of
  stopping the sweep.
- **WSL:** run `export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH` so IREE
  finds the CUDA driver.

- **DeltaAI / Slurm:** inside an `srun` job, IREE's runtime sees the MPI
  environment variables Slurm sets and fails with "MPI runtime library not
  available". Clear them first:
  `for v in $(env | grep -oE '^(PMI|PMIX|OMPI|MPI|I_MPI|SLURM_MPI)[A-Za-z0-9_]*'); do unset $v; done`

## Where the FP16 time goes (S3)

`profile_dispatches.py` compiles the FP32 and FP16 versions of one backbone
stage (`--stage N`, using that stage's real input on `img_5`) or of the whole
detector (`--config 0010`), then times every compiled kernel with IREE's HAL
profiler (`--device_profiling_mode`, read back with `iree-profile`). Kernels are
grouped by the kind IREE puts in their names: convolution/matmul, precision
cast (`f32xf16` / `f16xf32`), copy/transpose and elementwise.

```bash
uv run --locked python approxmlir/profile_dispatches.py --stage 3 --device cpu
uv run --locked python approxmlir/profile_dispatches.py --stage 3 --device cuda --cuda-target sm_89
uv run --locked python approxmlir/profile_dispatches.py --config 0010 --device cpu
# Arm CPUs (GH200, phones): also ask LLVM for FP16 arithmetic
uv run --locked python approxmlir/profile_dispatches.py --stage 3 --device cpu --cpu-features +fullfp16
```

It also reports whether the CPU has FP16 arithmetic (`avx512_fp16` on x86,
`fphp`/`asimdhp` on Arm). This matters: without it, LLVM widens FP16 values to
FP32 for the math, which matches what the Pixel disassembly showed. Results go
to `results/profile_<mode>_<device>/summary.md` and `summary.json`; the whole
call is timed separately without profiling.

On CUDA, IREE 3.13 has no native profiler ("CUDA HAL-native profiling is not
implemented"), so the script falls back to Nsight Systems (`nsys`) when it is
installed (the GH200 has it). Without `nsys` it reports only whole-call times.

### Results: stage 3, pretrained weights, `img_5`

| Device | FP16 arithmetic | FP32 (ms) | FP16 (ms) | Speedup | Casts (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Ryzen 5 7640HS CPU (laptop) | no | 268.18 | 605.87 | 0.44x | 5.03 |
| GH200 Grace Arm CPU (`target-cpu=host`) | yes | 111.91 | 62.94 | **1.78x** | 0.15 |
| GH200 Grace Arm CPU (`host` + `+fullfp16`) | yes | 172.36 | 124.59 | 1.38x | 0.17 |
| RTX 4060 Laptop GPU (`sm_89`, laptop) | yes | 22.90 | 28.88 | 0.79x | n/a |
| GH200 Hopper GPU (`sm_80`, via nsys) | yes | 3.38 | 3.49 | 0.97x | 0.02 |

Whole-call medians of 5 runs; casts are per-call kernel time from the
profiler. GH200 runs on an NCSA DeltaAI node (IREE 3.13.0, Python 3.12).

Ryzen CPU, kernel time by kind (ms per call):

| Kind | FP32 | FP16 | Difference |
| --- | ---: | ---: | ---: |
| convolution/matmul | 273.86 | 620.58 | +346.72 |
| copy/transpose | 2.42 | 3.70 | +1.28 |
| precision cast | 0 | 5.03 | +5.03 |
| all kernels | 276.27 | 629.30 | +353.02 |

**On the laptop CPU, the casts are not the problem.** They cost 5 ms of 629 ms. The
FP16 convolutions themselves are 2.3x slower than FP32, because this CPU has
no FP16 arithmetic and LLVM widens each value to FP32 for the math (the same
widening seen in the Pixel disassembly). This replaces the earlier guess that
cast overhead explains the slowdown.

**On an Arm CPU with FP16 arithmetic, FP16 pays off.** On the GH200's Grace
CPU, compiled for `host`, FP16 stage 3 is 1.78x faster: the convolutions drop
from 126 ms to 68 ms and the casts cost 0.15 ms. Adding
`--iree-llvmcpu-target-cpu-features=+fullfp16` made both versions slower (FP32
112 ms to 172 ms), which suggests the flag replaces the detected feature list
instead of adding to it; `host` already includes FP16 there. For the phone,
compile for the phone's actual CPU (`--iree-llvmcpu-target-cpu=<core>` or its
full feature list) rather than adding `+fullfp16` alone.

**On the GH200 GPU, FP16 is about even (0.97x).** Casts are 0.02 ms, but the
FP16 convolutions are barely faster than FP32 (2.93 ms to 2.84 ms), so IREE's
CUDA code for these convolutions is not getting the usual FP16 speedup. This
is a code-generation question to follow up (tensor-core use, `sm_80` target on
Hopper).

For comparison, on an x86 CPU that does have FP16 arithmetic (`avx512_fp16`;
random weights in the checkpoint's format), stage 3 in FP16 was 3.1x faster
and the casts cost 0.015 ms. So whether FP16 pays off depends on the target
having FP16 arithmetic and on the compiler targeting it. Across every device
the casts are a small part of the cost.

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
