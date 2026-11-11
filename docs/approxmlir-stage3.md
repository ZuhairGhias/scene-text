# ApproxMLIR experiment for DBNet layer3

This experiment substitutes the ResNet-18 backbone's third stage with an FP16
variant. Both functions use the same pretrained MMOCR checkpoint and expose the
same FP32 input and output types. The exporter folds each convolution's batch
normalization into its weights and bias in FP32. The FP16 function converts
the stage input and folded parameters to FP16, then converts its output back to
FP32. The exporter describes this particular torchvision stage in StableHLO,
using the installed PyTorch and IREE environment.

The generated public stage wrapper has one call and an explicit
`approx.transform` operation. This is the input to ApproxMLIR's existing
`transform-approx` pass after wrapper preparation. The experiment compares
stock IREE, ApproxMLIR with knob 0 (the original FP32 call), and ApproxMLIR
with knob 1 (the FP16 call). The runner checks each call target before passing
its module to IREE.

## Reproduce one image

Set `APPROX_OPT` to a working executable built with StableHLO support. From the
project root, using the project's existing Python environment and dataset setup:

```bash
APPROX_OPT="$HOME/.cache/approxmlir-build-2bb01c4/approx-build/bin/approx-opt"
checkpoint=models/dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth
image=data/icdar2015/images/img_5.jpg
run=artifacts/approxmlir_stage3_reproduction

.venv/bin/python scripts/capture_stage_reference.py \
  --checkpoint "$checkpoint" --image "$image" --output "$run/reference"
.venv/bin/python scripts/export_stage_stablehlo.py \
  --checkpoint "$checkpoint" --reference "$run/reference" --output "$run/export"
.venv/bin/python scripts/experiment_approxmlir_stage.py \
  --approx-opt "$APPROX_OPT" --reference "$run/reference" \
  --export "$run/export" --output "$run/results"
```

Choose a new `run` directory for each run. The reference records the checkpoint
and image hashes. The results directory contains the rewritten MLIR, program
outputs, raw benchmark JSON, exact command logs, and `summary.json`. The runner
checks the FP32 cases against PyTorch using `rtol=1e-4` and `atol=1e-4`.
It records FP16 tensor drift and warm invocation timings for the isolated stage
on the same local CPU runtime. Detection F1 and phone performance require
separate whole-detector experiments.

## Verified WSL measurements

The two inputs are ICDAR2015 test images. Timings are median warm
invocation times on a Ryzen 7 3700X under WSL2, with IREE 3.11.0, the
LLVM CPU backend, four runtime threads, and five repetitions per case.

| Image | Stock FP32 (ms) | Knob 0 FP32 (ms) | Knob 1 FP16 (ms) | Stock / FP16 | FP16 relative L2 vs stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| img_5.jpg | 1662.36 | 1630.18 | 3683.79 | 0.451× | 0.468% |
| img_1.jpg | 1307.88 | 1593.59 | 3574.09 | 0.366× | 0.481% |

In both runs, the real ApproxMLIR pass kept the FP32 call for knob 0
and selected the FP16 function for knob 1. Both FP32 cases passed the
PyTorch tolerance check (largest absolute error 5.01e-06).
The FP16 stage outputs were finite.

The stock and knob 0 outputs were bitwise identical for both images. The rewrite driver also rearranged constants in the knob 0 IR. The timing gap on img_1 persisted when the two FP32 benchmarks were repeated in reverse order (1352 ms stock and 1624 ms knob 0). The cause of that gap is unresolved. The FP16 variant took about 2.2 times as long as knob 0 on both images under the same ApproxMLIR path.

Raw results and rewritten IR are under
`artifacts/approxmlir_stage3_img5/verified/` and
`artifacts/approxmlir_stage3_img1/verified/`.

## Compiler build used for the WSL run

The build uses ApproxMLIR
[`2bb01c4`](https://github.com/uiuc-arc/approxMLIR/tree/2bb01c471951857b2cb97f9857d8bc2b9aa96a49),
StableHLO
[`0dc0fd7`](https://github.com/iree-org/stablehlo/tree/0dc0fd71ccb5eab0f6edc7a8cab0a489a83a91f2),
and the LLVM revision that this StableHLO source
[specifies](https://github.com/iree-org/stablehlo/blob/0dc0fd71ccb5eab0f6edc7a8cab0a489a83a91f2/build_tools/llvm_version.txt),
`5e14916fa6ab8dbafd06f4d3b7b8f9eb3abb767d`.

Use a separate build directory. Place the matching LLVM archive contents under
`llvm-project/`. Put a source copy of ApproxMLIR under `approxMLIR-source/`,
with its `llvm-project` entry pointing to the LLVM source above and the
StableHLO archive contents under `external-dialects/stablehlo/`.

Two changes to the ApproxMLIR source copy come from Srijan's feasibility notes:

- Remove the `approx/approxOpsDialect.cpp.inc` include from
  `approx-opt/approx-opt.cpp`. The dialect library provides those definitions.
- Add `MLIRRegisterAllDialects`, `MLIRRegisterAllPasses`, and
  `MLIRRegisterAllExtensions` to `LIBS` in `approx-opt/CMakeLists.txt`.

For an out-of-tree build, also set `APPROX_BINARY_DIR` to
`${CMAKE_BINARY_DIR}` in the standalone branch of the top-level
`CMakeLists.txt`. This makes the compiler find the dialect headers generated
under the directory passed to `cmake -B`.

From that build directory:

```bash
cmake -S llvm-project/llvm -B llvm-build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DLLVM_ENABLE_PROJECTS=mlir -DLLVM_TARGETS_TO_BUILD=X86 \
  -DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_INSTALL_UTILS=ON \
  -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF \
  -DMLIR_INCLUDE_INTEGRATION_TESTS=OFF
cmake --build llvm-build --target mlir-opt FileCheck --parallel 4

cmake -S approxMLIR-source -B approx-build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DMLIR_DIR="$PWD/llvm-build/lib/cmake/mlir" \
  -DLLVM_EXTERNAL_LIT="$PWD/llvm-build/bin/llvm-lit"
cmake --build approx-build --target approx-opt --parallel 4
approx-build/bin/approx-opt --version
```

AI assistance was used to implement the reference capture, the stage exporter,
and the experiment runner. Srijan's feasibility report supplied the compiler
compatibility fixes and function substitution approach.
