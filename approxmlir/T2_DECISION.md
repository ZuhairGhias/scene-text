# T2: target and approximation design (provisional)

Status: **provisional**, November 27, 2026; updated December 9, 2026 after
PRs #6 and #9. Still open: the per-stage sweep on an Arm CPU and a Pixel CPU
run compiled for the phone's actual CPU. Both are listed under "Still open"
below.

## Decision

| Item | Choice |
| --- | --- |
| Approximation | Mixed precision: selected ResNet-18 backbone stages run in FP16 |
| Primary device | Arm CPU through IREE's `llvm-cpu` backend (the phone, Pixel 10 Pro) |
| Development proxy | GH200 Grace Arm CPU (NCSA DeltaAI), which has FP16 arithmetic like the phone |
| First block | Backbone stage 3 (`backbone.layer3`); final stage choice from the Arm sweep |
| Route | ApproxMLIR `func_substitute`: the stage is its own function, the FP16 version is `approx_stage<N>_1` |
| Compiler contribution (S4) | An ApproxMLIR transform that generates the FP16 version of a knob region automatically |
| Fallback | Report the GH200 Grace CPU as the Arm result if the phone stays slower |
| Not in scope for this track | Desktop CUDA GPUs. The Pixel GPU (Vulkan) is a separate track owned by Zuhair (PR #9) |

## Why this target (evidence from S3)

Stage 3 alone, pretrained weights, `img_5`, IREE 3.13.0
(`approxmlir/profile_dispatches.py`, details in `approxmlir/README.md`):

| Device | FP16 arithmetic | Speedup (FP32 / FP16) | Casts |
| --- | --- | ---: | ---: |
| GH200 Grace Arm CPU, `target-cpu=host` | yes | **1.78x** | 0.15 ms of 63 ms |
| GH200 Hopper GPU, `sm_80` | yes | 0.97x | 0.02 ms |
| RTX 4060 Laptop GPU, `sm_89` | yes | 0.79x | not measured |
| Ryzen 5 7640HS CPU | no | 0.44x | 5.0 ms of 606 ms |
| Pixel 10 Pro CPU (Zuhair, IREE 3.11, `target-cpu=generic`) | yes, but not targeted | 0.82x (22.3% slower) | not measured |

- **FP16 pays off only where the CPU has FP16 arithmetic and the compiler
  targets it.** On the Grace CPU the FP16 convolutions take half the time.
  Without FP16 arithmetic (Ryzen), LLVM widens each value to FP32 and the
  FP16 convolutions are 2.3x slower; the Pixel disassembly shows the same
  widening, which points to its build not targeting the phone's FP16 support.
- **Casts are a small cost on every device**, so FP32 interfaces at the stage
  boundary are acceptable.
- **Desktop CUDA is not a target.** FP16 convolutions were barely faster than
  FP32 on Hopper and slower on the 4060 under IREE's CUDA code generation;
  following that up is outside this project's scope.
- **The Pixel GPU is its own track.** PR #9 (Zuhair) found that rewriting the
  head's stride-2 transposed convolutions cut Vulkan FP32 latency from 178.9
  to 89.4 ms with identical output, while selective FP16 on the GPU saved only
  about 1.4%. That track stays FP32 structural rewrites; this document covers
  FP16 on the Arm CPU.
- **Why the Pixel CPU result is not final.** The Android CPU build
  (`scripts/android_fp32.py`, PR #6) compiles with
  `--iree-llvmcpu-target-cpu=generic`, which leaves out the phone's FP16
  instructions. That matches the widening seen in the Pixel disassembly. The
  rerun below uses the phone's real CPU.
- **Stage 3 first** because it is the only stage measured on an Arm CPU so far,
  and it is mid-sized: early stages have the largest feature maps and the most
  cast traffic, the last stage has the least work to save.

## Exactly what is converted

- **Inside the region (one backbone stage):** activations, convolution
  weights and BatchNorm-folded biases are FP16. Weights are converted once at
  compile time (constants), not per call.
- **Accumulation:** currently whatever the FP16 convolution lowers to. Our JAX
  export does not request a wider accumulator, so IREE may accumulate in FP16.
  If the F1 check fails, the first change is FP32 accumulation
  (`preferred_element_type=float32`) with FP16 inputs.
- **Interface:** FP32 in and FP32 out. The input is converted to FP16 at the
  start of the stage and the output back to FP32 at the end, each wrapped in
  `optimization_barrier` (without it, IREE 3.13 fails at runtime on CUDA and
  IREE 3.9 at compile time).
- **Everything else** (stem, other stages, neck, head, postprocessing) stays
  FP32.
- **Compile target:** the device's actual CPU (`--iree-llvmcpu-target-cpu=host`
  on the GH200; the phone's CPU name or full feature list for the Pixel).
  Adding `--iree-llvmcpu-target-cpu-features=+fullfp16` on its own made both
  versions slower on the GH200, so it is not used.

## How this differs from existing options

| Option | What it does | Gap |
| --- | --- | --- |
| IREE `--iree-input-demote-f32-to-f16` | Whole program to FP16, unconditionally | No per-region choice, no accuracy control |
| IREE `--iree-global-opt-demote-contraction-inputs-type=f16` (`...-operations=conv`) | Every convolution's inputs to FP16 | Same choice for every convolution |
| ApproxMLIR today | `func_substitute` with a hand-written FP16 function | No precision transform; someone writes each variant by hand |
| **This project (S4)** | ApproxMLIR generates the FP16 version of a chosen region; its knob and tuner pick regions under an F1 budget | |

S5 compares the selected configuration against both IREE flags on the same
device.

## Success and failure criteria

- **Success:** on the same Arm device and backend, the whole detector with
  the selected FP16 stages is faster than the **best FP32 build**, with the
  F1 drop within budget. The best FP32 build is now the PR #9 CPU rewrite
  (stage-4 convolutions as matrix products plus direct upsampling: 374.7 to
  181.2 ms on the Ryzen, identical detections on all 500 images), not stock.
  FP16 stages are applied on top of that build where possible.
- **F1 budget:** at most 1 point absolute F1 on ICDAR 2015 at the mobile
  input (1 x 3 x 192 x 320). Baseline from PR #9: precision 52.17%, recall
  16.23%, F1 **24.75%** (thresholds 0.30 / 0.50), same for stock and both
  rewrites. So the FP16 build must stay at or above 23.75% F1.
- **Correctness:** the FP32 knob-0 build matches stock IREE within the Z1
  tolerance; FP16 outputs are finite.
- **Failure we would still report:** FP16 speeds up on the Grace CPU but not on
  the phone even when targeting its CPU. Then the phone result is reported as
  negative with the measured cause, and the Grace CPU result stands as the Arm
  evidence.

## Still open

- [ ] Stage sweep on an Arm CPU: `python approxmlir/run_precision.py --device cpu --all`
  on the GH200 (DeltaAI queue was full on November 27).
- [x] F1 baseline and budget (24.75% F1 at 320 x 192 from PR #9; budget 1 point).
- [ ] Pixel CPU rerun compiled for the phone's CPU instead of `generic`
  (needs the PR #6 target change), to confirm the phone behaves like the
  Grace CPU.
- [ ] FP16 stages on top of the PR #9 FP32 rewrite, timed against it.

## Ownership

- S4 (FP16 region transform in ApproxMLIR): Srijan. Review: Zuhair.
- Phone runs of the selected variant (M5): Sam, with Zuhair's Pixel setup.
- F1 evaluation of each variant (Z3/Z6): Zuhair.
- Pixel GPU (Vulkan) rewrites: Zuhair (PR #9).
