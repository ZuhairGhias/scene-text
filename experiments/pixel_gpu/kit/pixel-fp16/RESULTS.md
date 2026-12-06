# Selective FP16 on the Pixel 10 Pro

Measured December 2, 2026 (Chicago) on the physical Tensor G5 PowerVR D-Series DXT-48-1536 MC1, driver 25.3@6908880. The CS 521 workload is the frozen DBNet ResNet-18/FPNC detector with batch one and input 192 × 320. Latency covers a synchronous inference on an already loaded frame. It excludes image decoding, resizing and polygon extraction.

Ordinary FP16 storage made the two selected convolution multiplies faster in the warm dispatch trace. The full-detector gain was below 1% in the final controlled comparison and variable across paired blocks. Both cooperative tile implementations took substantially longer in those multiplies. The experiment supports retaining the stock FP32/im2col baseline. On all 500 images, the combined ordinary FP16 model retained precision and recall while shifting four polygons.

## Target layers and controls

The FP32 reference is the original graph with IREE’s built-in im2col pass at the default optimization level. Its prior six-round Pixel measurement was 197.2 ms. Every timing comparison below uses a contemporaneous control on the same handset. All variants preserve FP32 accumulation, the FP32 output interface, the final single-channel upsampler, sigmoid, and detection thresholds. The ordinary packed variants store the selected weights and patch activations in FP16 and use IREE’s ordinary matrix multiplication shader. A patch matrix from either of the two larger layers occupies 16.875 MiB in FP16 and 33.75 MiB in FP32. The two cooperative variants read those same FP16 buffers, accumulate in FP32 and issue `OpCooperativeMatrixMulAddKHR`. The recorded models and kernel metadata identify the complete compiled implementation.

| Site | DBNet operation | M × N × K |
| --- | --- | --- |
| 68 | `neck.smooth_convs.0.conv`, finest feature branch | 3,840 × 64 × 2,304 |
| 86 | `det_head.binarize.0`, first convolution after feature concatenation | 3,840 × 64 × 2,304 |
| 89 | `det_head.binarize.3`, first learned upsampler | 15,360 × 64 × 256 |

## Model latency

In the first four counterbalanced IREE benchmark rounds, each model ran twelve synchronous invocations per process with the first two discarded. The FP32 control was 206.1 ms. Changing only site 68, 86 or 89 produced 190.6, 189.6 and 203.2 ms respectively. Each of sites 68 and 86 won all four rounds. The combined model was timed separately with its own fresh control at 135.1 ms, versus 130.3 ms for combined ordinary FP16, 210.1 ms for the 16-row cooperative tile and 188.1 ms for the 64-row tile. Combined ordinary FP16 won two of four rounds. The different control latencies illustrate why results from separate runs must be paired. [Individual model timings](runs/20261203T043247432Z/packed.json) · [Combined model timings](runs/20261203T043247432Z/combined.json)

The second protocol holds two warmed models on a shared physical GPU. Successive blocks interleave the two models in ABBA and BAAB order. Each invocation uses a preloaded input, waits for GPU completion and is timed with a monotonic clock. Each arm’s output must exactly match that model’s independent one-shot Pixel result before and after timing. Paired savings are the median of within-block differences or relative differences. Positive values mean the candidate was faster.

| Candidate against FP32 | Median paired saving | Faster blocks |
| --- | ---: | ---: |
| Site 68 only | 2.90 ms (1.27%) | 6/12 |
| Site 86 only | 6.65 ms (4.25%) | 7/12 |
| Site 89 only | 11.41 ms (5.11%) | 6/12 |
| Sites 68 and 86 together | 3.21 ms (2.01%) | 7/12 |

Against ordinary packed FP16 at sites 68 and 86, the 16-row cooperative kernel increased paired latency by 34.81% and lost all twelve blocks. The 64-row tile increased latency by 5.77% and lost nine of twelve. At site 89, the 64-row tile won seven of twelve by a median 1.35% and the 16-row tile won four of twelve. System thermal status was light (1) at the beginning of this eight-comparison series and none (0) at the end. [Paired measurements](runs/20261203T043247432Z/paired/decision/summary.json)

In a longer 32-block series, ordinary FP16 in the two layers won 18 blocks, with a median paired reduction of 1.54 ms (1.07%). Android reported Dozing during this series. A partial CPU wake lock was acquired toward the end of that first comparison. The head-only repeat then won 11 of 32 and was 1.26% slower. Repeating with two FP32 builds containing the same 70 shaders yielded a median paired difference of 0.15% and 15/32 wins for the recompiled control. [Confirmation series](runs/20261203T043247432Z/paired/confirm/summary.json)

A separate, fully screen-off comparison held the same partial wake lock from beginning to end. Median block times were 218.20 ms for FP32 and 215.94 ms for the two-layer candidate. The median within-block saving was **1.68 ms (0.77%)**, and FP16 won **18 of 32 blocks**. An exact two-sided sign test on those block wins gives p ≈ 0.60 under an independent-block null. The data do not establish a repeatable whole-detector improvement. The temporary wake lock was released, and the isolated timing and accuracy files on the device were cleaned up. [Screen-off confirmation](runs/20261203T043247432Z/paired/screen-off/summary.json) · [Wake-lock record](runs/20261203T043247432Z/partial-wake-lock.json)

## GPU dispatch timing

Separate profiling runs recorded five detector invocations, discarding the first two. For each retained inference, the durations of the two target GEMMs in sites 68 and 86 were summed before taking the median. These figures omit patch production, other dispatches, launch overhead and host waits.

| Implementation of sites 68 and 86 | Median GPU time for the two multiplies |
| --- | ---: |
| FP32 stock | 10.09 ms |
| Ordinary FP16 storage with FP32 accumulation | 8.66 ms |
| 64 × 16 × 16 cooperative tiles | 40.90 ms |
| 16 × 16 × 16 cooperative tiles | 71.83 ms |

The three FP32 sums were 9.64–10.97 ms, versus 8.14–10.08 ms for ordinary FP16. The corresponding site 89 medians were 7.00 ms in FP32 and 7.10 ms when it alone used ordinary FP16. A separate 64-row cooperative shader at site 89 took 13.28 ms. The measurements describe these shaders, tensor layouts, launch grids and device driver. [Raw traces and per-invocation timings](runs/20261203T043247432Z/traces)

The 64-row variant originally launched 60 workgroups per target. A follow-up launched 240, assigning one output tile to each 128-thread group. Both revised dispatches reported the new grid and reproduced the original 64-row candidate’s frozen output byte-for-byte. Their combined GPU times were 39.90, 39.79 and 41.05 ms. Against ordinary packed FP16 the 240-group variant increased paired whole-model latency by 15.09% and lost 11 of 12 blocks. Additional workgroups alone did not close the gap to the ordinary shader. [240-workgroup trace](runs/20261203T043247432Z/traces/g240.json) · [Verified host dispatch dimensions](coop/packed-both-coop-m64-g240.json)

## Detection quality

The ordinary packed two-layer model was run on all 500 frozen ICDAR 2015 images on the physical Pixel. Its FP32 reference was captured on the same Pixel. Both produced 821 polygons and the same fixed precision (52.1672%), recall (16.2253%) and F1 (24.7521%) at this mobile resolution. Fifteen of 30,720,000 mask decisions crossed the 0.30 threshold. Four matched quadrilaterals changed on four images, with IoU 0.9703–0.9967 and up to 3.71 original-image pixels of corner movement. None crossed the 0.50 confidence threshold. Maximum absolute map difference was 0.000355 and 4,073 pixels exceeded the original FP32 numerical tolerance. The full-set stock Pixel control also matched every CPU stock mask decision and polygon. [500-image matched Pixel evaluation](quality/results/packed-both-flush/quality-vs-pixel.json) · [500-image FP32 reference check](quality/results/stock-im2col-flush/quality-vs-cpu.json)

Each individual-layer variant also ran on 24 equally spaced frozen images against matched Pixel FP32 maps. Site 68 changed zero mask decisions and site 86 changed zero. Site 89 changed one. Every variant preserved all 21 polygon coordinates and the subset precision, recall and F1. These smaller screens do not measure single-layer accuracy over all 500 images. [Neck screen](quality/results/packed-neck68-flush/quality-vs-pixel.json) · [Head screen](quality/results/packed-head86-flush/quality-vs-pixel.json) · [Upsampler screen](quality/results/packed-head89-flush/quality-vs-pixel.json)

## Verification and reproduction

IREE compiler/runtime revision `89ece87b89852100c0a4ac3d515e14842d090967`. The initial simple FP32→FP16→FP32 shader casts produced byte-identical FP32 outputs on this Pixel and on software Vulkan. Those timings were excluded from precision claims. A separate pair of pack-half/unpack-half instructions produced the exact same Pixel probability maps as the actual FP16 storage variants at all three tested sites. The native cooperative variants contain the KHR matrix instruction and preserve the original parameter data and untargeted shaders relative to each same-storage control. [Compiled two-site model](storage/packed-both.json) · [64-row shader metadata](coop/packed-both-coop-m64.json) · [Runtime and fixture hashes](runs/20261203T043247432Z/session.json)

The first full-set accuracy capture used a runner incorrectly linked to unpatched IREE libraries and was invalidated. The corrected runner uses the same verified Vulkan cache flush/invalidate libraries as the frozen standalone runner and writes raw FP32 maps. Four independently launched standalone processes confirmed byte-identical results against the corrected batch runner, including two frames with the largest original discrepancies. Only corrected results appear above. [Cache verification](quality/results/spot-flush/checks.json) · [Patched binary provenance](quality/flush-libs/verification.json)

The experiment kit lives under `%USERPROFILE%/Downloads/CS521-DBNet-GPU/pixel-fp16`. Build the optimized stock graph with `--iree-hal-target-backends=vulkan-spirv --iree-global-opt-use-im2col-for-convs --compile-to=global-optimization -o <scratch>/global.mlir`, using the pinned compiler and `artifacts/cpu_dispatch/fixture/android-knob0.mlir` source. From WSL, `python3 tools/build_storage.py <scratch> control neck68 head86 head89 both` builds the FP16-storage ablations and the matched FP32 compiler control. The recompiled FP32 control’s 70 shader hashes match the published stock im2col shaders. The `coop` directory contains the cooperative shader source, build scripts, and binary hashes. The Android test harnesses, raw outputs, paired timestamps, and thermal records remain in this kit. Codex performed this CS 521 experiment using the existing course model, inputs, evaluation pipeline, and toolchain.


To reproduce the full-model timing for the ordinary two-layer model on a connected Pixel, use PowerShell in the Windows handoff folder. These commands create a new run directory and remove its temporary files from the phone afterward.

```powershell
$kit = Join-Path $env:USERPROFILE 'Downloads\CS521-DBNet-GPU\pixel-fp16'
$run = Join-Path $kit ('runs\reproduce-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$measure = Join-Path $kit 'tools\measure_pixel.py'
python $measure $run init
python $measure $run add mixed (Join-Path $kit 'storage\packed-both.vmfb')
python $measure $run time compare 4 stock mixed
python $measure $run cleanup
```
