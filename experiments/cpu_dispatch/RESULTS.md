# Two FP32 optimizations for the CS 521 DBNet detector

On a Ryzen 7 3700X, the two rewrites together reduced median native DBNet inference from **374.7 ms to 181.2 ms** with IREE 3.13. The combined model returned the same detection polygons as stock on all 500 ICDAR 2015 test images. Its ARM64 bundle is ready for the Pixel 10 Pro. The latency measurements in this report come from the Ryzen.

## Current course runtime

All variants use the original ApproxMLIR knob-0 FP32 detector, pretrained weights, and 1 × 3 × 192 × 320 mobile interface. Each row adds one rewrite to the row above.

| FP32 graph | Native IREE median | Decoded image to boxes, median | Decoded image to boxes, p95 |
| --- | ---: | ---: | ---: |
| Stock | 374.7 ms | 530.2 ms | 603.6 ms |
| Three stage-4 convolutions rewritten as matrix products | 201.2 ms | 264.3 ms | 308.0 ms |
| Stage 4 plus head upsampling rewrite | **181.2 ms** | **186.2 ms** | **206.7 ms** |

The native column is the median of six fresh-process medians for each model on a fixed Pixel fixture. Each process made eight invocations, with the first two excluded. The image-to-box columns summarize 24 paired warm calls per model across six decoded images and two independently started Python processes with reversed module-loading order. They include preprocessing, synchronized inference and box extraction. Each variant beat the row above in every paired comparison in both protocols. Compare rows within a column. The native and Python runners have different invocation and memory handling. [Native samples](evidence/native-313.json) · [Image-to-box samples](evidence/pipeline-final313.json)

### 1. Lower three stage-4 convolutions to matrix multiplication

These 3 × 3 convolutions operate on a 6 × 10 feature map with 512 input and output channels. The rewrite gathers the 60 spatial patches and calls a dense FP32 matrix multiplication for each convolution. The three stock dispatches took 195.4 ms in one instrumented invocation. The three replacement matrix multiplications took 9.2 ms, plus about 0.16 ms in identifiable patch-copy dispatches. The full native model reduction was **46%**. Applying the same idea to the much larger neck and head feature maps increased native latency. [Stock dispatches](evidence/stock-dispatches.json) · [Stage-4 dispatches](evidence/stage4-dispatches.json)

### 2. Compute the four output phases directly during upsampling

The head has two transposed convolutions whose 2 × 2 kernels and stride of two give each output pixel exactly one contributing spatial input position. The rewrite computes four channel projections at the lower resolution and rearranges their outputs into the enlarged image. The stock head dispatches took 14.23 ms in the trace. The replacement products and rearrangements took 1.62 ms. Added to stage 4, this saved another **10%** of native full-model latency. On its own, the rewrite's native whole-model result was close to stock. The combined model is the primary phone candidate. [Head dispatches](evidence/phase-dispatches.json) · [Combined trace](evidence/stage4-phase.ireeprof)

The head rewrite also reduced the largest invocation allocation observed on IREE 3.13 from 29,526,272 to 15,078,400 bytes. An independent IREE 3.11 allocator run measured the same **13.78 MiB** reduction, an 18.24% drop in that runtime's device-local peak. These counters cover IREE-managed buffers. [Allocator measurements](evidence/memory-311.json)

## Detection quality at the mobile resolution

The fixed operating point uses a 0.30 pixel threshold and 0.50 region-score threshold. Stock, each individual rewrite, and their combination all yielded 337 true positives, 309 false positives, and 1,740 misses. Precision was **52.17%**, recall **16.23%**, and F1 **24.75%**. Every matched polygon had IoU 1.0. Across 30,720,000 pixels per candidate, zero changed their threshold decisions. The largest probability difference from stock was 0.00000167. These scores describe the small mobile input. The project's higher-resolution accuracy baseline uses a different workload. [Full per-image evidence](evidence/quality-500-313.json)

## Why the compiler revision matters

The November Pixel benchmark ran on IREE 3.11. Stage-3 FP16 increased median latency from 1,541.7 to 1,885.8 ms (+22.3%) and failed the fixture's numerical tolerance. The present experiment keeps FP32. The compiler revision still matters. In fresh processes the stage-4 rewrite alone made **IREE 3.11 slower**, from 1,206.3 to 1,386.8 ms, while the same rewrite improved IREE 3.13. Simply raising the 3.11 optimization level to O3 also regressed in the screen. [Legacy native runs](evidence/native-311.json) · [Compiler-flag screen](evidence/flags-screen.json)

![Paired host speedups by compiler version](native-speedup.png)

### An optimization for the legacy IREE 3.11 release

On the older release, the stage-4 matrix rewrite became useful when paired with IREE data tiling and its packed `mmt4d` CPU microkernel. The compiler's linked IR contains the specialized kernel implementation. Relative to a contemporaneous stock control, median native inference fell from **1,239.2 to 1,015.4 ms** across four independent process pairs. Median decoded-image-to-box time fell from 1,441.9 to 1,028.1 ms across eight pairs. Every pair favored the candidate. A separate 40-image labeled check found identical scores and polygons on this legacy build. Use the separate legacy bundles with the 3.11 APK for this experiment. [Legacy native comparison](evidence/native-packed311.json) · [Legacy image pipeline](evidence/pipeline-packed311.json) · [Legacy quality check](evidence/quality-40-packed311.json)

## Pixel handoff

The [Android folder](android) contains Model Benchmark v0.3.0 and all four matching IREE 3.13 ARM64 ZIPs. Start with stock, stage4, and stage4-phase on the built-in DBNet reference. Export each report with its numerical agreement, median, p95, and raw samples. The previous Pixel numbers are historical controls. The paired measurements on the phone with v0.3.0 will establish transfer to ARM64. [Pixel and host reproduction instructions](REPRODUCE.md)

The code and experiments live on the local CS 521 worktree `~/workspaces/cs521-dbnet-cpu-traces`, based on `dc0fc249`. The released APK and official packager came from course repository commit `80ad5d4c`. The compiler and APK both use revision `89ece87b89852100c0a4ac3d515e14842d090967`. The original research checkouts and the BirdsEye application were preserved. Codex wrote the experimental rewrites, harnesses and analysis, using the team's existing model, data, evaluator, and APK. [Environment and input hashes](evidence/environment.json) · [APK provenance](android/upstream-provenance.json)
