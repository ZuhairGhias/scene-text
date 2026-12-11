# Scene-text GPU experiments

See the [cross-device repeat instructions](REPRODUCE.md), or start with [capturing the baseline on your Pixel](PIXEL.md).

DBNet uses 320 x 192 inputs. The CRAFT pilot uses 160 x 96 inputs. Timing covers warmed detector invocation on a preloaded image. Quality covers all 500 ICDAR 2015 test images.

## Direct FP32 upsampling

[phase_conv.py](phase_conv.py) rewrites the two nonoverlapping stride-two transposed convolutions. Run `python phase_conv.py original.mlir direct.mlir` on the frozen detector export. The four learned projections operate at input resolution, then interleave into the output image.

The four [standalone Pixel captures](results/upsampling) are in baseline, direct, direct, baseline order. In each file select the five iteration records, discard the first two and convert real_time using time_unit. Pool the six retained measurements per model and take their median. Baseline took 178.88 ms and direct took 89.38 ms. The [GPU dispatch trace summary](results/upsampling/trace.json) measures the upsampling region separately. The [Pixel quality comparison](results/pixel-quality.json) records byte-identical output maps and identical boxes on all 500 images.

## Selective mixed precision

[build_approx_knobs.py](build_approx_knobs.py) applies the ApproxMLIR passes, then compiles Vulkan modules with bounded launch dimensions. Compare variants `control` and `both` for FP16 operands and FP32 accumulation at the selected convolutions. [benchmark_approx_knobs.py](benchmark_approx_knobs.py) times the desktop variants. [quality_approx_knobs.py](quality_approx_knobs.py) captures maps and scores detections with the repository's scripts directory as the evaluator. Each script accepts `--help`.

The [timing measurements](results/precision-timing.json) show 5.1% median paired time saved on the RTX 2080 SUPER. Pixel standalone latency was 206.64 ms for control and 206.68 ms for mixed precision. Four boxes shifted and F1 remained 24.75%.

## CRAFT mixed precision

Seven VGG backbone convolutions use FP16 operands and FP32 accumulation. The
[paired runs](results/craft/results.json) show a 9.1% median latency reduction
on the RTX and 0.4% on the Pixel, where only two of four pairs improved.
Both variants returned the same 82 boxes on ICDAR. Recall was 1.83% at this
input size. The [reproduction guide](REPRODUCE.md#craft-selective-fp16) covers
the model export, trace, timing and quality checks.

## Rebuild the DBNet FP32 models

From the repository root, use the project Python environment and pretrained checkpoint from `models/download_model.sh`. With the pinned host IREE compiler on PATH:

```sh
python approxmlir/convert_weights.py
python experiments/pixel_gpu/export_fp32.py models/dbnet_resnet18_weights.npz artifacts/pixel-original.mlir
python experiments/pixel_gpu/build_fp32.py artifacts/pixel-original.mlir artifacts/pixel-rebuilt
```

The mixed-precision builder accepts the archived graph and the pinned source rebuild. The reproduction guide includes ICDAR input preparation and scoring. Codex assisted with experiment implementation and analysis.
