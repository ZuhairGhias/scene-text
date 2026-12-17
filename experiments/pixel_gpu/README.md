# Scene-text GPU experiments

[Check the Pixel FP16 study](PROFILES.md) with Python 3.12 from the repository root.
These commands need no phone, model downloads or third-party packages.

```sh
python experiments/pixel_gpu/paired/blocks.py
python -S -m unittest discover -s tests -p 'test_pixel_profiles.py'
```

For new measurements, follow the [Pixel fixture check](PIXEL.md) or the
[source and evaluation workflow](REPRODUCE.md). Use a fresh output directory per run.

## What changed

- **DBNet upsampling** — [phase_conv.py](phase_conv.py) replaces two non-overlapping stride-two transposed convolutions. It computes four projections at the original resolution, then interleaves them. Both variants stay in FP32.
- **DBNet mixed precision** — [build_approx_knobs.py](build_approx_knobs.py) uses ApproxMLIR to switch two convolutions to FP16 operands with FP32 accumulation. Compare `control` and `both` within the five-variant [desktop benchmark](benchmark_approx_knobs.py).
- **CRAFT pilot** — [craft/build.py](craft/build.py) uses JAX StableHLO to change seven VGG convolutions. Recall at 160 × 96 was only 1.83%, which limits the accuracy conclusions.

## What to check

| Experiment | Original finding | Evidence |
| --- | --- | --- |
| DBNet FP32 on Pixel | 178.88 → 89.38 ms, 500/500 maps byte-identical | [Retained means](results/upsampling/timing.json), [original logs](https://github.com/ZuhairGhias/cs521-scene-text/tree/6e09609a1d87177bf06081a10d937e73f8cc7fd4/experiments/pixel_gpu/kit/pixel-next/results/20261205T004526927162Z-standalone-head), [matched traces](results/upsampling/trace.json) |
| DBNet whole-model FP16 on Pixel | 3.32–5.52% higher median paired latency, faster in 27/72 blocks | [Raw samples](results/profiles/blocks.csv), [quality](results/profiles/quality.json), [builds](results/profiles/builds.json) |
| DBNet mixed precision | 5.10% median paired saving on RTX, 206.64 → 206.68 ms on Pixel | [Timing](results/precision-timing.json), [Pixel quality](results/pixel-quality.json), [RTX repeats](results/dbnet-rtx.json) |
| CRAFT mixed precision | 9.11% median paired saving on RTX, 2/4 pairs faster on Pixel | [Original runs](results/craft/results.json), [repeats and rescoring](results/verification.json) |

Timing covers warmed batch-one invocation on one prepared image. Quality uses all 500 ICDAR 2015 test images. Use [dataset.py](dataset.py) for new captures and scoring. The [original grouped runner](https://github.com/ZuhairGhias/cs521-scene-text/blob/99a73c57cf77160120c5bfa858512e47aba6edd0/experiments/pixel_gpu/quality_approx_knobs.py) requires the archived `prepared.json` cache and matching manifest.

Codex assisted with implementation, analysis and review.
