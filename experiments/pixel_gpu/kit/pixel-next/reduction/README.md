# Parallel FP32 dot products in DBNet’s final scoring layer

Connect the authorized Pixel 10 Pro and run the experiment in PowerShell.

```powershell
python "$HOME\Downloads\CS521-DBNet-GPU\pixel-next\run.py" --only dot
```

The launcher compares the new shader against the corrected, optimized FP32 detector at 320 × 192. The original graph and the patch producer immediately before the scoring layer run in both arms.

## Why test this layer?

DBNet computes 61,440 scores by taking a weighted sum of 256 values for each output location. The corresponding GPU operation, shader 92, took **10.26–11.08 ms** across eight observations in earlier Pixel traces. Those historical observations establish the size of the target. This test measures both arms afresh. [First capture](../../pixel-baselines/20261203T035818791456Z/gpu-traces/profile.jsonl) · [Second capture](../../pixel-fp16/runs/20261203T043247432Z/traces/stock.jsonl)

In the control, a single thread accumulates all 256 terms for each score. The candidate assigns eight threads to a score. Each computes a 32-term FP32 partial sum. After those threads synchronize, one thread combines the eight partials in a tree. Shorter chains of dependent additions and nearby input reads could help. More workgroups, synchronization and the final additions carry a cost. The graph-level upsampling experiment is a separate alternative for this part of the model. [Mark Harris, Optimizing Parallel Reduction](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf) · [Imagination, memory access on PowerVR](https://docs.imgtec.com/performance-guides/compute-recommendations/html/topics/bandwidth/minimise-usage.html)

## What changed in the output?

The weights and all arithmetic stay in FP32. Changing the addition order changes rounding. On software Vulkan we compared 1,290,240 output probabilities on 21 inputs. That set included the frozen fixture, ten regularly spaced ICDAR images and the ten archived reference maps with a pixel closest to the 0.30 text threshold, selected from all 500. Against the optimized FP32 control the largest absolute probability difference was approximately **0.00000024**. **Zero pixels changed text-mask classification.** The checks are numerical observations on these inputs. [Per-input results](host-quality.json) · [Why sum order affects FP32 dot products](https://docs.nvidia.com/cuda/floating-point/index.html#comparison)

The build also verifies that only shader 92 changes, that the shader uses each input-weight pair once, and that its new 7,680 workgroups of 64 threads fit the device limits. A clean rebuild reproduced the binary. [Build checks](manifest.json) · [Compiler recipe](build.py) · [Host check](validate_reduction.py)

## Read the two timings separately

- **Whole detector.** The on-device output must pass the reference and mask checks before timing. The launcher warms both models, runs 12 paired blocks and reports whole-model milliseconds, paired savings with optimized FP32 as the denominator, and how often the candidate wins.
- **Final scoring shader.** Separate instrumented captures alternate the model order and report the GPU time for shader 92 alone. The captures verify 240 groups for the control and 7,680 for the candidate. Both use 64 threads per workgroup.

Read `tests.dot.timing` and `tests.dot.kernel_trace` in `pixel-next/results/<timestamp>/summary.json`. Raw captures are in `dot-traces`. If capture or decoding fails, the report retains the whole-model timings. Physical Pixel performance is pending.

