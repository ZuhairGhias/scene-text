# Tiled FP32 transpose on the Pixel GPU

Connect the authorized Pixel 10 Pro and run this in PowerShell.

```powershell
python "$HOME\Downloads\CS521-DBNet-GPU\pixel-next\run.py" --only transpose
```

## Why this operation

One DBNet shader rearranges a 256 × 3,840 array into 3,840 × 256 on every 320 × 192 inference. It moves 983,040 FP32 values. In two earlier Pixel captures, this single operation took 3.798–3.848 ms across eight invocations. Those captures used the historical FP32 model. The new experiment remeasures both arms against the corrected optimized FP32 control. [Three-invocation trace](../../pixel-baselines/20261203T035818791456Z/gpu-traces/profile.jsonl) · [Five-invocation trace](../../pixel-fp16/runs/20261203T043247432Z/traces/stock.jsonl)

The control reads neighboring values efficiently. The same store instruction writes to addresses 4,096 bytes apart on neighboring threads. The candidate transposes 16 × 16 tiles through 1,088 bytes of workgroup memory. Groups of 16 neighboring threads can then write adjacent outputs. The extra synchronization and change in read pattern both cost time. This makes overall performance an empirical question. Mark Harris demonstrates tiled transposes on NVIDIA GPUs, and Imagination explains how adjacent memory accesses and workgroup memory behave on PowerVR. [Harris, *An Efficient Matrix Transpose*](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/) · [PowerVR memory guidance](https://docs.imgtec.com/performance-guides/compute-recommendations/html/topics/bandwidth/minimise-usage.html#access-memory-in-row-major-order)

## What the run measures

- **Whole detector.** The test checks exact equality of the output-map bytes against the Pixel FP32 control, then records 12 warm, alternating paired blocks. A positive paired saving means the candidate finished sooner. The results include individual samples and the number of blocks the candidate won.
- **Transpose shader.** After saving the detector timings, the launcher captures four separate GPU traces in control, candidate, candidate, control order. Each capture has five invocations. It discards the first two and reports the median of the remaining six times for each model. Raw profiles and decoded events go in `transpose-traces`. They use the existing CS 521 WSL exporter. If profiling fails, `summary.json` retains the detector result and records the trace error.

The launcher automatically saves `pixel-next/results/<timestamp>/summary.json`. Under `tests.transpose`, `timing` reports whole-detector time and `kernel_trace` reports this shader’s GPU time. A quicker shader with inconsistent whole-detector timings is a local improvement only.

## What has been checked

Only shader 83 changed. The two models use the same weights, buffers, 94 launches, 3,840 workgroups at this site and 64 threads per group. The build verified all 983,040 reordering positions and validated the compiled shader. On software Vulkan, both detectors produced byte-identical outputs on ten saved inputs. A separate dry run decoded the target operation from actual profiling events in the new model. Physical Pixel performance is pending.

[Build and structural checks](manifest.json) · [Host output checks](host-quality.json) · [Reproducible build recipe](build.py)

