# CS 521 mobile DBNet benchmark

**November 16, 2026 · Google Pixel 10 Pro**

I ran the original FP32 DBNet bundle on a physical Android phone, then ran a matched pair exported through ApproxMLIR. Both variants completed on the phone. Switching backbone stage 3 to FP16 increased median invocation latency by **22.3% (+344 ms)** and exceeded the app’s numerical tolerance on the fixed test input.

## Results

| ApproxMLIR variant | Median latency | p95 latency | Numerical agreement | Max absolute difference | Pixels crossing the 0.30 threshold |
|---|---:|---:|---|---:|---:|
| Knob 0 · FP32 control | 1,541.697 ms | 2,104.911 ms | Pass | 3.58 × 10⁻⁶ | 0 of 61,440 |
| Knob 1 · stage 3 FP16 | 1,885.835 ms | 2,700.347 ms | Fail | 0.00400 | 3 of 61,440 |

Both reports show execution PASS and 50 measured invocations. Numerical agreement checks whether every output probability differs from the reference by at most `1e-4 + 1e-4 × abs(reference)`. The three changed threshold decisions describe this one image. Detection precision, recall, and F1 still require evaluation on labeled data.

## Measurement setup

- I used Srijan Suresh’s JAX port of DBNet (ResNet-18 and FPNC) and his ApproxMLIR stage substitution to export the FP32 control and the stage-3 FP16 candidate. [Srijan’s ApproxMLIR work (PR #2)](https://github.com/ZuhairGhias/cs521-scene-text/pull/2)
- I used Kuangyi “Sam” Hu’s Android benchmark app to load both models, check numerical agreement, and export timing samples. The runs used a Pixel 10 Pro, Android 17 (API 37), the generic ARM64 target, IREE `local-task`, two workers, 10 warmups, and 50 timed invocations per model. Both bundles used IREE compiler/runtime revision `e4a3b0405d7d23554da26403658d0e8c3c5ecf25`. [Sam’s Android benchmark (PR #3)](https://github.com/ZuhairGhias/cs521-scene-text/pull/3)
- Both runs used the app’s `dbnet-small-v1` fixture and reference. The FP32 input was `1 × 3 × 192 × 320`. Timings cover model invocation and exclude model loading, image preparation, output readback, and postprocessing.

## Remaining work

Keep the matched FP32 control as the comparison point. Profile the Android CPU path to choose the next transformation. Before claiming a speedup or a quality tradeoff, repeat the on-device comparison and measure precision, recall, and F1 on the labeled ICDAR 2015 test set.

## Raw reports

Each ZIP contains the exported report, JSON with configuration and results, and the 50 latency samples in CSV format.

- `pixel10-dbnet-approxmlir-knob0-fp32.zip`
- `pixel10-dbnet-approxmlir-stage3-fp16.zip`
