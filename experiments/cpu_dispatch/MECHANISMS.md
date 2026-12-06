# How the DBNet CPU rewrites work

The earlier experiment lowered the precision of backbone stage 3. That FP16 variant ran slower on the Pixel with its generic Arm build. Here the pretrained weights, activations, input shape and output interface stay FP32. The compiler changes how it computes selected convolutions. All measurements below used the Ryzen host and the fixed 192 × 320 mobile input.

## What the operator traces show

IREE 3.13 ran each module once in its own native process, with two CPU workers. The times below come from host execution spans. They measure the recorded dispatches during that invocation. [Trace runner](trace.py)

- **Backbone stage 4.** Three convolutions process 512 channels at just 60 spatial positions. Gathering the nine spatial offsets into columns lets IREE use one dense matrix multiplication per convolution. The original three dispatches took 195.4 ms. The three matrix multiplications took 9.24 ms, and the 27 adjacent copies for the nine offsets took another 0.16 ms. These figures cover the identified dispatches. [Rewrite](conv_gemm.py) · [Stock trace](../../results/cpu_dispatch/stock-events.jsonl) · [Stage 4 trace](../../results/cpu_dispatch/stage4-events.jsonl)
- **Head upsampling.** Each input pixel supplies four output positions in a stride-two, 2 × 2 transposed convolution. With no overlap, we can calculate all four at the original resolution and interleave them. Both original layers took 14.23 ms together. The two matrix multiplications and two transposes took 1.62 ms. [Rewrite](phase_conv.py) · [Head trace](../../results/cpu_dispatch/phase-events.jsonl)
- **Neck and head 3 × 3 convolutions.** The same patch rewrite applied at 3,840 spatial positions increased the two compute dispatches from 45.4 to 66.8 ms before packing. This input shape produced a different result. [Neck and head trace](../../results/cpu_dispatch/gemm-events.jsonl)

## What the warm Python pipeline shows

Six decoded ICDAR images ran from in-memory BGR pixels to original-coordinate boxes, twice per image in two fresh processes. Module load order and per-image invocation order reversed between processes. Median latency was 510.2 ms for stock, 506.1 ms for a separately loaded byte-identical stock control, 256.9 ms for stage 4, 339.7 ms for head upsampling, 379.2 ms for neck/head, and 288.9 ms for all three. Each candidate beat stock in all 24 pairs. The neck/head result differs from its native dispatch trace. Repeated native whole-model timings provide the separate check for candidate selection. [Pipeline runner](pipeline.py) · [Raw samples](../../results/cpu_dispatch/pipeline.json)

## Head working memory

In separate untimed IREE 3.11 runs, the device-local allocator peak fell from 79,211,520 to 64,763,648 bytes for head upsampling alone and with stage 4. Host-local peaks were identical. The 14,447,872-byte saving matches the reduction in temporary allocation recorded by IREE 3.13. These CPU allocator counters exclude memory outside IREE’s tracked buffers, including parts of process RSS. [Allocator statistics](../../results/cpu_dispatch/host311/memory-311.json)
