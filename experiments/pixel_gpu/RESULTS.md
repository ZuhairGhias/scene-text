# What made DBNet faster on the Pixel 10 Pro?

**Computing the final text map directly cut detection time from 178.9 to 89.4 milliseconds per image.** Both models used the same trained weights and 32-bit arithmetic. On the 320 × 192 test input, every one of the 61,440 output probabilities matched exactly. This was the strongest whole-detector result on the Pixel.

**Giving eight GPU threads one scoring calculation made that calculation about four times faster.** The whole detector improved in paired tests and slowed down with each model run on its own. The evidence supports a faster shader. The upsampling rewrite above removes the very operation this shader optimizes, so the two gains cannot be added.

These are December 4, 2026 measurements on a physical Pixel 10 Pro. The detector produces a map estimating where text is present. A *shader* is one program the GPU runs along the way. The application still has to read the image and turn the map into text regions. [Measurement protocol, raw evidence and rerun instructions](REPRODUCE.md)

## How the upsampling rewrite works

Near the end of DBNet, the network enlarges a small feature map twice. Each layer doubles its width and height. For these particular layers the learned filter is 2 × 2 and the stride is 2, so neighboring input positions contribute to disjoint 2 × 2 output blocks.

| From one input position | Top left | Top right | Bottom left | Bottom right |
| --- | --- | --- | --- | --- |
| What the rewrite computes | Score for offset (0, 0) | Score for (0, 1) | Score for (1, 0) | Score for (1, 1) |

The original compiled path inserted zeros between input positions and built patches for a matrix multiply. The rewrite applies the four sets of learned weights while the input is still small, then places the four answers in their final positions. The two stages enlarge 80 × 48 to 160 × 96 and then to 320 × 192. This is a general property of these upsamplers. The speed measurement applies to the Pixel implementation we tested.

With the two warmed models taking turns, the rewrite won **12/12 blocks** on the first run and **24/24** on the repeat. With just one model loaded at a time it again roughly halved latency. A separate GPU trace showed seven final shader launches becoming four, with their summed time falling from **17.81 to 0.17 ms**. The preceding 87 launches summed to 65.05 and 63.87 ms. These GPU events account for part of the much larger wall-clock saving. The source of the remaining difference is unresolved.

## Which changes targeted the GPU?

| Experiment | Why it might help | What happened on the phone |
| --- | --- | --- |
| Eight threads per final score | One thread originally summed 256 products. Eight threads each sum 32 products and combine the partial answers. | Scoring shader **10.13 → 2.35 ms**, then **10.23 → 2.39 ms** on repeat. Standalone detector **184.4 → 219.2 ms** (18.9% more time). |
| More Stage 4 workgroups | Split three large matrix products into 20 separately schedulable groups each, up from 10, to give the GPU more independent work. | 0.86% lower paired latency, faster in 7/12 blocks. |
| Tiled transpose | Rearrange a 256 × 3,840 array in 16 × 16 tiles through shared memory so neighboring threads write adjacent values. | Shader **3.78 → 3.85 ms**. Whole-detector timing was effectively flat. |
| Direct convolution patch reads | Read patch values from the input as needed, avoiding materialization of one 33.75 MiB intermediate in the neck. | 1.40% lower paired latency, faster in 6/12 blocks. |
| Selective FP16 | Store inputs and weights in 16 bits for two large convolutions while accumulating their sums in 32 bits. This halves the space for their patch values. | 1.44% lower paired latency, faster in 8/12 blocks. One pixel crossed the 0.30 threshold on the sensitivity image. |
| Cooperative matrix instructions | Use the two matrix tile shapes advertised by this PowerVR driver. Groups of GPU threads perform a matrix operation together. | Both tested implementations were slower than the ordinary FP32 shader for the same two multiplies. See the historical timings below. |

The eight threads assigned to a score are a software choice. The Pixel reports a default compute subgroup width of 128 and support for requested widths of 32, 64 and 128. The phone results show how this PowerVR GPU responded to each technique. Establishing that an effect is unique to PowerVR would require the same comparison on another architecture. The scheduling and memory-access hypotheses follow Imagination’s compute guidance. [GPU utilization](https://docs.imgtec.com/performance-guides/compute-recommendations/html/topics/utilisation/maximise-utilisation.html) · [Memory bandwidth](https://docs.imgtec.com/performance-guides/compute-recommendations/html/topics/bandwidth/minimise-usage.html)

## All December 4 detector timings

Every row uses the optimized FP32 control and a matched input at 320 × 192. The first two numbers are median milliseconds per invocation. The saving is calculated inside each block before taking the median, so dividing the two displayed medians can give a different percentage.

| Candidate | FP32 ms | Candidate ms | Median paired time saved | Blocks faster |
| --- | ---: | ---: | ---: | ---: |
| Direct upsampling | 227.2 | 100.2 | 53.88% | 12/12 |
| Direct upsampling, repeat | 223.0 | 97.4 | 53.50% | 24/24 |
| Eight-thread scoring | 226.2 | 217.9 | 3.92% | 11/12 |
| Eight-thread scoring, repeat | 180.6 | 180.0 | 4.42% | 17/24 |
| More Stage 4 workgroups | 226.9 | 224.0 | 0.86% | 7/12 |
| Direct patch reads | 228.8 | 223.5 | 1.40% | 6/12 |
| Tiled transpose | 227.1 | 227.9 | 0.02% | 6/12 |
| Selective FP16 on ICDAR image `img_260` | 229.0 | 223.8 | 1.44% | 8/12 |

**Resolution limit.** The prepared 640 × 384 comparison needed 397,541,888 bytes (379.1 MiB) in a single Vulkan storage-buffer binding. The driver reported a 134,217,728-byte (128 MiB) limit per binding and the runner skipped that case. There is no timing at that resolution.

**Output quality.** Direct upsampling, Stage 4 scheduling, direct patch reads and the transpose produced byte-identical output to their Pixel FP32 controls on the frozen input. Parallel scoring changed the order of floating-point additions. Its maximum probability difference was 2.38 × 10⁻⁷, with zero pixels crossing the 0.30 text threshold. The December 4 tests check individual inputs. Full-set precision, recall and F1 for the rewritten upsampling detector remain unmeasured.

## How the baseline and earlier FP16 results fit

In the earlier compiler sweep, turning each convolution into a patch matrix and matrix multiply (*im2col*) took the original FP32 model from 402.22 to 197.21 ms. Adding `O3` to im2col yielded 722.35 ms. That sweep selected the built-in im2col configuration as the baseline. Three launches in the old 320-pixel control were subsequently found to exceed this Pixel’s workgroup grid limit. December 4 comparisons remeasured both arms after splitting oversized launches across two dimensions. Use the baseline from the same row when reporting a gain. Earlier Android CPU, desktop and compiler comparisons are in the [December 2 experiment record](../PIXEL_GPU.md).

The earlier GPU traces timed the same two 3 × 3 convolutions, one in the neck and one in the head. Each was lowered to a 3,840 × 64 × 2,304 matrix product. The table sums only the two multiplication shaders per inference. The cooperative tiles use FP16 inputs and FP32 accumulation. Vulkan exposes tile shapes and types through its cooperative matrix properties. [Khronos matrix properties](https://docs.vulkan.org/refpages/latest/refpages/source/VkCooperativeMatrixPropertiesKHR.html)

| Implementation | GPU time for both multiplies |
| --- | ---: |
| Ordinary FP32 | 10.09 ms |
| Ordinary shader with FP16 storage | 8.66 ms |
| Cooperative 64 × 16 × 16 tile | 40.90 ms |
| Cooperative 16 × 16 × 16 tile | 71.83 ms |

Ordinary two-layer FP16 saved **0.77%** against its contemporary FP32 control in the earlier 32-block screen-off run (18/32 blocks faster). On 500 labeled ICDAR 2015 images, that FP16 model and Pixel FP32 both produced 821 polygons and the same aggregate precision (52.17%), recall (16.23%) and F1 (24.75%). Fifteen of 30,720,000 threshold decisions differed and four polygons shifted. Those quality measurements belong to the earlier two-layer FP16 model.

Codex ran the device experiments and organized this report using the team’s pretrained DBNet, evaluation fixtures and benchmark tools. [Evidence index and methods](REPRODUCE.md)
