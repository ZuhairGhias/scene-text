# DBNet on the Pixel 10 Pro GPU

CS 521 experiment, December 2, 2026 (Chicago). The workload is the team's pretrained MMOCR DBNet ResNet-18/FPNC detector, batch one, 192 × 320, with the original weights. Timings measure a synchronous invocation with the input already loaded. Image decoding, resizing and polygon extraction are outside the timed interval.

## December 4 follow-up

The corrected FP32 comparison and six completed Pixel GPU experiments are in the
[December 4 findings](pixel_gpu/RESULTS.md). The two upsampling layers halved
standalone detector latency. The final scoring shader also ran faster, with mixed
whole-detector results. The compiler sweep below predates the correction to three
oversized launch grids. The December 4 study remeasured each control.
[Methods and evidence](pixel_gpu/REPRODUCE.md)

## Choosing the control

Use the fastest correct IREE configuration tested on the original FP32 graph and physical GPU. Keep the default compiler build as a reproducibility reference. For a new PowerVR-specific change, also measure its incremental gain over the fastest existing implementation, using identical precision wherever possible. Report the absolute latencies and denominators. If precision changes, compare with an ordinary shader using the same input and accumulation types and evaluate the fixed detection thresholds on the labeled images.

IREE 3.13.0rc20261016, revision `89ece87b89852100c0a4ac3d515e14842d090967`, Vulkan SPIR-V backend. For the stock graph, compiler default, explicit `--iree-opt-level=O0` and O1 produced byte-identical modules. O2 and O3 were also byte-identical. The same grouping held with the built-in `--iree-global-opt-use-im2col-for-convs` pass on. Thus the four timed stock binaries cover all eight combinations of O0–O3 and im2col off/on in this build. The course runtime includes explicit cache flushes for mapped input writes and invalidations for output reads on the Pixel. Use these corrected binaries across all comparisons.

## Matched stock-compiler experiment

| FP32 detector and compiler settings | Pixel Vulkan median |
| --- | ---: |
| Original graph, compiler default | 402.22 ms |
| Original graph, O3 | 402.43 ms |
| Original graph, built-in im2col at default level | **197.21 ms** |
| Original graph, built-in im2col plus O3 | 722.35 ms |
| Extended selective graph rewrite, compiler default | 195.58 ms |
| Extended selective graph rewrite, O3 | 208.45 ms |

The built-in im2col pass reduced full-detector latency by 51.0% versus stock default (2.04×). It is the strongest measured unmodified-graph FP32 control. The hand rewrite's 195.58 ms median was 0.8% lower than 197.21 ms, and each won three of the six paired rounds. The hand rewrite has no demonstrated repeatable lead over this baseline. Adding O3 to built-in im2col made inference 3.66× as long as built-in im2col alone. Generated kernel layouts differ between these builds. The cause of the regression has not been isolated.

All six variants used the same physical device, weights, frozen input, corrected runtime, batch size and timing procedure. The six counterbalanced rounds placed each variant in every position once. Each fresh process made twelve sequential synchronous calls, with the first two excluded. Values above are medians of the six within-process medians (60 retained invocations per variant). Android thermal status was 0 before and after. All six outputs passed the frozen fixture with no mask flips, and the four stock-graph outputs were bit-identical to one another. This comparison tests one model shape and one phone.

## Earlier measurements

| Hardware and backend | Models compared | Median inference |
| --- | --- | ---: |
| Pixel 10 Pro, Vulkan, FP32 | Stock default → three stage-4 convolutions as matrix products plus phase-based head upsampling → extended selective rewrite | 410.29 → 334.48 → 192.17 ms |
| RTX 2080 SUPER, Vulkan, FP32 | Stock default → same extended selective rewrite | 23.60 → 13.40 ms |
| Ryzen 7 3700X, CPU, FP32 | Stock default → stage-4 rewrite → stage-4 plus phase-based upsampling | 374.7 → 201.2 → 181.2 ms |
| Earlier Pixel CPU experiment, IREE 3.11 | Stock → stage-3 FP16 | 1,541.7 → 1,885.8 ms |

The extended graph lowers eleven selected 3 × 3 convolutions to explicit patch matrices and matrix multiplication and retains the two upsampling rewrites. The original Pixel Vulkan trial used four counterbalanced rounds, dropping the first two of twelve measurements per round. The extended graph reduced latency by 53.2% relative to the default Vulkan graph. On the frozen Pixel input it changed zero threshold decisions (61,440 pixels, threshold 0.30), with maximum absolute probability difference 2.38 × 10⁻⁶ against the reference. On the RTX, the same compiled module preserved all 30.72 million mask decisions and all 821 detection polygons against stock CPU outputs across 500 ICDAR 2015 images. The 500-image comparison ran on the RTX. The older Pixel CPU stage-3 FP16 trial also failed its fixture tolerance.

## Hardware evidence

| Property | Evidence |
| --- | --- |
| Physical device | Pixel 10 Pro, Tensor G5, PowerVR D-Series DXT-48-1536 MC1. Android reports Vulkan 1.4.317 and driver 25.3@6908880. |
| Frequency | The handset exposes 15 GPU frequency steps, 198–1,094 MHz. Its policy reported 396–1,094 MHz when queried. Sustained frequency during the timing runs was not measured. |
| Shader scheduling | Default subgroup 128 lanes, with required subgroup sizes 32, 64 and 128 supported for compute. A workgroup supports up to 1,024 invocations and 32 KiB of workgroup shared memory. |
| Matrix instructions | The driver reports subgroup-scoped M × N × K tiles of 16 × 16 × 16 and 64 × 16 × 16. Both support FP16 inputs with FP32 accumulation and output, signed INT8 inputs with INT32 accumulation and output, and unsigned INT8 with UINT32 accumulation and output. |
| DXT reference design | Imagination lists six shader clusters, 1,536 peak FP32 operations per clock and 6,144 peak INT8 operations per clock for its sample DXT-48-1536 configuration. These are vendor design figures. The exact Pixel cache configuration and sustained throughput remain unmeasured. |

The device capability record came from Android Vulkan properties, direct enumeration of `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`, and the GPU's read-only clock table. The vendor describes configurable DXT implementations, including two- and three-SPU layouts at this performance point. [Imagination's DXT white paper, pp. 6 and 18](https://www.eenewseurope.com/download_whitepaper/410438#page=18) · [Vulkan definition of matrix properties](https://docs.vulkan.org/refpages/latest/refpages/source/VkCooperativeMatrixPropertiesKHR.html)

## Experiments the hardware supports

1. **Give the last backbone stage more independent GPU work.** Each of the three FP32 matrix products with M × N × K = 60 × 512 × 4,608 launches only ten workgroups. Each workgroup has 32 × 2 = 64 invocations. Together these dispatches took 10.18, 9.88 and 9.95 ms across the three profiled invocations. With only ten schedulable groups, expensive reductions may leave little other work available to hide stalls. Split the output tile along its 512-channel axis to produce, for example, 20 or 40 independent workgroups. Hold FP32, subgroup settings and reduction order constant for this first test. Then compare 64- and 128-invocation layouts for the fastest tile, separating workgroup size from subgroup width. More groups can increase scheduling overhead or duplicate loads. Count the compiled launches and time all three products and the whole detector. The baseline leaves hardware subgroup width unspecified in all 70 pipelines. Earlier width-labeled builds also left the actual pipeline width unspecified. [Imagination's compute guidance](https://blog.imaginationtech.com/how-to-optimise-for-compute-tasks-on-imagination-gpus)
2. **Try the two matrix instructions on the same dense layers.** Two 48 × 80 neck/head convolutions have 3,840 spatial positions, 64 output channels and 2,304 values per dot product. The stock compiler emits matrix products with M × N × K = 3,840 × 64 × 2,304 and 8 × 8 workgroups. Together these account for 10.04 ms in the retained dispatch trace. Each launches 60 workgroups. The 64 × 16 × 16 tile covers 64 positions at once and needs 240 output tiles. The 16 × 16 × 16 version needs 960. Both divide every dimension evenly. Larger tiles may reuse more data, while smaller tiles expose more independent work. Compare ordinary FP16-input/FP32-accumulator shader arithmetic against each cooperative tile with identical casts and packing. Verify `OpCooperativeMatrixMulAddKHR` in the emitted shader. This IREE backend lacks an automatic PowerVR cooperative-matrix selection path and a native 64 × 16 × 16 intrinsic entry, so start with an isolated matrix kernel. The larger tile may require a custom shader or compiler extension. Include conversion and packing in end-to-end timing and check detection precision, recall, F1 and mask decisions on the labeled images. [Vulkan cooperative matrix properties](https://docs.vulkan.org/refpages/latest/refpages/source/VkCooperativeMatrixPropertiesKHR.html)
3. **Pack only the patch a workgroup consumes.** Each of those two layers has a logical FP32 patch matrix of 256 × 9 × 48 × 80 values, or 33.75 MiB. The stock im2col graph has a separate patch producer. The two producer-plus-multiply regions took 10.07 ms combined in the retained trace. The individual producer timestamps are too short to estimate the time recoverable from eliminating the buffers. The earlier hand rewrite slices nine offsets and concatenates them. Start with one large layer and compare the existing FP32 path against gathering a small spatial tile directly inside the multiply kernel. Keep the input and weight tiles together within the 32 KiB workgroup limit. This may reduce memory traffic and can cost extra address arithmetic or limit concurrent workgroups. Measure the whole pack-and-multiply region and full-model latency. Use bandwidth counters, if available, to estimate actual DRAM traffic. [PowerVR memory recommendations](https://docs.imgtec.com/performance-guides/compute-recommendations/html/topics/bandwidth/minimise-usage.html)

**Portable comparison for the head.** The upsampling head accounted for 17.91 ms in the third profile. The final 61,440 × 1 × 256 matrix product was the largest single dispatch at 10.88 ms. Both upsamplers use 2 × 2 kernels with stride two, so each output phase draws from only one spatial input. Adding just the existing FP32 phase rewrite to stock im2col would isolate the value of that earlier portable change under the stronger baseline. Workgroup tuning for this one-channel head would be a separate comparison.

The stock-im2col trace was collected separately after the latency experiment. Three consecutive profiled invocations had 94 launches each. The third had 85.05 ms summed over GPU dispatches. That sum has a different measurement scope from the 197.21 ms synchronous inference median. The earlier hand-rewrite trace had 155 launches, including 114 copy-labeled launches. Some individual intervals imply throughput beyond the vendor design peak, so use the traces to select candidates and confirm gains with an independent end-to-end timing run.

## Evidence and attribution

On the experiment Windows host, the handoff root is `%USERPROFILE%/Downloads/CS521-DBNet-GPU/`. The original phone measurements and traces are under `pixel-results/20261203T031320457532Z/`. Hardware properties are in `pixel-architecture/device-capabilities.json`. Workgroup dimensions and Vulkan subgroup metadata are in `pixel-architecture/stock-im2col-codegen.json`. The compiler flag lists, graph and binary hashes are in `pixel-baselines/*.json`. The matched measurement files are under `pixel-baselines/20261203T035818791456Z/`, including the separate `gpu-traces/dispatches.json` profile. RTX comparisons and full-set quality are in `rtx-optimization/comparison.json` and `rtx-optimization/quality500.json`. The earlier CPU experiments are documented in the sibling `CS521-DBNet-CPU-results/RESULTS.md`.

Codex ran the compiler and device checks and synthesized this report using the team's pretrained model, frozen inputs, prior experiment artifacts and evaluation protocol.
