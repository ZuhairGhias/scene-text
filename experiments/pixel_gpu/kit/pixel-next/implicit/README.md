# One DBNet convolution without a separate patch matrix

Connect and authorize the Pixel 10 Pro, then run this in PowerShell. The script runs the baseline and candidate on the physical PowerVR GPU, checks their outputs, measures whole-detector latency, and exports the results.

```powershell
python "$HOME\Downloads\CS521-DBNet-GPU\pixel-next\run.py" --only patch
```

## What changes

At a model input of 320 × 192, the selected neck convolution operates on 48 × 80 positions with 256 input channels. The optimized FP32 control copies each position’s 3 × 3 neighborhood into a matrix for multiplication. Adjacent neighborhoods contain many of the same values. This single matrix contains 48 × 80 × 3 × 3 × 256 floats, or **33.75 MiB**.

The candidate keeps the FP32 multiply and reads each group of four values straight from the padded input features. This removes one GPU launch and the need to fill the temporary matrix for that layer. The analogous operation later in the head still uses the original path. The preallocated scratch buffer has the same size in both modules. The phone measurement tests whether skipping the copy saves more time than calculating the input addresses costs.

This follows the implicit-GEMM idea of forming convolution patches on demand. CUTLASS describes the algorithm on NVIDIA hardware. Imagination explains the memory-access considerations for PowerVR. The candidate uses ordinary Vulkan FP32 instructions on the Pixel. [CUTLASS implicit convolution](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/implicit_gemm_convolution.html) · [PowerVR memory bandwidth guidance](https://docs.imgtec.com/performance-guides/compute-recommendations/html/topics/bandwidth/minimise-usage.html)

## Reading the result

The launcher uses the previously corrected, optimized FP32 control and the same image in both arms. It warms the two models, alternates their order across 12 paired blocks, and reports median whole-detector milliseconds, paired percentage saved, and the number of blocks the candidate won. Positive savings mean shorter latency. Output tolerance violations or mask changes on the fixture stop timing. Results save beside the launcher under `results/<UTC timestamp>/summary.json` and `patch-raw.jsonl`.

The construction and software checks are in [manifest.json](manifest.json) and [host-quality.json](host-quality.json). The pinned compiler recipe is [build.py](build.py). Physical Pixel performance is pending.

