# CS 521 matched-resolution DBNet experiment

The two Android Vulkan modules in this directory run DBNet on a 1×3×384×640 FP32 input and return a 1×384×640 FP32 text probability map. Use the conforming four-case device runner in the parent experiment to collect timing after checking the connected Pixel’s Vulkan limits.

| Artifact | Purpose |
| --- | --- |
| `stock-large.vmfb` | FP32 with IREE’s built-in im2col conversion |
| `packed-large.vmfb` | Same graph with FP16 operands and FP32 accumulation at the highest-resolution FPN smoothing convolution and first DB head convolution |
| `input.f32`, `input-320.f32` | Little-endian FP32 inputs, large and small respectively |
| `reference.f32`, `reference-320.f32` | Independent PyTorch FP32 output at each size |
| `candidate-reference.f32`, `candidate-reference-320.f32` | Packed model outputs from host Mesa lavapipe at each size |
| `pytorch-mixed-reference.f32`, `pytorch-mixed-reference-320.f32` | Independent PyTorch checks with the two selected convolutions’ inputs and weights rounded to FP16, then accumulated in FP32 |
| `fixture.json`, `modules.json`, `verification.json` | Image, weights, model hashes, target kernels, final launch and allocation limits, and numerical checks |

## Fixture and precision

The source is the 1280×720 original ICDAR 2015 test image `img_260.jpg`. It was chosen because a polygon shifted in the earlier 500-image mixed-precision comparison. This fixture exercises that case. The earlier 500-image results provide the broader detector accuracy estimate at the small size.

The project preprocessor resizes the original independently to 320×180 and 640×360. It converts BGR to RGB, normalizes channels, and pads the bottom with normalized zeros to heights 192 and 384. The 320-width input exactly matches the archived 500-image evaluation byte stream. Excluding the top-level module symbol, its re-exported IREE graph also matches the original small FP32 graph byte for byte after global optimization.

Dispatches 68 and 86 each grow from M×N×K = 3,840×64×2,304 to 15,360×64×2,304. The packed graph rounds just these two GEMMs’ activation and weight operands. The compiler produces FP16 loads, FP32 conversion and FP32 arithmetic. Both production modules use the same explicit launch-grid repair.

## Hardware limits and verification

The compiler initially produced 13 calls with one-dimensional grids larger than the recorded Pixel driver limit. Seven distinct producer or copy shaders serve those calls. For each affected grid, the recipe factors the exact original count into a rectangular grid and reconstructs the original logical workgroup index as `physical_x + width × physical_y`. The largest corrected count along each axis is 61,440 × 16 × 1. The recipe checks every HAL call, verifies identical workgroup totals and binding lengths, and checks that the two selected math shaders are byte-identical before and after this repair.

Both modules require **397,541,888 bytes** for the largest bound descriptor and the largest single VM-requested allocation. Inspect the live Vulkan driver's `maxStorageBufferRange`, `maxMemoryAllocationSize`, and `maxBufferSize` when available before running on a phone. Acquisition can also depend on current free memory.

On Mesa lavapipe, each repaired 640 module produced exactly the same probability map as its original grid implementation. The stock module’s maximum difference from independent PyTorch was 0.00000418. The packed module’s maximum difference from its independent mixed-precision oracle was 0.0000395. Both passed the per-pixel test `abs(error) ≤ 1e-4 + 1e-4 × abs(reference)`. Host measurements serve as correctness checks. Physical timing and wider large-resolution accuracy require device runs.

## Rebuild on the original CS 521 WSL installation

The scripts read the frozen project model, preprocessing, dataset manifest, original small artifact and prior corrected 500-image archive. They use the existing project Python, IREE compiler and Mesa Vulkan driver. From this directory in WSL:

```bash
PY="$HOME/workspaces/cs521-scene-text/.venv/bin/python"
SCRATCH="$(mktemp -d /tmp/cs521-dbnet-large-XXXXXX)"
export PYTHONDONTWRITEBYTECODE=1
"$PY" prepare_large.py "$SCRATCH"
"$PY" build_large.py "$SCRATCH"
"$PY" bound_large.py "$SCRATCH"
```

The first command rebuilds frozen inputs, PyTorch references and both StableHLO exports. The second prepares and tests intermediate graphs in scratch. The third calls `legalize_grid.py`, validates every compiled dispatch and both full maps, then publishes the corrected modules and receipts here. Both Android modules must pass the compiler, shader, grid and numerical checks before publication.
