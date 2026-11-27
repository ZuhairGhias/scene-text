# Android Vulkan FP32 bring-up

Use the Pixel 10 Pro to compare the same pretrained DBNet graph on IREE’s CPU
and Vulkan backends. Start with a small numerical smoke test, then validate
DBNet’s output before collecting timings or traces.

## 1. Build Android IREE tools

Run the commands from the CS 521 repository root on Linux or WSL. Use Bash,
`uv`, CMake, Ninja, an Android NDK for your host, and `adb` that can see the
Pixel. In WSL, use a Linux `adb` connected to the phone or run the device commands
from Windows with Windows paths for the local files.

Use an IREE source checkout at `v3.13.0` with its submodules initialized. The
project pins the host compiler to `3.13.0`. Check that the revision reported by
the compiler matches the runtime checkout. Set `IREE_SRC` and `ANDROID_NDK` to
the absolute paths to that checkout and the NDK.

```bash
uv sync --locked
uv run --locked iree-compile --version
git -C "$IREE_SRC" rev-parse HEAD

cmake -S "$IREE_SRC" -B artifacts/iree-android-vulkan -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 \
  -DCMAKE_BUILD_TYPE=Release -DIREE_BUILD_COMPILER=OFF \
  -DIREE_BUILD_TESTS=OFF -DIREE_BUILD_SAMPLES=OFF \
  -DIREE_BUILD_BENCHMARKS=ON -DIREE_HAL_DRIVER_VULKAN=ON \
  -DIREE_HAL_DRIVER_LOCAL_TASK=ON
cmake --build artifacts/iree-android-vulkan --target iree-run-module iree-benchmark-module
```

## 2. Verify Vulkan with the existing addition/ReLU model

`scripts/smoke_test.py` generates a small model, test inputs, and a verified CPU
reference. Recompile its MLIR for Vulkan, starting with IREE’s portable target
defaults. If multiple Android devices are attached, select the Pixel with
`ANDROID_SERIAL` before running the commands.

```bash
uv run --locked python scripts/smoke_test.py
uv run --locked iree-compile artifacts/smoke/add_relu.mlir \
  --iree-hal-target-device=vulkan -o artifacts/smoke/add_relu_vulkan.vmfb

adb devices
adb shell mkdir -p /data/local/tmp/cs521-vulkan
adb push artifacts/iree-android-vulkan/tools/iree-run-module \
  artifacts/iree-android-vulkan/tools/iree-benchmark-module \
  artifacts/smoke/add_relu_vulkan.vmfb artifacts/smoke/x.npy \
  artifacts/smoke/bias.npy /data/local/tmp/cs521-vulkan/
adb shell 'cd /data/local/tmp/cs521-vulkan && chmod +x iree-run-module iree-benchmark-module'
adb shell /data/local/tmp/cs521-vulkan/iree-run-module --list_devices=vulkan
adb shell 'cd /data/local/tmp/cs521-vulkan && ./iree-run-module \
  --device=vulkan --module=add_relu_vulkan.vmfb --function=setup_add_relu \
  --input=@x.npy --input=@bias.npy --expected_output=1x4xf32=0,1,0,8'
```

**Pass:** IREE lists a Vulkan device and prints `[SUCCESS]` for the expected
output. If the driver is listed but execution fails, save `--dump_devices` and
the full error. Check the driver capabilities and compiler/runtime revision
before trying a vendor-specific target. If Android reports a missing shared
library, check the NDK build’s dynamic dependencies and deploy the matching
ARM64 library beside the tools.

## 3. Validate and benchmark FP32 DBNet

Reuse the prepared input and reference from Sam’s Android benchmark source ZIP
([mobile benchmark PR](https://github.com/ZuhairGhias/cs521-scene-text/pull/3)).
Set `APK_SOURCE_ZIP` to the local path to that ZIP.

```bash
mkdir -p artifacts/pixel-fp32
unzip -p "$APK_SOURCE_ZIP" android_benchmark_apk/assets/fixtures/input.f32 > artifacts/pixel-fp32/input.f32
unzip -p "$APK_SOURCE_ZIP" android_benchmark_apk/assets/fixtures/reference.f32 > artifacts/pixel-fp32/reference.f32
(cd models && sh download_model.sh)
uv run --locked python approxmlir/convert_weights.py
```

Export the original JAX forward pass with the same checkpoint and input shape.
The `dbnet` function uses the standard FP32 stages with an FP32 input.

```bash
PYTHONPATH=approxmlir JAX_PLATFORMS=cpu uv run --locked python -c '
from pathlib import Path
import numpy as np
from dbnet_jax import dbnet, load_weights
from iree_utils import export_mlir

folder = Path("artifacts/pixel-fp32")
image = np.fromfile(folder / "input.f32", dtype="<f4").reshape(1, 3, 192, 320)
weights = load_weights("models/dbnet_resnet18_weights.npz")
(folder / "dbnet.mlir").write_text(export_mlir(lambda x: dbnet(x, weights), image))
np.save(folder / "input.npy", image)
'

uv run --locked iree-compile artifacts/pixel-fp32/dbnet.mlir \
  --iree-input-type=stablehlo --iree-hal-target-device=vulkan \
  -o artifacts/pixel-fp32/dbnet-vulkan.vmfb
uv run --locked iree-compile artifacts/pixel-fp32/dbnet.mlir \
  --iree-input-type=stablehlo --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=generic \
  --iree-llvmcpu-target-triple=aarch64-none-linux-android29 \
  -o artifacts/pixel-fp32/dbnet-cpu.vmfb
adb push artifacts/pixel-fp32/dbnet-vulkan.vmfb artifacts/pixel-fp32/dbnet-cpu.vmfb \
  artifacts/pixel-fp32/input.npy /data/local/tmp/cs521-vulkan/
```

Collect outputs from both backends before timing. The exported function is
`main`. The phone benchmark fixture expects a `1 × 192 × 320` probability map.

```bash
adb shell 'cd /data/local/tmp/cs521-vulkan && ./iree-run-module \
  --device=vulkan --module=dbnet-vulkan.vmfb --function=main \
  --input=@input.npy --output=@gpu.npy'
adb shell 'cd /data/local/tmp/cs521-vulkan && ./iree-run-module \
  --device=local-task --module=dbnet-cpu.vmfb --function=main \
  --input=@input.npy --output=@cpu.npy'
adb pull /data/local/tmp/cs521-vulkan/gpu.npy artifacts/pixel-fp32/
adb pull /data/local/tmp/cs521-vulkan/cpu.npy artifacts/pixel-fp32/
```

Compare both outputs to the fixture with the APK’s `rtol=1e-4` and `atol=1e-4`.

```bash
uv run --locked python -c '
from pathlib import Path
import numpy as np

folder = Path("artifacts/pixel-fp32")
reference = np.fromfile(folder / "reference.f32", dtype="<f4").reshape(1, 192, 320)
for backend in ("cpu", "gpu"):
    actual = np.load(folder / f"{backend}.npy", allow_pickle=False)
    np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=1e-4, equal_nan=False, strict=True)
    print(f"{backend}: PASS")
'
```

Time both backends using the same runner and repetition settings. Alternate
the order across captures. Record the runner version, CPU worker settings,
device conditions, and compiler flags along with the JSON files.

```bash
adb shell 'cd /data/local/tmp/cs521-vulkan && ./iree-benchmark-module \
  --device=local-task --module=dbnet-cpu.vmfb --function=main --input=@input.npy \
  --benchmark_repetitions=5 --benchmark_format=json' > artifacts/pixel-fp32/cpu-timing.json
adb shell 'cd /data/local/tmp/cs521-vulkan && ./iree-benchmark-module \
  --device=vulkan --module=dbnet-vulkan.vmfb --function=main --input=@input.npy \
  --benchmark_repetitions=5 --benchmark_format=json' > artifacts/pixel-fp32/gpu-timing.json
```

The CLI repetitions summarize a different timing protocol from the original
APK’s 50 individual calls. Compare the two CLI runs with each other. The
fixture check assesses numerical agreement on one image. Labeled detection
quality is a separate measurement.

## 4. Capture traces after timing

Start a long Android System Tracing capture before one invocation of the
benchmark command and stop it after the command exits. Enable CPU scheduling
and frequency, plus any GPU activity tracks exposed by the device. Inspect
the `iree-benchmark-module` process and GPU activity during its run. For
fine-grained dispatch timing, check which device profiling modes the Android
runner and Vulkan driver support. Record trace runs separately from the latency
runs above so tracing overhead stays out of those measurements.

Keep the exported traces and timing files under `artifacts/` or `results/`.
The Google Tensor TPU has a separate LiteRT deployment and validation path.

- [IREE Android cross-compilation](https://iree.dev/building-from-source/android/)
- [IREE Vulkan deployment](https://iree.dev/guides/deployment-configurations/gpu-vulkan/)
- [IREE benchmarking](https://iree.dev/developers/performance/benchmarking/)
- [Perfetto GPU tracing](https://perfetto.dev/docs/data-sources/gpu)
- [Android System Tracing](https://developer.android.com/topic/performance/tracing/on-device)
- [LiteRT on Google Tensor](https://developers.google.com/edge/litert/next/tensor-sdk)
