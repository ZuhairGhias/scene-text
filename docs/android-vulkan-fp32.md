# Android Vulkan FP32 benchmark

Compare the stock DBNet graph on the Pixel using IREE's Android CPU and Vulkan
drivers. The CLI checks the original Android fixture before collecting latency.
It runs Perfetto separately.

## 1. Build the Android IREE tools

From the repository root, run `uv sync --locked`. Use an IREE source checkout
at `v3.13.0` with its submodules initialized. The host compiler is pinned to
the same version. Use CMake, Ninja, and an Android NDK for your build host.
Set `IREE_SRC` and `ANDROID_NDK` to absolute paths to the checkout and NDK.

```bash
uv run --locked iree-compile --version
git -C "$IREE_SRC" rev-parse HEAD

cmake -S "$IREE_SRC" -B artifacts/iree-android-vulkan -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 \
  -DANDROID_STL=c++_static -DCMAKE_BUILD_TYPE=Release -DIREE_BUILD_COMPILER=OFF \
  -DIREE_BUILD_TESTS=OFF -DIREE_BUILD_SAMPLES=OFF \
  -DIREE_BUILD_BENCHMARKS=ON -DIREE_HAL_DRIVER_VULKAN=ON \
  -DIREE_HAL_DRIVER_LOCAL_TASK=ON
cmake --build artifacts/iree-android-vulkan --target iree-run-module iree-benchmark-module
```

Use ADB from the same environment that runs the Python CLI so host file paths
work in `adb push` and `adb pull`. You can build the Android binaries in Linux
or WSL and then use them from Windows with Windows ADB. Pass `--tools-dir`
to select a different directory containing the two Android binaries.

## 2. Check Vulkan on the Pixel

Unlock the phone, enable USB debugging, and approve the laptop's ADB prompt.
If multiple devices are attached, set `ANDROID_SERIAL` for the Pixel.

```bash
adb devices
uv run --locked python scripts/android_fp32.py smoke
```

The smoke command reuses the repository's addition/ReLU test, lists the
phone's Vulkan devices, and verifies the expected output `[[0, 1, 0, 8]]`.
Save the IREE error if this fails. Check that the runner was built with
Vulkan and that the checkout revision matches the compiler before debugging
DBNet. Use `--adb` to select an ADB executable outside your PATH.

## 3. Prepare and compare FP32 DBNet

Use the source ZIP linked from [the Android benchmark PR](https://github.com/ZuhairGhias/cs521-scene-text/pull/3).
Set `APK_SOURCE_ZIP` to its local path before running the commands below.
The benchmark reads and verifies fixture `dbnet-small-v1` inside the ZIP.

```bash
(cd models && sh download_model.sh)
uv run --locked python approxmlir/convert_weights.py
uv run --locked python scripts/android_fp32.py prepare "$APK_SOURCE_ZIP"
```

Set `PREPARED` to the directory printed by `prepare`. It contains a shared
StableHLO export of the original JAX FP32 forward pass, an Android ARM64 CPU
VMFB, a Vulkan VMFB, the input and reference, and their provenance. The CPU
target uses generic ARM64. The Vulkan target uses IREE v3.13.0's default Android baseline profile.

```bash
uv run --locked python scripts/android_fp32.py benchmark --prepared "$PREPARED"
```

The benchmark saves each backend's probability map and checks it against the
PyTorch reference with `rtol=1e-4` and `atol=1e-4`, the APK's tolerances.
If either backend fails, inspect the outputs in the printed artifacts directory
before continuing. If both pass, the command records the runner's latency
JSON using the same repetition settings. Use `--gpu-first` on a second run
to reverse backend order. Record power and thermal conditions when comparing.

Compare the CPU and Vulkan CLI results with each other. The original APK timed
50 individual calls under a different protocol. The fixture check covers one
image. Measure labeled ICDAR 2015 precision, recall, and F1 separately before
drawing a conclusion about detection quality.

## 4. Capture Perfetto separately

```bash
uv run --locked python scripts/android_fp32.py trace --prepared "$PREPARED" --backend vulkan
uv run --locked python scripts/android_fp32.py trace --prepared "$PREPARED" --backend cpu
```

Each command records a 20-second system trace around one inference, including
module startup and output collection. Open the printed `.pftrace` file in the
[Perfetto UI](https://ui.perfetto.dev/). Start with CPU scheduling and frequency,
then look for GPU frequency and render/compute stages where the phone exposes
them. The script saves the device's Perfetto data-source list and includes any
registered GPU render-stage sources. Use `--duration` if inference exceeds the
recording window. The capture's GPU visibility depends on the device driver.

Keep generated outputs under `artifacts/android-fp32/`. Google Tensor TPU
deployment and validation are a separate experiment using LiteRT.

- [IREE Android cross-compilation](https://iree.dev/building-from-source/android/)
- [IREE Vulkan deployment](https://iree.dev/guides/deployment-configurations/gpu-vulkan/)
- [IREE benchmarking](https://iree.dev/developers/performance/benchmarking/)
- [Perfetto GPU tracing](https://perfetto.dev/docs/data-sources/gpu)
- [LiteRT on Google Tensor](https://developers.google.com/edge/litert/next/tensor-sdk)
