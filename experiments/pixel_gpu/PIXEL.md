# Capture the original FP32 detector on a Pixel

[Before and after dispatch timings](figures/dispatch-comparison.png) and [DBNet architecture](figures/dbnet-model.png) are separate Matplotlib figures. Run `python experiments/pixel_gpu/figures/plot.py` to regenerate both. The two CSV files contain inference 3 from the Pixel captures `baseline-20261208-231824` and `direct-20261209-163710`, sorted by command index. Labels follow the architecture in `approxmlir/dbnet_jax.py`.

Run the commands from the repository root. Requirements are Python 3, Android platform-tools (adb), and an authorized Pixel 10 Pro. This uses the Android build of IREE's command-line benchmark. The earlier benchmark APK runs on the CPU. Both workflows use the same tracked input and PyTorch reference.

1. From the [Pixel FP32 release](https://github.com/ZuhairGhias/cs521-scene-text/releases/tag/pixel-fp32-v1), save `iree-benchmark-module`, `baseline.vmfb`, and `direct.vmfb` under `artifacts/pixel/` in this checkout. The baseline is the original FP32 graph compiled with IREE's built-in im2col and corrected Vulkan launch dimensions.
2. Run `adb devices -l` and look for your Pixel marked `device`.
3. Capture five inferences. The script stages the runner, model and tracked fixture over ADB, invokes the Vulkan driver, checks the returned probabilities and removes the temporary phone files.

   ```sh
   python experiments/pixel_gpu/pixel.py profile artifacts/pixel/baseline.vmfb --runner artifacts/pixel/iree-benchmark-module --out results/baseline-trace
   ```

4. Inspect `results/baseline-trace/dispatches.ireeprof`. To decode the individual kernel timestamps, use the matching host `iree-profile` (IREE revision `89ece87b89852100c0a4ac3d515e14842d090967`). Run this in the checkout with the tool on PATH:

   ```sh
   iree-profile export --format=ireeperf-jsonl --output=results/baseline-trace/events.jsonl results/baseline-trace/dispatches.ireeprof
   python experiments/pixel_gpu/show_dispatches.py results/baseline-trace/events.jsonl
   ```

The table ranks the third inference by GPU duration. The figure illustrates a single inference with a timestamp anomaly in the baseline. Use the [matched traces](results/upsampling/trace.json) for the timing comparison. Capture and decode the direct model the same way, using a new output directory. Compare the final dispatches.

## Time the detector

Use `benchmark` to collect wall-clock measurements without GPU profiling. For the standalone protocol run baseline, direct, direct, baseline in separate processes, giving each call a new output directory. For example:

```sh
python experiments/pixel_gpu/pixel.py benchmark artifacts/pixel/direct.vmfb --runner artifacts/pixel/iree-benchmark-module --out results/direct-1
```

Each output directory retains the benchmark JSON and FP32 probability map. The fixture is one image. The 500-image evaluation is separate.

## Asset identity

| Release file | SHA-256 |
| --- | --- |
| iree-benchmark-module | 14c8572693dd1a1d447205782bf6764057f3b1c830956588464e48c430ef10b7 |
| baseline.vmfb | 98bed287f0d010265a8bd2fe52752886f827d46a185cf7caeb8d2fe7ef6c492f |
| direct.vmfb | fd95de45da87b2f7293f96a065dac7f430ee2826255fc2401a374e2d2116053a |

The Android runner includes the [mapped-buffer cache fix](runtime-flush.patch) used in the original captures. The release models are the measured builds. Source rebuilds can have different binary hashes.

## Android runner source

The project tracks IREE at commit `89ece87b89852100c0a4ac3d515e14842d090967` as the [third_party/iree](../../third_party/iree) Git submodule. The benchmark entry point is [tools/iree-benchmark-module-main.cc](https://github.com/iree-org/iree/blob/89ece87b89852100c0a4ac3d515e14842d090967/tools/iree-benchmark-module-main.cc#L1114). The local change applied to that source is [runtime-flush.patch](runtime-flush.patch).

To **read** the source in a new checkout, run `git submodule update --init --depth 1 third_party/iree` from the repository root. To **build** the CLI on Linux or WSL, use Bash, Git, tar, patch, CMake, Make, a host C/C++ compiler and Android NDK r27c. Set `ANDROID_NDK_HOME` to the NDK directory and run:

```sh
bash experiments/pixel_gpu/build_pixel_runner.sh
```

The [build script](build_pixel_runner.sh) checks out IREE's pinned FlatCC, Google Benchmark and Vulkan-Headers sources, applies the cache patch to a build copy, builds the host code generators and cross-compiles the arm64 Vulkan executable. To profile with your build, pass `--runner artifacts/pixel-runner-build/android/tools/iree-benchmark-module` to `pixel.py`. The release checksum above identifies the published binary; toolchain and link settings can affect rebuild hashes.
