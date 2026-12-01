# Android runtime builder

This container builds IREE `iree-run-module` and `iree-benchmark-module` for
Android `arm64-v8a` and `x86_64`. It uses the same IREE commit, NDK version,
API level, and runtime drivers recorded in the local Android setup. It uses
Ninja 1.11.1.4 because the locally used 1.12.1 is not on PyPI. It does
not package the Python detector, compiled DBNet model, or Android emulator.

Requirements: Docker with a running daemon, network access during the first
build/run, and sufficient disk space for the NDK, IREE source, and two builds.
The image runs as Linux AMD64; on ARM hosts Docker may emulate that architecture
and builds can take considerably longer.

From the repository root:

```bash
docker build --platform linux/amd64 -f containers/android-builder.Dockerfile -t cs521-android-builder .
docker run --rm --platform linux/amd64 -v "$(pwd)/android-output:/workspace/out" cs521-android-builder
```

In PowerShell, use `${PWD}/android-output:/workspace/out` for the volume value.
The outputs are `android-output/arm64-v8a/` and `android-output/x86_64/`.
Each contains both executables, hashes, and `build-info.txt`. To build only one
ABI, add `-e TARGET_ABIS=arm64-v8a` or `-e TARGET_ABIS=x86_64` before the image
name. Builds use one worker by default to limit memory use; `-e BUILD_JOBS=4`
uses four workers if your machine has sufficient memory. `WORK_DIR` and
`OUTPUT_DIR` may be set to change paths inside the
container; mount those directories if you want their contents after it exits.

Only push the executables matching your device's ABI to Android. Run `adb shell
getprop ro.product.cpu.abi` on the host to check. The emulator and ADB run on
the host, not inside this image. See `../scripts/smoke_test.py` for the existing
host compiler smoke test and the project README for detector workflows.

The IREE checkout and CMake build trees are created inside the container at
`/workspace/work` and are discarded unless that directory is mounted. The
Docker base image is locked by digest. Debian packages are resolved from live
Bookworm repositories, so this is a pinned toolchain recipe, not a byte-for-byte
reproducible image.
