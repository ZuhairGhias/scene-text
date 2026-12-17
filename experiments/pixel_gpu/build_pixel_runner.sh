#!/usr/bin/env bash
# Run with Bash on Linux/WSL. ANDROID_NDK_HOME points to Android NDK r27c.
set -eu
root=$(git rev-parse --show-toplevel)
src="$root/third_party/iree"
build="$root/artifacts/pixel-runner-build"
git -C "$root" submodule update --init --depth 1 third_party/iree
git -C "$src" submodule update --init --depth 1 third_party/{benchmark,flatcc,vulkan_headers}

# Apply our two cache operations to a build copy so the pinned checkout stays clean.
mkdir -p "$build/source"
tar -C "$src" --exclude=.git -cf - . | tar -C "$build/source" -xf -
patch -d "$build/source/runtime/src/iree" -p1 < "$root/experiments/pixel_gpu/runtime-flush.patch"

common=(-DCMAKE_BUILD_TYPE=Release -DIREE_BUILD_COMPILER=OFF -DIREE_BUILD_TESTS=OFF
        -DIREE_BUILD_SAMPLES=OFF -DIREE_BUILD_PYTHON_BINDINGS=OFF
        -DIREE_HAL_DRIVER_DEFAULTS=OFF -DIREE_ENABLE_CPUINFO=OFF)
cmake -S "$build/source" -B "$build/host" "${common[@]}"
cmake --build "$build/host" --parallel 4 --target iree-flatcc-cli iree-c-embed-data

cmake -S "$build/source" -B "$build/android" "${common[@]}" \
  -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to the NDK r27c directory}/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DANDROID_STL=c++_static \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-z,max-page-size=16384" \
  -DIREE_HOST_BIN_DIR="$build/host/tools" -DIREE_BUILD_BENCHMARKS=ON \
  -DIREE_HAL_DRIVER_LOCAL_TASK=ON -DIREE_HAL_DRIVER_VULKAN=ON \
  -DIREE_HAL_EXECUTABLE_LOADER_DEFAULTS=OFF -DIREE_HAL_EXECUTABLE_LOADER_EMBEDDED_ELF=ON
cmake --build "$build/android" --parallel 4 --target iree-benchmark-module iree-run-module
echo "$build/android/tools/iree-benchmark-module"
