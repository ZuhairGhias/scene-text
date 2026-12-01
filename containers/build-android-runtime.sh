#!/usr/bin/env bash
set -euo pipefail

IREE_COMMIT=e4a3b0405d7d23554da26403658d0e8c3c5ecf25
IREE_REPOSITORY=https://github.com/iree-org/iree.git
OUTPUT_DIR=${OUTPUT_DIR:-/workspace/out}
WORK_DIR=${WORK_DIR:-/workspace/work}
TARGET_ABIS=${TARGET_ABIS:-arm64-v8a,x86_64}
BUILD_JOBS=${BUILD_JOBS:-1}

case "$TARGET_ABIS" in
  arm64-v8a|x86_64|arm64-v8a,x86_64|x86_64,arm64-v8a) ;;
  *) echo "TARGET_ABIS must be arm64-v8a, x86_64, or both comma-separated" >&2; exit 2 ;;
esac
if [[ ! "$BUILD_JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "BUILD_JOBS must be a positive integer" >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR" "$WORK_DIR"
if [[ ! -d "$WORK_DIR/iree/.git" ]]; then
  git clone --filter=blob:none "$IREE_REPOSITORY" "$WORK_DIR/iree"
fi

git -C "$WORK_DIR/iree" fetch --depth 1 origin "$IREE_COMMIT"
git -C "$WORK_DIR/iree" checkout --detach "$IREE_COMMIT"
git -C "$WORK_DIR/iree" submodule update --init --depth 1 -- \
  third_party/benchmark \
  third_party/flatcc \
  third_party/googletest \
  third_party/hip-build-deps \
  third_party/hsa-runtime-headers \
  third_party/musl \
  third_party/printf \
  third_party/spirv_cross \
  third_party/tracy \
  third_party/vulkan_headers \
  third_party/webgpu-headers

SOURCE_DIR="$WORK_DIR/iree"
HOST_BUILD_DIR="$WORK_DIR/host-build"
cmake -S "$SOURCE_DIR" -B "$HOST_BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DIREE_BUILD_COMPILER=OFF \
  -DIREE_BUILD_TESTS=OFF \
  -DIREE_BUILD_SAMPLES=OFF \
  -DIREE_BUILD_PYTHON_BINDINGS=OFF \
  -DIREE_HAL_DRIVER_DEFAULTS=OFF \
  -DIREE_HAL_DRIVER_LOCAL_TASK=ON \
  -DIREE_HAL_DRIVER_LOCAL_SYNC=ON \
  -DIREE_HAL_DRIVER_VULKAN=OFF
cmake --build "$HOST_BUILD_DIR" --target iree-flatcc-cli iree-c-embed-data --parallel "$BUILD_JOBS"

IFS=',' read -ra abis <<< "$TARGET_ABIS"
for abi in "${abis[@]}"; do
  target_build_dir="$WORK_DIR/android-build-$abi"
  target_output_dir="$OUTPUT_DIR/$abi"
  cmake -S "$SOURCE_DIR" -B "$target_build_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI="$abi" \
    -DANDROID_PLATFORM=android-29 \
    -DIREE_HOST_BIN_DIR="$HOST_BUILD_DIR/tools" \
    -DIREE_BUILD_COMPILER=OFF \
    -DIREE_BUILD_TESTS=OFF \
    -DIREE_BUILD_SAMPLES=OFF \
    -DIREE_BUILD_PYTHON_BINDINGS=OFF \
    -DIREE_HAL_DRIVER_DEFAULTS=OFF \
    -DIREE_HAL_DRIVER_LOCAL_TASK=ON \
    -DIREE_HAL_DRIVER_LOCAL_SYNC=ON \
    -DIREE_HAL_DRIVER_VULKAN=ON
  cmake --build "$target_build_dir" \
    --target iree-run-module iree-benchmark-module --parallel "$BUILD_JOBS"
  mkdir -p "$target_output_dir"
  cp "$target_build_dir/tools/iree-run-module" "$target_output_dir/"
  cp "$target_build_dir/tools/iree-benchmark-module" "$target_output_dir/"
  (cd "$target_output_dir" && sha256sum iree-run-module iree-benchmark-module) \
    > "$target_output_dir/SHA256SUMS"
  printf 'IREE_COMMIT=%s\nNDK_VERSION=25.1.8937393\nANDROID_ABI=%s\nANDROID_PLATFORM=android-29\n' \
    "$IREE_COMMIT" "$abi" > "$target_output_dir/build-info.txt"
done
