# IREE 3.13 / JDK 13 build and migration

The APK and Python compiler/runtime target **IREE 3.13.0**, release source commit
`89ece87b89852100c0a4ac3d515e14842d090967`. The PyPI compiler reports
`3.13.0rc20261016 @ 89ece87b89852100c0a4ac3d515e14842d090967`; that is the compiler
promoted to the 3.13.0 release, not a different pin. Compare the full commit hash.

The build uses **JDK 13**, Android platform 33, build-tools 33.0.1, NDK r25b,
CMake 3.26+ and Ninja (this migration uses CMake 4.5.0). Android still receives Java 8-compatible bytecode via
`javac --release 8`; JDK 13 is the host toolchain version, not the minimum Android
version. The minimum Android API remains 29. The JNI bridge now creates the async I/O
pool required by the 3.13 CPU device API, following the pinned upstream embedding
sample. The task executor still has two workers; runtime helper threads are not
counted as additional benchmark workers.

## Update an existing checkout

1. From the repository root, run `uv sync --locked` using Python 3.12. The lockfile
   pins compiler/runtime 3.13.0 and preserves other dependency versions.
2. Set `JAVA_HOME` to the **home** inside your installed JDK 13 (on macOS typically
   `SomeJDK.jdk/Contents/Home`). Check `"$JAVA_HOME/bin/java" -version` and
   `"$JAVA_HOME/bin/javac" -version`; both must report 13.
3. Obtain the pinned IREE runtime source and build its host generators, below.
4. Perform a full native APK build for both ABIs. Do not reuse 3.11 libraries.
5. Recompile models with `.venv/bin/iree-compile` from the updated environment,
   record the actual revision/flags/source hash, and package fresh model ZIPs.
   The repository handoff includes the ARM64 bundle; x86-64 bundles are generated
   locally and remain ignored build artifacts.
6. Install the new APK, run addition smoke, and import the new model ZIPs.
   Compatible fixture packs remain usable because their float32 contracts and
   data have not changed. Old imported models intentionally fail validation.

## Prepare runtime source and host generators

Commands below run from `android_benchmark_apk/`. Build artifacts stay ignored.
Use a new directory if an older checkout/build already occupies these paths.

```bash
mkdir -p build/toolchains
git clone --depth 1 --branch v3.13.0 https://github.com/iree-org/iree.git build/toolchains/iree-3.13
export IREE_SOURCE_DIR="$PWD/build/toolchains/iree-3.13"
git -C "$IREE_SOURCE_DIR" rev-parse HEAD
# Must print 89ece87b89852100c0a4ac3d515e14842d090967
git -C "$IREE_SOURCE_DIR" submodule update --init --depth 1 -- \
  third_party/benchmark third_party/flatcc third_party/googletest \
  third_party/hip-build-deps third_party/hsa-runtime-headers third_party/musl \
  third_party/spirv_cross third_party/tracy third_party/vulkan_headers \
  third_party/webgpu-headers
cmake -S "$IREE_SOURCE_DIR" -B build/host-3.13 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DIREE_BUILD_COMPILER=OFF -DIREE_BUILD_TESTS=OFF \
  -DIREE_BUILD_SAMPLES=OFF -DIREE_BUILD_PYTHON_BINDINGS=OFF \
  -DIREE_HAL_DRIVER_DEFAULTS=OFF -DIREE_HAL_DRIVER_LOCAL_TASK=ON \
  -DIREE_HAL_DRIVER_LOCAL_SYNC=ON -DIREE_HAL_DRIVER_VULKAN=OFF
cmake --build build/host-3.13 --target iree-flatcc-cli iree-c-embed-data --parallel 2
export IREE_HOST_BIN_DIR="$PWD/build/host-3.13/tools"
export JAVA_HOME=/path/to/jdk-13/home
export ANDROID_SDK_ROOT=/path/to/android-sdk
export ANDROID_NDK=/path/to/android-ndk-r25b
python3 tools/build.py
```

The source revision is checked before compiling. Successful native builds write
`build/native-<abi>/runtime-build.json` containing the runtime revision, ABI and
library SHA-256. `--skip-native` verifies those values before packaging. It rejects
an old library copied into the build tree, a missing record, a different ABI, or a
library modified after its recorded build. This record is build provenance, not
a signature or independent attestation.

Existing committed smoke modules have been regenerated with the matching compiler;
if changing the pin again, regenerate them using [FIXTURE_PACKS.md](FIXTURE_PACKS.md).
`tools/build.py` also checks their revisions and hashes and the Java runtime pin.
Keep the private development signing key to preserve install-update compatibility.

## Compiler records and future updates

`tools/package_model.py` defines **EXPECTED_COMPILER_REVISION** near the top.
`tools/build.py` imports that value for the native build pin. The APK's
`Fixtures.REVISION` must agree; the build validates this alignment.

A compilation record must be a JSON object with `compiler_revision` exactly equal
to the full expected hash. Missing, empty, non-string, abbreviated, version-only,
or different values fail before the model ZIP or its parent directory is created.
Errors name both expected and supplied revisions. Existing outputs are preserved.
The APK repeats this check for imported bundles, including bundles created by
other tooling. A correct manifest still does not prove that the VMFB was compiled
as claimed; native execution and numerical tests remain necessary.

Changing the constant alone does not upgrade a runtime. For a future migration,
update the compiler lock, source pin and Java constant, rebuild native libraries,
regenerate smoke modules and model bundles, then rerun host and device tests.
Never relabel old artifacts. Historical 3.11 reports remain valid records of those
runs but cannot be compared as if they used the 3.13 runtime.

The sibling legacy Android setup and uncommitted container experiments are not
modified by this APK migration. Use the pinned instructions here for this APK;
old setup scripts may still target 3.11.

## References

- [IREE 3.13.0 release](https://github.com/iree-org/iree/releases/tag/v3.13.0)
- [Pinned source](https://github.com/iree-org/iree/tree/89ece87b89852100c0a4ac3d515e14842d090967)
- [Azul JDK installation](https://docs.azul.com/core/install/macos.html)
