# android_benchmark_apk

A small, offline Android app for running repeatable IREE CPU benchmarks on a phone or emulator. Teammates import a compiled model bundle, run a fixed input/reference check, measure latency, and export a readable report with raw samples. The APK contains the runtime and test fixtures; DBNet weights are distributed separately.

The app supports built-in addition and DBNet cases plus importable test packs with pack-level selection and expandable individual cases. It targets Android API 29+ and includes ARM64/x86-64 native libraries. Execution has been verified on an API 33 ARM64 emulator; physical phones and x86-64 execution remain unverified. See [verification records](docs/VERIFICATION_3_13.md).

The build is self-contained in this repository’s `android_benchmark_apk/` directory. Running the APK needs no compiler, Python, Docker, or development environment on the phone.

See [changes by version](docs/CHANGES.md) and the [detailed usage guide](docs/USAGE.md).
For paired FP32/candidate detection checks, see the [quality-check workflow](docs/CANDIDATE_QUALITY_CHECK.md).

## Choose the instructions you need

| Goal | What you need | Rebuild APK? |
| --- | --- | --- |
| Run the supplied benchmark | APK + matching DBNet bundle; see **Install and use** | No |
| Compare another compatible DBNet model | Matching compiler/exported model + packager; see **Change a model without rebuilding the APK** | No |
| Import or select new input/reference cases | [Fixture pack guide](docs/FIXTURE_PACKS.md) | No |
| Add shapes or model interfaces | Source changes; see **Different shapes, interfaces, or multiple test cases** | Yes |

Source, tests, build scripts, licenses, and required assets are tracked directly here.
Run development commands from this directory. The source ZIP is retired. Build
outputs, signing keys, model bundles, and external toolchains are not source.
Version 0.3.0 uses IREE 3.13.0, JDK 13 for builds, importable packs, and strict
compiler revision checks. Old 3.11 model bundles must be recompiled and re-imported.
The expected compiler/runtime revision is `89ece87b89852100c0a4ac3d515e14842d090967`.
See [migration and build instructions](docs/MIGRATION_3_13.md).

See [Importable test packs](docs/FIXTURE_PACKS.md) for selection, file format,
compatibility, and per-case exports.

Shell examples use Bash on macOS/Linux. On Windows, use a Linux build environment such as WSL with Linux toolchains; the current build script is not validated for native PowerShell. Use host Android tools for device access. Replace `DEVICE_SERIAL` with a value from `adb devices`.

## Install and use

1. Install `dist/android_benchmark_apk.apk` on Android API 29+ and run **Run built-in addition test**. Require COMPLETE and agreement PASS.
2. Transfer the model ZIP for your device ABI and choose **Import model bundle**.
3. Use the built-in reference, or choose **Import test pack** and select compatible packs. **Select all / clear all** operates per pack; **Choose individual tests** expands case checkboxes for a subset.
4. Choose **Run selected tests** and keep the app in the foreground. Every case gets its own correctness check, 10 warmups and 50 measured invocations.
5. Choose **Export report ZIP**. Batches contain per-case reports and raw samples, without combined timing statistics.

See the [step-by-step usage guide](docs/USAGE.md) for install/transfer commands,
NumPy conversion, pack creation, selection rules, cancellation, exports, and troubleshooting.

The app needs no network, camera, or broad storage permissions. Model loading executes native compiled code: only import bundles from trusted teammates. Format checks and hashes detect incompatibility/corruption; they do not establish trust.

## What is measured

Preset `cpu-2w-10warmup-50measure-v1`: one correctness invocation, ten warmups, fifty individual synchronous IREE invocations, two unpinned CPU worker threads. Timings use a native monotonic clock. The caller thread and runtime helper activity are not counted as extra configured workers.

Inputs are prepared before timing. Model loading, prior-output release, preprocessing, output readback/comparison, and UI rendering are outside the timing boundary. Internal invocation allocations remain included. p95 uses nearest rank. Output allocation and execution behavior can differ from the CLI; use equivalent invocation settings and inspect differences before interpreting speedups.

DBNet fixture: float32 `[1,3,192,320]` input and `[1,192,320]` output. Numerical agreement requires `abs(actual-reference) <= 1e-4 + 1e-4*abs(reference)`. Non-finite or wrongly shaped outputs fail execution. Finite outputs outside tolerance can finish timing, but agreement remains FAIL. Addition requires exact output `[11,22,33,44]`.

These numerical fixture checks do not measure detection precision, recall, or F1. It does not implement preprocessing/postprocessing timings or PyTorch block rankings. Compare runs only on the same device, fixture, runtime, and preset. Thermal state is recorded before/after; it cannot prove constant clocks throughout a run.

Cancellation is checked between invocations. Leaving the foreground requests cancellation. A stalled operation exceeding 120 seconds or cancellation that cannot finish within three seconds terminates the benchmark process. Such runs are incomplete; abrupt termination can lose samples since the last persistent record. The UI lives in a different process.

## Files

- `src/org/cs521/benchmark/`: Android UI, bundle validator, worker service, report writer, fixtures, native bridge, and portable validation/statistics.
- `native/`: CMake integration and JNI IREE session/invocation code.
- `assets/fixtures/`: preprocessed DBNet input, expected probability map, metadata and addition source.
- `assets/smoke/<abi>/`: compiled addition modules and manifests.
- `tools/build.py`: APK build/sign/verify using installed Android tools; no Gradle or third-party Android UI libraries.
- `tools/package_model.py`: compiled model bundle packager.
- `tools/package_fixtures.py`: validated input/reference pack creator.
- `tests/CoreTest.java`: portable unit tests.
- `tests/android/`: debug-only on-device integration tests, excluded from the distributable APK.
- `bundles/`: separate model downloads; not part of APK.
- `dist/`: installable APK and SHA-256 checksum.
- `build/`: intermediates, native symbols, development signing key, and logs. Do not share this directory or commit it.

## Build prerequisites

Use Python 3, JDK **13**, Android SDK platform 33 and build-tools **33.0.1**, NDK **25.1.8937393/r25b**, CMake **3.26+**, and Ninja. Set JAVA_HOME to your JDK 13 home; installing it alone does not switch the active build toolchain. Build scripts use standard SDK command-line tools instead of requiring Gradle downloads.

Obtain IREE source revision `89ece87b89852100c0a4ac3d515e14842d090967`, with its runtime submodules initialized. Build matching host `iree-flatcc-cli` and `iree-c-embed-data` first. This project's build does not fetch dependencies or modify the IREE source checkout. Existing sibling setup paths may be reused read-only. The compiler is needed separately to regenerate models/smoke modules, not for normal APK packaging.

Set these variables for your own machine:

```bash
export JAVA_HOME=/path/to/jdk-13
export ANDROID_SDK_ROOT=/path/to/android-sdk
export ANDROID_NDK=/path/to/android-ndk-r25b
export IREE_SOURCE_DIR=/path/to/pinned-iree-source
export IREE_HOST_BIN_DIR=/path/to/host-build/tools
export PATH=/path/to/ninja-directory:$PATH
python3 tools/build.py
```

Default ABIs: `arm64-v8a,x86_64`. Use `--abis arm64-v8a` for an ARM64-only APK. `--skip-native` reuses libraries only when their recorded revision, ABI, and SHA-256 match the current build pin; missing/stale records require a full build. Native builds use two jobs by default (`BUILD_JOBS` overrides). Native libraries use static libc++ and 16 KiB linker alignment; actual newer-device compatibility still requires device testing.

The build creates `build/development.keystore` once and reuses it. Preserve it privately if teammates should install future updates without uninstalling. Its standard development password is not suitable for public release signing. Dependency/base-image reproducibility is outside this APK builder; use the pinned runtime/container workflow for obtaining source/toolchains.

## Change a model without rebuilding the APK

Use this path for a baseline or optimized DBNet model that still implements the **same test interface**. The app imports a compiled IREE `.vmfb` inside a ZIP; it does not load PyTorch `.pth`, ONNX, TFLite, or raw MLIR files directly.

### 1. Check the interface

| Requirement | Existing DBNet test |
| --- | --- |
| Runtime/compiler revision | `89ece87b89852100c0a4ac3d515e14842d090967` |
| Entry point | `module.dbnet` |
| Input | One float32 tensor, `[1, 3, 192, 320]` |
| Output | One float32 tensor, `[1, 192, 320]` |
| Fixture ID | `dbnet-small-v1` |
| Backend | CPU `local-task` |
| Target | `arm64-v8a` or `x86_64`, compiled separately, generic CPU |

Internal lower precision is allowed if the external interface stays float32. Preserve the model's input normalization, channel order, and output meaning. Merely matching the shape is not enough. A different model with a different expected output needs its own fixture/reference as described below.

### 2. Compile the candidate for the device

If you already have a compatible VMFB and its compilation record, skip to packaging. Otherwise, use an already-exported, compatible IREE input MLIR file. Model export from PyTorch/ONNX is a separate upstream step, not supplied by this APK project. The large DBNet source MLIR and weights are not included in the source ZIP.

Use the matching `iree-compile` on your build machine. Check `iree-compile --version` for the full pinned revision before compiling. The following is the ARM64 configuration used for the supplied baseline:

```bash
mkdir -p build/candidate
iree-compile /path/to/candidate.mlir \
  --iree-hal-target-backends=llvm-cpu \
  --iree-llvmcpu-target-triple=aarch64-none-linux-android29 \
  --iree-llvmcpu-target-cpu=generic \
  -o build/candidate/model.vmfb
```

For x86-64, change the triple to `x86_64-none-linux-android29`, use a separate output directory, and package with `--abi x86_64`. Do not use `--iree-llvmcpu-target-cpu=host`: the build machine is not necessarily the Android device.

Record the actual compilation in `build/candidate/compilation-settings.json`. For the command above:

```json
{
  "compiler_revision": "89ece87b89852100c0a4ac3d515e14842d090967",
  "source_mlir_sha256": "REPLACE_WITH_SHA256_OF_THE_ACTUAL_INPUT_MLIR",
  "flags": [
    "--iree-hal-target-backends=llvm-cpu",
    "--iree-llvmcpu-target-triple=aarch64-none-linux-android29",
    "--iree-llvmcpu-target-cpu=generic"
  ]
}
```

Calculate the input hash with:

```bash
python3 -c "import hashlib; from pathlib import Path; print(hashlib.sha256(Path('/path/to/candidate.mlir').read_bytes()).hexdigest())"
```

Include any additional flags or transformations actually used. The packager requires compiler_revision to exactly match the top-level EXPECTED_COMPILER_REVISION constant in tools/package_model.py before creating the output directory or ZIP. It does not independently infer the compiler from bytecode, verify other provenance claims, or compile the model.

### 3. Package, import, and compare

```bash
python3 tools/package_model.py build/candidate/model.vmfb \
  --abi arm64-v8a --name 'DBNet candidate' --variant candidate \
  --fixture dbnet-small-v1 \
  --compilation-json build/candidate/compilation-settings.json \
  --output bundles/candidate-arm64-v8a.zip
```

The output ZIP contains exactly `manifest.json` and `model.vmfb`. The script calculates the model hash and refuses to overwrite an existing ZIP; choose a new filename for each candidate. See [the bundle contract](docs/BUNDLE_FORMAT.md) for the complete manifest.

Copy the ZIP to the phone, choose **Import model bundle**, run the benchmark, and export its report. Run the baseline on the same phone with the same fixture and preset. Require COMPLETE and inspect numerical agreement separately. A completed timing run with agreement FAIL is not an accepted optimization. Do not replace the reference with the candidate's own output to make a comparison pass.

The already-installed APK keeps its own copy of each imported bundle. Changing a ZIP on your computer or phone does not update that copy: import the new ZIP again.

## Change a built-in test fixture (developer-only alternative)

For normal test swapping use [importable packs](docs/FIXTURE_PACKS.md); no rebuild is needed. The following changes the APK’s built-in fallback only.

A **fixture** is the fixed input tensor plus the expected output from a trusted reference. It is stored inside the APK. The app ships one addition fixture and one DBNet fixture and also imports compatible preprocessed cases in packs. Raw image datasets are not decoded by the APK.

The simplest supported development change is to replace the DBNet test image while retaining its current shapes. This requires an APK rebuild and a new fixture ID. The steps below describe that replacement, not a feature already available in the GUI.

### 1. Prepare a trusted input and reference

Outside the app, preprocess the new image using the baseline model's existing resize/padding, RGB/channel order, and normalization. Save:

- `input.npy`: float32 `[1, 3, 192, 320]`, the exact preprocessed tensor passed to the model.
- `reference.npy`: float32 `[1, 192, 320]`, the baseline's probability map for that exact tensor, before box extraction. The existing Mac reference saves this as `[192, 320]`; the conversion below restores the leading size-one dimension.

Use a trusted baseline implementation for the reference, not the optimization under evaluation. Preserve the baseline model/checkpoint identity, image source/hash, and preprocessing settings. No raw JPEG decoder or preprocessing pipeline runs in this APK.

### 2. Convert to the app's binary format

Run this example in a Python environment with NumPy installed. Replace the two input paths. It creates staged assets under `build/new-fixture/` so you can inspect them before replacing the built-in fixture.

```python
from pathlib import Path
import hashlib
import json
import numpy as np

input_array = np.load('/path/to/input.npy', allow_pickle=False)
reference_array = np.load('/path/to/reference.npy', allow_pickle=False)
if reference_array.shape == (192, 320):
    reference_array = reference_array[None, :, :]
assert input_array.shape == (1, 3, 192, 320)
assert reference_array.shape == (1, 192, 320)
assert input_array.dtype == np.float32
assert reference_array.dtype == np.float32
assert np.isfinite(input_array).all() and np.isfinite(reference_array).all()

out = Path('build/new-fixture')
out.mkdir(parents=True, exist_ok=True)
for name, array in [('input', input_array), ('reference', reference_array)]:
    out.joinpath(name + '.f32').write_bytes(
        np.asarray(array, dtype='<f4', order='C').tobytes(order='C')
    )

metadata = {
    'fixture_id': 'dbnet-small-v2',
    'input_shape': list(input_array.shape),
    'output_shape': list(reference_array.shape),
    'dtype': 'float32',
    'byte_order': 'little-endian',
    'layout': 'C order; input NCHW',
    'source_image': 'FILL IN source and image hash',
    'reference_model': 'FILL IN baseline revision and checkpoint hash',
    'preprocessing': 'FILL IN resize, padding, channel order and normalization',
}
for name in ['input', 'reference']:
    metadata[name + '_sha256'] = hashlib.sha256(
        out.joinpath(name + '.f32').read_bytes()
    ).hexdigest()
out.joinpath('metadata.json').write_text(json.dumps(metadata, indent=2))
```

Fill in the provenance fields before distributing the result. Expected raw file sizes are **737,280 bytes** for `input.f32` and **245,760 bytes** for `reference.f32`. These files contain only contiguous little-endian float32 values, with no `.npy` header. Renaming a `.npy` file to `.f32` does not convert it.

### 3. Replace and version the fixture consistently

Preserve the old assets if you need to reproduce the previous benchmark, then make these edits in your development copy:

| File | Required change |
| --- | --- |
| `assets/fixtures/input.f32` | Replace with the staged input |
| `assets/fixtures/reference.f32` | Replace with the staged baseline output |
| `assets/fixtures/metadata.json` | Replace with the new provenance and raw-file hashes |
| `src/org/cs521/benchmark/Fixtures.java` | Change the `DBNET` fixture ID from `dbnet-small-v1` to `dbnet-small-v2` |
| `tools/package_model.py` | Update every supported DBNet fixture ID occurrence: the validation list, default, and CLI choices |
| `docs/BUNDLE_FORMAT.md`, `README.md` | Document the new fixture ID, provenance, and expected behavior |
| `AndroidManifest.xml` and `BenchmarkService.java` | Increase the app version/code and its reported `app_version` together |

For this same-shape replacement, `ModelBundle.java` and the benchmark service already use `Fixtures.DBNET`; their interface logic can stay as it is. Regenerate both baseline and candidate ZIPs with `--fixture dbnet-small-v2`. If model semantics/shapes are unchanged, the existing VMFB can be repackaged without recompiling it.

Old `dbnet-small-v1` bundles will intentionally be rejected by the updated app. Re-import the new bundles after installation. Do not keep the old ID while silently changing the test input. Reports store the fixture ID and hashes; currently the app reads DBNet hashes from `metadata.json`, so updating the metadata is essential.

### 4. Build and validate the changed APK

Follow **Build prerequisites** above, then run the host and on-device checks in **Tests** below. On a fresh source checkout, perform a full native build. If only Java/assets changed and both native libraries already exist locally, `--skip-native` can reuse them:

```bash
python3 tools/build.py --tests
adb -s DEVICE_SERIAL install -r dist/android_benchmark_apk-tests.apk
adb -s DEVICE_SERIAL shell am instrument -w org.cs521.benchmark/.AppTests
```

Run the DBNet integration command in **Tests** with the newly packaged baseline bundle, then test the candidate. Require the baseline to complete all 50 measurements and pass numerical agreement. Also check malformed/incompatible bundles are rejected and cancellation does not produce a successful summary.

Finally build and install the normal APK:

```bash
python3 tools/build.py
adb -s DEVICE_SERIAL install -r dist/android_benchmark_apk.apk
```

Keep the same signing key to update an existing installation. A rebuild on another machine creates a different development key unless you supply the existing one privately; Android will reject that update. Uninstalling the old app allows a different key but removes its private imported models and run history, so export needed reports first.

### Different shapes, interfaces, or multiple test cases

These are code extensions, not just asset replacements:

| Intended change | Places to update together |
| --- | --- |
| Different DBNet resolution | `Fixtures.java` input/output shapes and element counts; matching dimensions in `tools/package_model.py`; assets/metadata; compile a matching VMFB; test shape checks and execution |
| Different entry point or input count | Allowed interface in `ModelBundle.java`; fixture inputs in `Fixtures.java`; packager manifest; native interface if needed |
| Non-float32 data or multiple outputs | `ModelBundle.java`, packager, JNI bridge, and `native/benchmark.cc`; native output reading currently requires exactly one float32 output |
| Inputs with different shapes | Extend the JNI input contract: it currently applies one shared shape to every input |
| Several same-contract fixtures | Import a fixture pack; no rebuild needed |
| Benchmark a selected test set | Select packs or expand individual tests; each case runs and exports separately |

Each selected case gets its own warmup and measurement session. Report each case separately before any dataset aggregate; do not mix 50 repeats of one image with one pass over 50 different images as if they measured the same workload. Each reference must correspond to its own exact input. Labeled precision/recall/F1 still requires a separate evaluation pipeline.

## Change the benchmark preset

Warmups, repetitions, workers, and tolerances are currently code settings, not editable GUI fields or manifest options.

- **Warmups/repetitions:** change the loops, sample-array sizing, progress messages, preset ID, and completion bookkeeping in `BenchmarkService.java`; keep `MainActivity.java` labels and instrumentation assertions consistent.
- **CPU workers:** change `iree_task_topology_initialize_from_group_count(2, ...)` in `native/benchmark.cc`, rebuild the native libraries, and update the service metadata, UI labels, and `Reports.java` description.
- **Numerical tolerances:** change the fixture comparison policy in `BenchmarkService.java` and report text/tests together. `Core.java` also contains the 0.3 probability-map threshold used for the pixel-change diagnostic. Do not relax acceptance criteria after seeing a candidate fail.
- **Versioning:** assign a new preset ID and app version when measurement behavior changes. Old and new presets are not directly interchangeable comparisons.

## Tests

Run the JVM checks, Python packager tests, and on-device integration tests:

```bash
mkdir -p build/tests
"$JAVA_HOME/bin/javac" -d build/tests src/org/cs521/benchmark/Core.java tests/CoreTest.java
"$JAVA_HOME/bin/java" -cp build/tests org.cs521.benchmark.CoreTest
python3 -m unittest discover -s tests -p 'test_*.py'
python3 tools/build.py --tests
adb -s DEVICE_SERIAL install -r dist/android_benchmark_apk-tests.apk
adb -s DEVICE_SERIAL shell am instrument -w org.cs521.benchmark/.AppTests
```

The test APK includes debug-only instrumentation and is not the teammate download. For the DBNet integration suite, transfer a bundle to private test storage and run:

```bash
cat bundles/dbnet-small-fp32-arm64-v8a.zip | \
  adb -s DEVICE_SERIAL shell 'run-as org.cs521.benchmark sh -c "cat > files/test-dbnet.zip"'
adb -s DEVICE_SERIAL shell am instrument -w \
  -e bundle test-dbnet.zip org.cs521.benchmark/.AppTests
```

After changing the fixture, substitute the new baseline bundle path in the transfer command above. The private destination filename `test-dbnet.zip` can stay unchanged.

Require explicit PASS output; `adb` returning zero alone does not prove instrumentation passed. DBNet runs can take several minutes on an emulator. Install the normal APK afterward.

## Attribution

IREE is Apache-2.0 with LLVM exceptions; see `licenses/IREE-LICENSE.txt`. Runtime dependencies retain their accompanying license notices. The DBNet checkpoint and demo-derived fixture originate from MMOCR v1.0.1, Apache-2.0; see `licenses/MMOCR-LICENSE.txt` and `assets/fixtures/metadata.json` for URLs, checkpoint/image hashes, and preprocessing provenance. The fixture was generated from the existing small Mac PyTorch reference. No labeled dataset is bundled. App implementation was prepared with AI assistance; retain course-required assistance records.
