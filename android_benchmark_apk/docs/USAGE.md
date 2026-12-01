# Using the Android benchmark

The phone runs compiled models with preprocessed tensors. Python and the compiler
are used on your development computer, not installed on the phone. The app does
not open JPEGs, preprocess images, train models, or calculate labeled detection F1.

## 1. Install and check the app

Run commands from `android_benchmark_apk/`. Connect an Android API 29+ device with
USB debugging enabled, or start an emulator. Find its serial and ABI:

```bash
adb devices
adb -s DEVICE_SERIAL shell getprop ro.product.cpu.abi
adb -s DEVICE_SERIAL install -r dist/android_benchmark_apk.apk
```

Open **Model Benchmark**, then **Run built-in addition test**. Require both
**COMPLETE** and **agreement PASS**. This checks the embedded runtime and smoke
module before loading a large model. An ARM64 phone requires an `arm64-v8a` model;
an x86-64 emulator requires an `x86_64` model. The universal APK contains both
runtime libraries, but model bundles target only one ABI each.

Use the same private signing key for updates. If Android rejects an update with
a signature mismatch, obtain an APK signed with the existing key or export your
reports before uninstalling: uninstalling removes private imports and history.

## 2. Import the model

Copy a model ZIP matching the installed APK's runtime revision and device ABI to
the device, for example:

```bash
adb -s DEVICE_SERIAL push bundles/dbnet-small-fp32-arm64-v8a.zip /sdcard/Download/
```

Choose **Import model bundle**, browse to Downloads, and select that ZIP. Wait
for **Compatible model ready**. The selected name and variant appear above the
controls. Importing another model switches the active model; it also resets test
selection to the built-in reference. The app keeps its own copy, so editing the
original ZIP does not update an imported model: import the new bundle again.

After a runtime upgrade, regenerate and re-import old model bundles using the
matching compiler. Changing a manifest revision cannot convert existing bytecode.
The packager and APK reject a missing or different compiler revision.

## 3. Prepare a test pack on your computer

A fixture is an exact input tensor plus a trusted baseline reference output. A
pack collects one or more fixtures for import and selection. For DBNet, prepare
one float32 input `[1,3,192,320]` and reference `[1,192,320]` per case, with the
same preprocessing and model semantics as the `dbnet-small-v1` contract.

Convert existing NumPy arrays to raw little-endian float32 in an environment with
NumPy already installed (the packager itself needs only standard Python):

```python
from pathlib import Path
import numpy as np

out = Path('my-fixtures')
out.mkdir(exist_ok=True)
x = np.load('/path/to/input.npy', allow_pickle=False)
y = np.load('/path/to/reference.npy', allow_pickle=False)
if y.shape == (192, 320):
    y = y[None, :, :]
assert x.shape == (1, 3, 192, 320) and y.shape == (1, 192, 320)
assert x.dtype == np.float32 and y.dtype == np.float32
assert np.isfinite(x).all() and np.isfinite(y).all()
(out / 'scene-input.f32').write_bytes(np.asarray(x, dtype='<f4', order='C').tobytes())
(out / 'scene-reference.f32').write_bytes(np.asarray(y, dtype='<f4', order='C').tobytes())
```

Use the JSON definition in [FIXTURE_PACKS.md](FIXTURE_PACKS.md), saved beside these
files, with `inputs: ["scene-input.f32"]` and
`reference: "scene-reference.f32"`. Add an entry per case. Fill provenance with
the actual image/source hash, baseline revision/checkpoint hash, and preprocessing.
Do not use the candidate model's output as its own reference.

```bash
python3 tools/package_fixtures.py my-fixtures/definition.json \
  --output my-fixtures/street-scenes-v1.zip
adb -s DEVICE_SERIAL push my-fixtures/street-scenes-v1.zip /sdcard/Download/
```

Use a fresh versioned pack ID and case ID when changing data or provenance.
Re-importing an existing pack ID is rejected rather than silently replacing it.
Choose a new output filename too: the packager never overwrites an existing ZIP.
Renaming `.npy` to `.f32` does not convert a tensor.

## 4. Select packs, then optionally individual tests

Choose **Import test pack** and select the fixture ZIP. Model ZIPs and fixture
ZIPs are different formats and use different import buttons. The app validates
all cases before accepting the pack. Imports persist across app restarts.

The main selection level is the pack. Check its name to select all compatible
cases, or use **Select all / clear all**. The count beside its name shows the
number selected. Selecting an imported case turns off **Built-in reference case**;
checking the built-in case clears imported selections.

For a subset, expand **Choose individual tests**, change the case checkboxes, and
collapse with **Hide individual tests**. Packs without cases compatible with the
selected model are hidden. If a newly imported pack is not visible, verify the
model and pack declare the same semantic contract, not just equal tensor shapes.

Select 1–64 cases in a batch. With no tests selected, running is disabled.
Selection and imports are locked during a run. Text wraps within the available
width and controls grow vertically; scroll to reach controls on smaller screens.

## 5. Run and interpret results

Choose **Run selected tests**. Keep the app in the foreground and avoid competing
workloads. Each case runs sequentially with its own correctness invocation,
10 warmups and 50 measured invocations. There is no aggregate latency across cases.
The model and tensors are prepared outside the timed invocation.

**COMPLETE** means all measurements for that case finished. **agreement PASS**
means outputs met the fixed numerical tolerance. A completed case with agreement
FAIL is not an accepted optimization. Compare baseline and candidate only with
identical input/reference hashes, device, runtime, worker count, and preset.
These numerical checks do not establish labeled detection precision/recall/F1.

**Cancel run** or leaving the app requests cancellation. Remaining cases stop;
completed case results remain available. A process crash or timeout is recorded
as interrupted, and samples since the last save may be lost. Incomplete cases
have no latency summary.

## 6. Export and share

Choose **Export report ZIP**, select a destination, and transfer that file back
to your computer. A single DBNet case exports `results.json`, `report.md`,
`samples.csv`, and `output.f32`; the last file is the correctness-invocation
probability map in little-endian float32 `[1,192,320]` order. Its SHA-256 is in
`results.json`. Addition cases have no probability map. An imported batch exports top-level batch JSON/Markdown plus
`cases/1/`, `cases/2/`, etc., each containing those three files. The JSON records
case/pack identity, actual tensor hashes, model compilation provenance, device,
completion, agreement, and samples. CSV contains individual invocation timings.
DBNet case folders also contain `output.f32`. This capture is outside the timed
invocations, so the benchmark timing boundary is unchanged.

Export each run before starting another if you need easy access through the UI:
the screen exposes the latest result, not a history browser. Keep the matching
model/fixture definitions and raw reports with your experiment records.

## Common problems

| Symptom | Action |
| --- | --- |
| Compiler/runtime revision mismatch | Use the exact compiler pinned by this APK, recompile, regenerate the compilation record, and repackage. Do not edit only the revision label. |
| Wrong ABI | Compile/package for the ABI printed by `getprop ro.product.cpu.abi`. |
| Pack not displayed | Import/select a compatible model; compare its contract with each case's contract. |
| Duplicate pack ID | Give changed packs a new versioned ID. |
| Hash, size, shape, or nonfinite error | Recreate raw tensors from the trusted source and regenerate the ZIP; do not edit hashes to suppress an error. |
| Run disabled | Select a model and at least one test, and wait for imports/runs to finish. |
| COMPLETE with agreement FAIL | Inspect per-case errors against the trusted baseline; do not relax tolerances after observing a failure. |
| JDK/D8 build failure | Set `JAVA_HOME` to the JDK 13 home, then verify `"$JAVA_HOME/bin/java" -version`; keep Android build-tools 33.0.1. |

Build instructions are in the [README](../README.md); the exact fixture format is
in [FIXTURE_PACKS.md](FIXTURE_PACKS.md), and model format in
[BUNDLE_FORMAT.md](BUNDLE_FORMAT.md).
