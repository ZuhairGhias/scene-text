# Importable test packs

Import a model, then use **Import test pack**. Select the pack to run all compatible
cases. **Select all / clear all** changes that pack; **Choose individual tests**
expands the lower-level checkboxes. Individual cases are hidden initially. New
imports persist across restarts; selection resets to the built-in reference when
switching models. Select at most 64 cases in one batch. Import and selection are
locked during execution. Controls fill the available width, wrap text, and grow
vertically with a minimum touch height.

Each selected case receives its own correctness check, 10 warmups and 50 measured
invocations. Cases execute sequentially. Agreement FAIL remains separate from
execution COMPLETE. Cancellation or execution failure stops the remaining batch.
Export contains a batch results.json/report.md and numbered cases/<n>/ directories,
each with results.json, report.md and samples.csv. There is no aggregate latency.
The built-in case retains the original single-case export format.

## Build a pack without rebuilding the APK

Prepare contiguous little-endian float32 raw tensors (not NPY headers). Generate
the reference with the trusted baseline, not the candidate optimization. Create a
JSON definition with tensor paths relative to the definition file:

```json
{
  "pack_id": "street-scenes-v1",
  "name": "Street scenes",
  "fixtures": [{
    "id": "scene-001-v1",
    "name": "Street sign",
    "contract": "dbnet-small-v1",
    "inputs": ["scene-001-input.f32"],
    "reference": "scene-001-reference.f32",
    "provenance": {
      "source": "Image source and SHA-256",
      "reference_model": "Trusted baseline revision and checkpoint SHA-256",
      "preprocessing": "Exact resize, RGB normalization, padding, and layout"
    }
  }]
}
```

Run from this APK directory:

```bash
python3 tools/package_fixtures.py /path/to/definition.json --output /path/to/tests.zip
```

The tool checks sizes and finite values, calculates hashes, and adds shape/dtype
metadata. It validates before creating the ZIP and refuses existing output files.
No Python third-party dependencies are required. For NPY conversion, use the array
conversion example in the README, retaining each input/reference pair together.

## Compatibility and identity

`dbnet-small-v1` means the existing MMOCR DBNet/ResNet18/FPNC baseline semantic
contract, one float32 NCHW [1,3,192,320] input and [1,192,320] probability-map output,
with the existing baseline RGB normalization and preprocessing. `addition-v1`
means two float32 [4] inputs and one [4] sum output. External float32 interfaces
must be preserved by precision candidates. No dynamic shapes or arbitrary entry
points are introduced.

The model bundle's legacy `fixture_id` now acts as this compatibility contract.
The actual selected case ID, pack ID, contract, provenance, and hashes of the
loaded tensors are recorded independently in each run. Matching contracts are
assertions by the pack/model authors; shape checks cannot prove semantic identity.

Use new versioned case/pack IDs when inputs, references, or provenance change.
The app refuses an already-imported pack ID instead of replacing it. The original
import stays unchanged. Multiple packs may contain the same case ID; the pair
(pack_id, case_id) identifies a case. A batch cannot select the same pair twice.

## Wire format and validation

A flat ZIP has exactly manifest.json plus the tensor files it names. Manifest
format_version is 1, with pack_id, name, and fixtures. Every fixture has id, name,
contract, dtype, input_shape, output_shape, inputs (filenames), input_sha256 (one
hash per input), reference, reference_sha256, and provenance. See packager output
for a full manifest. IDs use ASCII letters/digits, dot, underscore and hyphen,
start with a letter/digit, and contain at most 64 characters. Tensor names are
unique across a pack. Files cannot be shared between cases in this format.

Limits: 1–64 cases, manifest at most 64 KiB, expanded ZIP at most 128 MiB, tensor
sizes fixed by contract. Directories, traversal, duplicate ZIP entries, extra
files, missing files, wrong hashes, wrong dimensions, unsupported contracts,
non-float32 data, and NaN/Infinity are rejected. Failed imports are removed.
References remain numerical checks, not labeled detection-quality evaluation.

## Reproduce the built-in smoke modules

Use the compiler matching the current runtime pin (the 3.13 migration is pending):

```bash
iree-compile assets/fixtures/add.mlir --iree-hal-target-backends=llvm-cpu \
  --iree-llvmcpu-target-triple=aarch64-none-linux-android29 \
  --iree-llvmcpu-target-cpu=generic -o assets/smoke/arm64-v8a/add.vmfb
iree-compile assets/fixtures/add.mlir --iree-hal-target-backends=llvm-cpu \
  --iree-llvmcpu-target-triple=x86_64-none-linux-android29 \
  --iree-llvmcpu-target-cpu=generic -o assets/smoke/x86_64/add.vmfb
```

Regenerate each smoke manifest using tools/package_model.py with
`--fixture addition-v1`, the matching ABI, and a compilation record containing
the exact compiler revision and flags. Copy manifest.json from that generated
bundle beside the corresponding add.vmfb. Do not change a revision label to make
a model compiled by a different version appear compatible.
