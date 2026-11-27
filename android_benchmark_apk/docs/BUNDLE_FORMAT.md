# Bundle contract, version 1

A ZIP with exactly two root entries: `manifest.json` (UTF-8 JSON, <=64 KiB) and `model.vmfb` (nonempty, <=128 MiB). Directory entries and other files are rejected. No paths are extracted from arbitrary entry names. Imported files are copied into app-private storage; originals are unchanged.

Example for the small DBNet fixture:

```json
{
  "format_version": 1,
  "name": "DBNet small FP32",
  "variant": "fp32",
  "runtime_revision": "89ece87b89852100c0a4ac3d515e14842d090967",
  "target_abi": "arm64-v8a",
  "cpu_target": "generic",
  "entry_point": "module.dbnet",
  "fixture_id": "dbnet-small-v1",
  "input_count": 1,
  "input_shape": [1, 3, 192, 320],
  "output_shape": [1, 192, 320],
  "input_dtype": "float32",
  "output_dtype": "float32",
  "model_sha256": "<64 lowercase hex characters calculated from model.vmfb>",
  "compilation_settings": {
    "compiler_revision": "89ece87b89852100c0a4ac3d515e14842d090967",
    "source_mlir_sha256": "<source hash>",
    "flags": ["--iree-hal-target-backends=llvm-cpu", "--iree-llvmcpu-target-triple=aarch64-none-linux-android29", "--iree-llvmcpu-target-cpu=generic"]
  }
}
```

The alternative ABI is `x86_64`; compile a different VMFB for it. Addition uses fixture `addition-v1`, entry `module.add`, two inputs of shape `[4]`, and output shape `[4]`. Input and reference tensors come from the built-in case or a separately imported fixture pack, never from the model bundle. The legacy fixture_id is the compatibility contract; selected case identity is recorded separately. See FIXTURE_PACKS.md. Precision candidates must preserve the float32 interface.

Names/variants and other required text fields must be nonempty and at most 256 characters. Compilation settings must be an object containing compiler_revision as a string exactly matching the pinned runtime revision. Both the packager and APK enforce this; missing or mismatched values report the expected revision. Other compilation settings are recorded, not independently reconstructed from the compiled binary. An ABI or runtime match in the manifest is an initial compatibility check, not proof that the model will execute. The first invocation validates runtime loading and actual output shape/dtype/finiteness.

Report states: RUNNING (persistent marker only), COMPLETE (all 50 measurements), CANCELLED (cooperative cancellation), INTERRUPTED (process/lifecycle/timeout interruption), FAILED (validation/inference error). Execution and numerical agreement are separate fields. COMPLETE plus agreement FAIL must not be interpreted as an accepted optimization.

Statistics are only emitted for COMPLETE runs. Timing units are milliseconds, samples are individual synchronous calls, and p95 is sample `ceil(0.95*n)` in sorted order. ZIP export includes report.md, results.json, and samples.csv. Partial raw samples may be available after cooperative cancellation, but no latency summary is provided.
