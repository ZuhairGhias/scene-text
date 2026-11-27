# Fixture implementation verification — 2026-11-27 (historical 3.11 runtime)

Scope: source formerly distributed in a ZIP is now exposed directly; imported
fixture packs, pack-first selection with expandable cases, wrapping controls,
sequential per-case benchmarks, and batch exports.

## Host checks

- `python3 -m unittest discover -s tests -p 'test_*.py'` from the APK directory:
  5 tests passed, including multi-case packaging, invalid inputs/provenance/IDs,
  nonfinite values, duplicate identities, and preserving existing output.
- Compile Core.java with tests/CoreTest.java and run org.cs521.benchmark.CoreTest:
  PASS for timing statistics, numerical checks, ZIP traversal/size/extraction.
- `git diff --check`: passed.
- Repository-wide detector tests were attempted with the existing `.venv`:
  test_detector_evaluation could not import because optional `mmeval` is absent.
  No dependencies were installed or altered for this APK change.

## Android checks

Built with JDK 11, Android build-tools 33.0.1, and `tools/build.py --skip-native
--tests`. Existing ARM64/x86-64 native libraries were reused. This does not verify
a fresh native build or the pending IREE 3.13 runtime. JDK 22 produced a D8 internal
error; the documented JDK 11 build passed and its APK signature verified.

On emulator-5554, instrumentation explicitly reported PASS for addition-v1:

- fixture checksum/shape/finite-value/identity/path/extra-entry rejection;
- import cleanup and compatible/incompatible case classification;
- pack-level selection, select/clear, collapsed individual cases, individual
  deselection, disabled controls, and constrained-width measurement;
- two imported cases executed with numerical agreement and 50 samples each;
- batch export includes per-case JSON, Markdown and CSV, without aggregate latency;
- batch cancellation never reports COMPLETE;
- existing ABI/runtime/model-hash rejection, invalid VMFB handling, single-case
  execution/export and cancellation.

The new batch test was first run against the old service and failed because no
`cases` result existed, then passed after batch support was implemented. Packager
tests first failed with the new module missing and passed after implementation.

DBNet imported-pack integration also explicitly reported PASS. A pack generated
by tools/package_fixtures.py from the bundled input/reference loaded into the APK
without rebuilding or repackaging the model. Both the imported case and built-in
regression completed 10 warmups and 50 measurements with numerical agreement PASS.
The imported case recorded max absolute difference 3.21865e-6 and zero thresholded
pixel changes. These emulator checks establish execution and numerical agreement,
not physical-phone performance or labeled detection accuracy.

The normal non-test version 0.2.0 preview APK also built and verified successfully:
`dist/android_benchmark_apk-fixtures-preview.apk` (1,058,285 bytes), SHA-256
`db412f917524c98e7277c45c17362385f4593bbf365309c892126079db7bf4ed`.
It remains an ignored local build artifact. The committed handoff APK is unchanged.

## Release work identified at that checkpoint

Upgrade the compiler/runtime together to IREE 3.13, identify the exact matching
revision, add the named expected-compiler-revision constant and enforce it before
ZIP creation and at import. Rebuild native libraries and regenerate smoke/model
artifacts. Physical-device and x86-64 execution checks remain outstanding.
The preview APK from this work still embeds the existing 3.11 runtime.

The follow-up 3.13 migration is documented in MIGRATION_3_13.md; this record describes the earlier 0.2.0 build, not the migrated APK.
