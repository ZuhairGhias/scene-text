# Importable fixtures implementation plan

Goal: expose APK source and select imported fixture cases without rebuilding.
Architecture: flat ZIP packs contain manifest.json and named float32 tensors. Each case declares a versioned compatibility contract (existing dbnet-small-v1 or addition-v1), immutable ID, provenance, shapes and hashes. Model fixture_id remains the legacy compatibility contract; reports record actual case identity independently. A service executes selected cases sequentially, exporting individual results without aggregate timings.

User authorized implementation and testing on November 27; IREE 3.13 migration and compiler revision enforcement are deferred together. Existing 3.11 runtime must not be relabeled. Work stays in the APK subtree on mobile_benchmark; unrelated local edits preserved. No commits or delegation requested.

- [x] Expose archived sources, omit archive junk and generated verification outputs; remove obsolete source ZIP and update build documentation.
- [x] Write failing packager tests for multi-case round trip, malformed metadata, nonfinite/wrong-sized tensors, duplicate identities, and no output on rejection. Implement tools/package_fixtures.py with standard library only.
- [x] Write Android tests for pack import, integrity/compatibility rejection, and sequential per-case execution/export/cancellation. Implement FixturePack.java with bounded flat extraction and exact entry-set validation.
- [x] Wire individual checkboxes and per-pack select/clear controls; persist imports, snapshot selection at start, block changes during run. Extend service and reports for batches while retaining single-run smoke compatibility.
- [x] Run Python/JVM checks, compile Java, build test APK using existing native libraries, run Android instrumentation when a device is available. Document precisely what was verified.

Review focus: path traversal and ZIP expansion; duplicate identities; reference mismatch and finite values; stale selection when model changes; cancelled batches must not report completion or aggregate latency. Imported content is versioned and immutable. Contract declarations are provenance assertions, not independent proof of model semantics.

Ruling: user requested pack-first UI with lower-level case selection and wrapping controls. Implemented collapsed case lists and full-width, wrap-content controls. No runtime revision changes in this pass.

Completed: host APK tests and emulator addition/imported-DBNet suites pass; normal preview built. Repository detector suite blocked by missing optional mmeval. Native rebuild and IREE 3.13 migration remain deferred. Implementation committed as f96743a following user instruction to commit completed tasks.
