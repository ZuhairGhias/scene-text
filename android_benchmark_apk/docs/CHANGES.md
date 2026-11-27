# Android benchmark changes

## 0.3.0 — IREE 3.13 and JDK 13

- Compiler and runtime pins move together to IREE 3.13.0 source revision
  `89ece87b89852100c0a4ac3d515e14842d090967`; the project lockfile and environment
  use compiler/runtime 3.13.0.
- JNI device initialization creates the async I/O pool required by the new API,
  while retaining the two-worker task executor and existing measurement preset.
- Smoke bytecode for ARM64 and x86-64 and DBNet model bundles are recompiled with
  the matching compiler. Old 3.11 bytecode is not relabeled.
- `EXPECTED_COMPILER_REVISION` is a top-level constant in `tools/package_model.py`.
  Missing, malformed or different compiler records fail before creating a ZIP or
  its parent directory. The error names the expected and supplied revisions.
- The APK performs the same compiler-record check when importing bundles made by
  any tool. The runtime manifest pin must match too.
- Native builds produce revision/ABI/hash records. `--skip-native` rejects stale,
  changed, or unrecorded libraries. Java and smoke asset pins are checked as well.
- Build instructions target JDK 13 with Java 8-compatible Android bytecode.
- A detailed [usage guide](USAGE.md) covers installation, transfer commands,
  fixture preparation, pack selection, runs, exports and troubleshooting.
- [Migration instructions](MIGRATION_3_13.md) describe fresh source/host builds,
  regeneration, compatibility and the process for future revision changes.

## 0.2.0 — source and importable test packs

- Source, tests, native build files, licenses and required assets are directly
  tracked in Git. The source ZIP is retired; generated build/toolchain files and
  private signing keys remain ignored.
- `tools/package_fixtures.py` packages trusted preprocessed input/reference pairs.
  It verifies sizes and finite values, records hashes and metadata, and refuses
  invalid identities, duplicate cases or existing output files.
- The APK imports packs without rebuilding. The model interface contract is
  independent of the actual selected fixture identity.
- Packs are the main selection level, with select/clear controls. Individual
  cases stay collapsed until requested. Incompatible packs are hidden.
- Controls use available width, wrap labels, and grow vertically above minimum
  touch heights. Selection and imports are locked during a run.
- Selected cases execute sequentially, each with a correctness check, 10 warmups
  and 50 measurements. Results record actual tensor hashes and case provenance.
- Batch exports preserve independent JSON, Markdown and CSV results per case;
  there is no misleading combined latency. Cancellation stops remaining cases.
- Python, JVM and emulator tests cover pack validation, selection, execution,
  export, cancellation and DBNet numerical agreement.

See the verification documents for actual tested platforms and remaining limits.
No changes were made to AGENTS.md. User-requested milestone commits exclude
unrelated local changes; merging and pushing remain separate actions.
