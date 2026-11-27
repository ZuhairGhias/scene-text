# Implementation decisions

The APK source is maintained directly in this repository. The source ZIP was retired.

- Java platform UI and manual SDK build use JDK 13, Android API 33 tools and Java 8-compatible output. Native execution uses JNI and IREE 3.13.0 CPU local-task.
- Models and fixtures are separate imports. A model's legacy fixture_id identifies its semantic interface contract; a selected case has its own pack/case identity and actual tensor hashes.
- Packs are the primary selection level. Individual cases are collapsed by default. Controls fill available width, wrap text, and grow above their minimum touch heights.
- Cases run sequentially, each with a correctness check, 10 warmups and 50 measurements at two workers. Reports retain each case independently and never combine different-case latencies.
- Execution completion and numerical agreement are separate. Finite mismatch permits timing with agreement FAIL. Invalid/nonfinite output stops execution. Incomplete cases have no summary statistics.
- The service runs in a private secondary app process to keep the UI available after native failure. It is not a security sandbox for untrusted compiled models.
- The compiler revision constant is EXPECTED_COMPILER_REVISION in tools/package_model.py. The builder imports it; Java's matching pin and smoke assets are checked before packaging. Model packager and importer reject missing/mismatched compiler records.
- Native reuse requires revision/ABI/hash build provenance. Full builds use the matching source and host generators. Old bytecode and libraries are rebuilt, never relabeled.
- Imported packs are immutable by ID. Changed inputs/references/provenance need new versioned IDs. Hashes detect corruption but do not authenticate a pack or prove model semantics.
- Signing keys, downloaded toolchains and intermediate builds stay ignored. The APK is internally sideloaded; physical phones, x86-64 execution and newer-device compatibility require separate validation.

See USAGE.md for the user workflow, MIGRATION_3_13.md for rebuilding, and the verification records for actual test evidence.
