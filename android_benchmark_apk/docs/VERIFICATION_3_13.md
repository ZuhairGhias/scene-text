# IREE 3.13 / JDK 13 verification — 2026-11-27

## Version and build evidence

- PyPI compiler/runtime: 3.13.0; compiler reports
  `3.13.0rc20261016 @ 89ece87b89852100c0a4ac3d515e14842d090967`.
- Official v3.13.0 source tag resolves to the same full revision.
- JDK: Azul Zulu OpenJDK 13.0.14+5, native macOS ARM64. Download SHA-256 verified
  against the vendor metadata:
  `302553ba18e031736a89df61ca212e265d56f211e293531a7cd27d3663325a2f`.
- CMake 4.5.0, NDK r25b/25.1.8937393, Android platform 33/build-tools 33.0.1.
- Host generators and both ARM64/x86-64 native runtime libraries were built from
  the pinned source and submodules. No 3.11 runtime library was reused.
- Smoke modules for both ABIs and DBNet bundles for both ABIs were recompiled.
- Normal and instrumentation APKs built with JDK 13 and signature verification
  passed. App version is 0.3.0 / version code 3.
- The initial native compile exposed a changed device-creation signature. JNI
  now creates the required async I/O pool using the upstream embedding pattern.
  The two-worker task executor and timing preset are retained.

## Tests completed

- APK Python suite: **10 tests passed**, covering fixtures, compiler-record
  rejection before output creation, preservation of existing output, native
  revision/ABI/hash checks, and matching Java/smoke assets.
- Portable JVM CoreTest under JDK 13: **PASS**, including statistics, numerical
  checks and ZIP extraction limits.
- Project detector/evaluation suite: **14 tests passed** using the locked optional
  evaluation group. The earlier missing-mmeval blocker is resolved in this
  environment without changing the lockfile's optional dependency versions.
- Project ONNX → MLIR → IREE CPU smoke: **PASS** with compiler/runtime 3.13.0.
- ARM64 API 33 emulator instrumentation: **addition PASS**, including missing,
  non-string, empty, old and version-only compiler-record rejection with expected
  revision in errors; existing ABI/runtime/hash checks; fixture import/selection;
  two-case execution and per-case exports; single/batch cancellation.
- DBNet imported pack: **PASS**, 10 warmups and 50 measurements, maximum absolute
  output difference 3.337860107421875e-6, zero thresholded-pixel changes. The pack
  was unchanged from the earlier runtime and loaded with the recompiled model.
- Built-in DBNet regression: **PASS**, including 50 measurements, numerical
  agreement, runtime/compiler/ABI/hash validation, and export. The overall
  instrumentation suite explicitly reported PASS for dbnet-small-v1.

## Artifact consistency

Both ABI model bundles were checked for matching compiler/runtime revisions, ABI,
and VMFB SHA-256. The distribution APK was checked to contain the newly built
libraries for both ABIs. APK SHA-256:
`188de32fb0b15310723919580cc32fee745adc11a558beb63ce1806002955301`.
The lockfile also passes `uv lock --check --offline`.

## Interpretation and remaining limits

The emulator tests verify execution and numerical agreement, not physical-phone
performance or labeled detection accuracy. x86-64 libraries and bytecode compile,
but x86-64 device execution has not been tested. Newer Android/16 KiB device
compatibility needs physical-device validation. Historical 3.11 verification is
preserved separately in VERIFICATION.md and must not be relabeled as 3.13 evidence.

The expected revision is a declared provenance check, not independent proof of
which compiler generated arbitrary supplied bytecode. Native tests remain needed.
