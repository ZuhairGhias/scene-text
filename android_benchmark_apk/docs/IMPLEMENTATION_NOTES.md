# Implementation decisions

Approved scope: importable VMFB bundles, pinned CPU IREE runtime, built-in addition/DBNet fixture, two workers, 10 warmups/50 measurements, numerical agreement distinct from detection quality, offline APK, Markdown/JSON export.

- Standalone directory requested by user: no changes to `cs521-scene-text`.
- Java platform UI and manual SDK build replace the proposed Kotlin/Gradle scaffold. This avoids adding network dependencies and uses the installed API 33 toolchain. Native execution remains JNI plus IREE as designed.
- Runtime execution is a private secondary app process, not an Android isolated-UID service (which would lose direct access to imported files). This protects UI availability after a native crash; it is not a security sandbox for untrusted native code.
- Import bounds and CPU-generic-only policy reduce accidental incompatibility; declared target features cannot prove a malicious model is safe.
- No timing aggregates for incomplete runs. Finite numerical mismatch permits timing with a conspicuous agreement FAIL; invalid/non-finite output stops the run.
- Default APK uses a local development signing key and targets API 33; internal sideload distribution only. New Android versions/16 KiB devices require additional physical-device validation.
- Original repository and upstream source are read-only inputs; native build outputs stay under this directory.

Verification observations and any limitations are recorded in `VERIFICATION.md` when testing is complete.
