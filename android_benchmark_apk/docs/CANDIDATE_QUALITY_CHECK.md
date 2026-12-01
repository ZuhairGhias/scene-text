# Paired DBNet candidate quality check

The benchmark APK now exports the probability map from its untimed correctness
invocation as `output.f32` for each DBNet case. The report records its SHA-256.
This does not change the existing numerical agreement threshold or timed work.
Use the map with `scripts/compare_candidate_maps.py` to inspect changed pixels,
matched boxes, and optional labeled precision/recall/F1.

For the built-in case, export reports from the FP32 and candidate bundles, then
extract their `output.f32` files into separate paths. Create a manifest with a
single case, using `assets/fixtures/metadata.json` for the metadata fields:

```json
{"cases": [{"id": "dbnet-small-v1", "fp32": "fp32.f32",
            "candidate": "candidate.f32",
            "metadata": {"input_shape": [1, 3, 192, 320],
                         "resized_hw": [192, 320],
                         "original_hw": [276, 460],
                         "scale_xy": [0.6956521739130435, 0.6956521739130435]}}]}
```

From the repository root:

```bash
.venv/bin/python scripts/compare_candidate_maps.py \
  --manifest /path/to/manifest.json --output /path/to/new-comparison.json
```

For a labeled diagnostic, prepare the pinned mini ICDAR2015 archive and official
checkpoint locally, then use `scripts/prepare_small_labeled_cases.py --output
results/new-labeled-part --offset 0 --limit 50`. Repeat with offset 50 for the
other half. The script verifies both hashes, preserves aspect ratio within the
APK's fixed 192x320 tensor, generates FP32 PyTorch references, and writes a
`pack-definition.json` and `labeled-manifest.json`. Package each pack with
`android_benchmark_apk/tools/package_fixtures.py`. Capture FP32 and candidate
maps on the same emulator, place them at the paths named by the labeled
manifest, then run the comparator. The optional `gt` entries trigger the
existing MMEval polygon metric at a fixed score threshold (0.5 by default).

The test APK has a debug-only capture mode for this purpose. Transfer a bundle
and fixture pack into the app's private `files/` directory, then run:

```bash
adb shell am instrument -w -e bundle test-knob0.zip \
  -e capture_pack test-mini-pack.zip -e capture_tag unique-fp32-tag \
  org.cs521.benchmark/.AppTests
```

Repeat with the candidate bundle and a distinct tag. Captures are saved under
`files/captures/<tag>/` in the test app and include a `capture.json` manifest
with hashes. The capture mode invokes each model once per case; it is a quality
check, not a latency benchmark. The standard APK benchmark remains the source
of timing samples.

The mini set is a **reduced-resolution sanity check**. Its absolute F1 is not
comparable to the published full-resolution ICDAR2015 result. Keep the score
threshold fixed between variants, and do not choose a quality budget after
seeing the candidate's test-set score.
