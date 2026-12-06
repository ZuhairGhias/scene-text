# Reproduce the CS 521 CPU experiment

The scripts use the archived CS 521 Pixel export and original project environment. In Ubuntu 24.04 WSL, start in the isolated experiment worktree.

```bash
cd ~/workspaces/cs521-dbnet-cpu-traces
P=experiments/cpu_dispatch
D=results/cpu_dispatch
B=../cs521-scene-text/.venv/bin
F=artifacts/cpu_dispatch/fixture
C311=~/.cache/uv/archive-v0/XopKQzUoNJQlKs01/iree/compiler/_mlir_libs/iree-compile
R311=~/.cache/uv/archive-v0/eQz0g_f2ElYnfJX-/iree/_runtime_libs/iree-benchmark-module
```

## Run a comparison

The existing host modules, original fixture, and two-worker setting are sufficient. Logical CPUs 0 and 2 are different physical cores on this Ryzen. Select two physical cores with `--cpus` when using another host. Run each timing experiment while the machine is otherwise idle.

```bash
"$B/python" "$P/measure.py" --modules "$D" --fixture "$F" --models stock stage4 stage4-phase --output "$D/my-paired.json"
"$B/python" "$P/cli_trial.py" --bin "$B/iree-benchmark-module" --modules "$D" --fixture "$F" --models stock stage4 stage4-phase --output "$D/my-native.json"
"$B/python" "$P/pipeline.py" --variants stock stage4 phase stage4-phase --output "$D/my-pipeline.json"
```

The paired runner rotates order, warms every module, and records individual full-inference times. The native runner creates a fresh process per model and round. The pipeline starts with a decoded image in memory, normalizes it, runs DBNet, and returns boxes in original image coordinates. Image decoding, camera handling, and rendering are outside this measurement.

## Inspect a CPU trace or rerun accuracy

```bash
"$B/python" "$P/trace.py" --bin "$B" --modules "$D" --fixture "$F" --models stock stage4 phase
"$B/python" "$P/quality.py" --fixture-dir "$F" --variants stage4 phase stage4-phase --workers 8 --count 500 --output "$D/my-quality.json"
```

Each trace includes an IREE profiling bundle, a JSONL event export, and dispatches ranked by elapsed time. The CPU local-task driver records per-dispatch durations under `host_execution_event`. Its `execute` span surrounds the dispatches. Adding both durations double-counts work. Use the uninstrumented trials for whole-model latency. The quality runner reads labeled images and frozen evaluation code from the original CS 521 checkout. It crops padding before box extraction. The pixel threshold is 0.30 and the region score threshold used for labeled evaluation is 0.50.

## Rebuild from the same source

```bash
"$B/python" "$P/build.py" --source "$F/android-knob0.mlir" --compiler "$B/iree-compile" --output results/my-cpu-build --models stock stage4 phase stage4-phase
"$B/python" "$P/android313.py" --fixture "$F" --results results/my-cpu-build --compiler "$B/iree-compile" --packager "$D/android313/package_model.py" stock stage4 phase stage4-phase
```

The builder verifies the original source hash, applies only the selected graph edits, and compiles each host variant with the same flags. The Android packager uses the compiler revision embedded in the existing APK. The generated source file is specific to the 192 × 320 Pixel export and FP32 weights. The graph rewrites are stored as source-level StableHLO transformations. The APK can be used as originally distributed.

## Reproduce the legacy 3.11 comparison

The legacy variant uses the stage-4 graph, `--iree-opt-data-tiling=true` and `--iree-llvmcpu-enable-ukernels=mmt4d`. To reproduce it locally:

```bash
"$B/python" "$P/cli_trial.py" --bin "$R311" --modules "$D/packed311" --fixture "$F" --models stock packed-stage4 --rounds 4 --output "$D/my-native-legacy.json"
```

The `android-legacy-3.11` folder in the Windows handoff contains the original stock bundle and this candidate for the earlier IREE 3.11 app.

## Reproduce on the Pixel 10 Pro

1. Use the supplied **Model Benchmark v0.3.0** APK. It contains IREE 3.13. Open the app and choose **Run built-in addition test**. Confirm **COMPLETE** and **agreement PASS**. If you use USB debugging, the install command from the Windows handoff folder is `adb install -r android/android_benchmark_apk.apk`.
2. Copy the ARM64 ZIPs in the handoff's `android` folder to Downloads on the phone. Keep the ZIPs intact. Choose **Import model bundle**, choose **dbnet-stock-arm64-v8a.zip**, and wait for **Compatible model ready**.
3. Leave the built-in DBNet reference selected. Choose **Run selected tests** and keep the app in the foreground. Confirm **COMPLETE** and **agreement PASS**, then choose **Export report ZIP**. Include the variant and run number in the filename.
4. Run stock, stage4, stage4, stock. Then compare stage4 with stage4-phase in the same order. Let the phone return to a similar thermal state before each run. The stock model is the same FP32 source graph recompiled for v0.3.0. Directly comparing these times against the November v0.1.0 run would mix two runtime revisions.
5. Each case uses two workers, ten warmups, and fifty timed invocations. Compare medians and p95 across exported runs. Each archive contains the raw samples, runtime revision, model and fixture hashes, and thermal information.

Codex authored the experimental transforms and runners and executed the host trials. The DBNet export, weights, benchmark fixture, evaluator, Android app, and original FP16 comparison came from the CS 521 project.
