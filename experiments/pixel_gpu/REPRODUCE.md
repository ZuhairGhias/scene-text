# Reproduce the Pixel GPU measurements

Read the [findings](RESULTS.md) for the result of each comparison. This note identifies the exact inputs, binaries, measurement boundaries and evidence for the December 4, 2026 session.

## Device, model and control

| Item | Recorded configuration |
| --- | --- |
| Device | Physical Pixel 10 Pro, Tensor G5, PowerVR D-Series DXT-48-1536 MC1, Vulkan 1.4.317, PowerVR driver 25.3@6908880 |
| Model and input | Pretrained MMOCR DBNet ResNet-18/FPNC, batch one, NCHW `1 × 3 × 192 × 320`, FP32 output map `192 × 320` |
| Compiler | IREE 3.13.0rc20261016 at `89ece87b89852100c0a4ac3d515e14842d090967`, `--iree-hal-target-backends=vulkan-spirv --iree-global-opt-use-im2col-for-convs` at the default optimization level |
| Runtime | Native Android IREE Vulkan runtime with mapped-memory flush and invalidation, launched over ADB. The run records identify the physical GPU and contain the runtime and module SHA-256 hashes. |
| Control | `pixel-next/legal320/stock.vmfb`, SHA-256 `98bed287f0d010265a8bd2fe52752886f827d46a185cf7caeb8d2fe7ef6c492f` |
| Candidate locations in the Windows kit | `pixel-next/legal320/{head,stage4,packed}.vmfb`, `pixel-next/implicit/neck.vmfb`, `pixel-next/transpose/neck.vmfb` and `pixel-next/reduction/head.vmfb` |
| Inputs | `input.f32` and `reference.f32` in the kit root for the fixed-input comparisons. The selective FP16 comparison uses `pixel-next/large/input-320.f32` made from ICDAR 2015 `img_260`. Each comparison uses the same input for both arms. |

## What the timings measure

- **Paired detector latency.** Two models share a process and preloaded input. After four warmups per model, blocks alternate ABBA and BAAB. Each letter is one synchronous inference. The monotonic timer starts immediately before invocation and stops after waiting for GPU completion. Loading, image preparation, output readback and polygon extraction occur outside the timer. Android thermal status was 0 before and after every paired case.
- **Calculating the saving.** Take the mean of each model’s two invocations within a block. Compute `100 × (FP32 − candidate) / FP32` for that block, then take the median across blocks. The two latency columns in the results table are medians of the respective block means. Each raw row includes the block, position, arm and elapsed nanoseconds. The run record supplies the FP32 arm.
- **Standalone detector latency.** Load one model per process in stock–candidate–candidate–stock order. Each process runs five repeats of five invocations, batch and concurrency one, with profiling disabled. Retain the last three repeat means from each process and take the median of the six values for each model. This tests whether an effect survives a different execution order and memory environment. In the paired upsampling repeat, the median saving was 43.2% in ABBA blocks and 56.8% in BAAB blocks.
- **GPU time for individual operations.** Capture GPU dispatch events in four separate profiles in stock–candidate–candidate–stock order. Each profile has five invocations. Retain the last three of each. Transpose is dispatch 83 and scoring is dispatch 92 in the control. For direct upsampling, sum the tail after the common dispatch 86 within each invocation, then take medians. This spans dispatches 87–93 in the control and 87–90 after the rewrite. These instrumented durations cover GPU shader work. The synchronous model timer also includes runtime work and synchronization.
- **Output checks.** Both paired arms must reproduce their own standalone output bytes before and after timing. The FP32 fixture tolerance is `1e-4 + 1e-4 × abs(reference)` per pixel. The mixed-precision candidate also has an independent same-precision reference, with a maximum allowed absolute difference of 0.002. The reports distinguish these checks from comparison with Pixel FP32 and count text-mask changes at 0.30.

## Rerun the paired suite

On the experiment Windows host the prepared handoff kit lives under `%USERPROFILE%\Downloads\CS521-DBNet-GPU`. It contains the compiled models, inputs, Python runner and Android binaries. The runner uses Python with NumPy and an authorized ADB connection to the Pixel. The Git checkout includes the [source and compact evidence](README.md). Device execution on a fresh machine also needs the compiled modules, matching runtime binaries and fixture data from the handoff kit. No desktop GPU or emulator measurements enter the Pixel tables.

Run in PowerShell. Copy the authorized connection from `adb devices -l` into `$id`. Providing the connection explicitly also works when ADB lists the same phone twice.

```powershell
$kit = Join-Path $env:USERPROFILE 'Downloads\CS521-DBNet-GPU'
Set-Location (Join-Path $kit 'pixel-next')
python -B .\run.py --check
adb devices -l
$id = Read-Host 'Pixel ADB serial or host:port'
python -B .\run.py --serial $id
foreach ($case in 'patch','transpose','dot') {
    python -B .\run.py --serial $id --only $case
}
```

The default command runs upsampling, Stage 4 and both resolution cases. On this driver it records the 640 × 384 binding-limit failure and returns a nonzero status while preserving the smaller runs. The separate cases can then run. Transpose and dot also collect their shader traces. The longer paired confirmations used the following commands.

```powershell
python -B .\run.py --serial $id --only head --blocks 24
python -B .\run.py --serial $id --only dot --blocks 24
```

The runner creates a new UTC-stamped directory below `pixel-next/results/` each time. `summary.json` describes the binaries, numerical differences and timing summaries. `*-raw.jsonl` holds individual timing samples. `*-thermal.txt` records the phone’s thermal status. The two traced cases also save binary profiles and decoded GPU events. Their exporter is `iree-profile` in the CS 521 WSL environment.

## Standalone and upsampling-trace cross-checks

The paired launcher runs a different benchmark protocol from the standalone cross-check. To reproduce the latter, stage the kit’s `pixel-targets/runtime-flush/iree-benchmark-module`, `input.f32` and the matched modules in a fresh directory on the Pixel. The commands below stage the two models for upsampling. For the scoring comparison, substitute `reduction\head.vmfb` for `legal320\head.vmfb`. Start from the `pixel-next` directory and reuse `$kit` and `$id` above.

```powershell
$remote = '/data/local/tmp/cs521-replay-' + [guid]::NewGuid().ToString('N')
$gpu = 'vulkan://GPU-37312032203234343820313231320000'
adb -s $id shell mkdir $remote
adb -s $id push "$kit\pixel-targets\runtime-flush\iree-benchmark-module" "$remote/bench"
adb -s $id push "$kit\input.f32" "$remote/input"
adb -s $id push .\legal320\stock.vmfb "$remote/stock"
adb -s $id push .\legal320\head.vmfb "$remote/candidate"
adb -s $id shell chmod 755 "$remote/bench"
foreach ($model in 'stock','candidate','candidate','stock') {
    adb -s $id shell "$remote/bench" "--device=$gpu" "--module=$remote/$model" --function=dbnet "--input=1x3x192x320xf32=@$remote/input" --batch_size=1 --batch_concurrency=1 --benchmark_min_time=5x --benchmark_repetitions=5 --benchmark_format=json
}
```

Read `real_time` and `time_unit` from the five iteration records in each process. For the separate upsampling trace, use the same four-process order with `--benchmark_min_time=1x --benchmark_repetitions=5` and add `--device_profiling_mode=dispatch-events,queue-events,executable-metadata` and `--device_profiling_output=<unique-device-path>.ireeprof`. Pull each profile with ADB. Decode a local profile in the CS 521 WSL environment with `iree-profile export --format=ireeperf-jsonl <profile.ireeprof>`. Its dispatch events contain the valid durations and operation names. Remove any profile files from the temporary device directory after pulling them, then remove the staged files.

```powershell
adb -s $id shell rm -f "$remote/bench" "$remote/input" "$remote/stock" "$remote/candidate"
adb -s $id shell rmdir $remote
```

## Find and verify the evidence

The local CS 521 worktree includes a snapshot under `results/pixel-gpu-2026-12-04/`. Paths below are relative to that snapshot or the Windows kit. The snapshot holds every original December 4 timing sample, output map, thermal log and GPU profile from the nine run directories, plus selected build, capability and earlier comparison records. The [SHA-256 manifest](evidence.sha256) lists the individual files. The repository ignores raw outputs, so a new clone needs the matching files from the experiment host. The [shared records](kit/pixel-next/results) include the compact timing evidence. This full-snapshot checksum manifest includes additional files on the experiment host.

| Measurement | Directory under `pixel-next/results/` |
| --- | --- |
| Upsampling, Stage 4, selective FP16 and skipped large input | `20261205T003811863264Z` |
| Direct patch reads | `20261205T004000472138Z` |
| Tiled transpose with traces | `20261205T004039821132Z` |
| Eight-thread scoring with traces | `20261205T004140072319Z` |
| Upsampling 24-block confirmation | `20261205T004232088580Z` |
| Scoring 24-block confirmation with traces | `20261205T004343230317Z` |
| Upsampling tail, four GPU profiles | `20261205T004440072785Z-head-traces` |
| Standalone upsampling and FP32 | `20261205T004526927162Z-standalone-head` |
| Standalone scoring and FP32 | `20261205T004610518305Z-standalone-dot` |

The UTC timestamps fall on December 5. The phone experiments took place on December 4 in Chicago. Check the snapshot from the WSL checkout root. No phone is needed.

```bash
(cd results/pixel-gpu-2026-12-04 && sha256sum --quiet -c ../../experiments/pixel_gpu/evidence.sha256)
```

For historical comparisons, use `pixel-baselines/20261203T035818791456Z/comparison.json` for the six compiler configurations. The earlier two-layer FP16 timing, cooperative shader profiles and labeled detection evaluation are under `pixel-fp16/runs/20261203T043247432Z/` and `pixel-fp16/quality/results/packed-both-flush/quality-vs-pixel.json`. Device features are in `pixel-architecture/device-capabilities.json`. Each December 4 paired summary identifies the specific models and inputs by SHA-256.
