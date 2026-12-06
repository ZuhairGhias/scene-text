# Pixel DBNet experiment handoff

The December 4 experiment compared two versions of the same FP32 detector at 320 × 192 on a physical Pixel 10 Pro. The optimized IREE control took 178.88 ms and the direct upsampling version took 89.38 ms in separate, warmed processes. All 61,440 output probabilities matched on the frozen input. Full-dataset quality for this particular GPU build remains open. [Results](RESULTS.md) · [Measurement methods](REPRODUCE.md)

| To review | Files |
| --- | --- |
| FP32 graph rewrite and Vulkan build | [Rewrite](kit/pixel-next/head/phase_conv.py) · [Build script](kit/pixel-next/head/build.py) · [Launch-grid correction](kit/pixel-next/legal320/build_legal.py) |
| Device timing and other GPU experiments | [Device runner](kit/pixel-next/run.py) · [Experiment guide](kit/pixel-next/README.md) · [December captures](kit/pixel-next/results) |
| Standalone result and kernel timings | [Four original benchmark captures and summary](kit/pixel-next/results/20261205T004526927162Z-standalone-head) · [Head trace summary](kit/pixel-next/results/20261205T004440072785Z-head-traces/summary.json) |
| Stock compiler settings and reduced precision | [FP32 compiler sweep](kit/pixel-baselines/20261203T035818791456Z/comparison.json) · [Selective FP16 and cooperative matrices](kit/pixel-fp16/RESULTS.md) |
| CPU comparisons | [Host experiments](../cpu_dispatch/RESULTS.md) · [Pixel CPU reports and samples](../cpu_dispatch/evidence/android) |
| Contributions this uses | [Team’s ApproxMLIR/JAX work](../../approxmlir) · [Team’s Android benchmark and frozen fixtures](../../android_benchmark_apk) |

## Check the headline on a laptop

Open the four numbered text files in the standalone capture directory. Each contains Google Benchmark JSON. Select the five records whose `run_type` is `iteration`. Drop the first two records in each file, convert the remaining `real_time` values to milliseconds using `time_unit`, and take the median of the six retained values for each model. The procedure and individual repeats are also in [the standalone summary](kit/pixel-next/results/20261205T004526927162Z-standalone-head/summary.json).

## Review status

- The source and compact timing records are here for team review. Running the phone benchmark still requires the pinned IREE runtime, compiled modules and fixture assets identified in the [handoff instructions](REPRODUCE.md). Some scripts currently depend on the experiment host’s WSL paths.
- The GPU builder publishes its candidate before its numerical checks finish. The paired runner can report success after a requested trace fails. These checks need tightening before merge.
- Paired raw captures contain wake-lock messages alongside JSON records. The standalone JSON timing captures support the calculation above directly. Copies of paired summaries omit the ADB connection identifier. [Run records](kit/pixel-next/results)
- The full-host [checksum manifest](evidence.sha256) identifies the original evidence snapshot, including large artifacts retained on the experiment host. Its checksums refer to that snapshot.
- Srijan Suresh contributed the JAX/ApproxMLIR detector path. Kuangyi “Sam” Hu contributed the Android benchmark and fixture workflow. Zuhair Ghias contributed the baseline and evaluation framework. Codex assisted with experiment implementation, device runs and analysis.
