# Follow-up on emulator FP16 timing and memory

The matched follow-up reproduces the small-input stage-3 FP16 gain, but does not
establish a reliable full-size native-FP16 advantage. **Full-size FP16 also uses
more peak resident memory in the measured processes.** Isolated stage profiles
show that convolution kernels dominate the difference; separate boundary-cast
kernels are inexpensive. Host performance/efficiency-core placement remains
unverified.

The timing and profiling records are dated December 9, 2026. Output verification
and this report were completed December 10. The [experiment package](../../experiments/emulator-diagnostics-2026-12-09/README.md)
contains reproduction steps; its [verified summary](../../experiments/emulator-diagnostics-2026-12-09/summary.json)
contains statistics and artifact hashes. Large artifacts and raw captures remain
local under `results/emulator_diagnostics_2026-12-09/`.

## Controls and scheduling

Four sessions of the unchanged 736x1312 generic FP32 binary produced 12 samples,
all between **9.535 and 10.372 seconds**. Session medians were 10.069, 9.842,
9.843, and 9.635 seconds. No 30-second mode appeared in these controls.

The Mac was on AC power with Low Power Mode off. Host queries reported eight
performance-level-0 physical cores and two performance-level-1 cores, consistent
with the M1 Pro's P/E split. `ps` and `vm_stat` were sampled every two seconds
while the controls ran. They record emulator CPU consumption and host memory
state, not physical-core residency or frequency history.

The intended host trace could not be collected: full Xcode was unavailable, so
`xctrace` failed; `powermetrics` required administrator authentication. The task
did not bypass either restriction. Thus **the host tracing portion remains
incomplete** even though repeated controls, memory measurement, and dispatch
profiling completed.

Separate guest memory runs sampled `/proc/<pid>/task/<tid>/stat`. IREE worker
threads appeared on multiple virtual CPUs; in several runs each worker was
observed on all four guest processor IDs. No affinity was applied. This rules
out assuming fixed guest CPU placement, but does not show which host P/E cores
ran the virtual CPUs. The host-scheduling caveats and supporting Apple/Android
references in the [preceding report](2026-12-09-fp16-emulator.md#were-the-same-performance-or-efficiency-cores-used)
still apply. Stable controls in this batch do not prove identical host scheduling
in every subsequent candidate invocation.

## Matched whole-model comparison

Both sizes use the same ICDAR2015 image (`img_2`), weights, JAX/StableHLO graph
construction, IREE revision, local-task backend and two workers. The small input
is 192x320; the full input is 736x1312. Only backbone stage 3 changes precision.
Generic/native mean without/with `--iree-llvmcpu-target-cpu-features=+fullfp16`.
The native comparison also recompiles its FP32 control with that flag.

Each table row represents six measured invocations per variant: two sessions of
three, in FP32-A, FP16-A, FP16-B, FP32-B order. Minimum warmup **time** was one
second; batch size and measured invocation count per repetition were one. Memory
sampling, dispatch profiling and compilation were not concurrent with these
comparison runs. Outliers are retained. This remains a small pilot.

| Input and feature setting | FP32 median | FP16 median | FP16 median latency change | FP32 mean | FP16 mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 192x320 generic | 632.91 ms | 594.62 ms | **6.05% lower** | 632.94 ms | 603.20 ms |
| 192x320 native | 624.47 ms | 563.51 ms | **9.76% lower** | 634.34 ms | 563.43 ms |
| 736x1312 generic | 9.595 s | 12.647 s | **31.81% higher** | 9.655 s | 16.222 s |
| 736x1312 native | 9.664 s | 9.273 s | **4.05% lower** | 9.669 s | 13.242 s |

Small-input gains occurred in both sessions, including the generic widened-FP16
case. This supports the earlier observation that native half arithmetic is not
necessary for a benefit at that shape. It still does not establish the cause of
the original 5.21% result: the image and benchmark protocol differ from that run.

At full size, generic FP16 ranged from **9.886 to 28.748 s**. Native FP16 ranged
from **8.914 to 33.434 s**, while its FP32 control ranged from 9.532 to 9.819 s.
Native FP16's mean was about **36.95% higher**, despite its lower median. It is
not an established overall performance improvement or a robust latency result.
The generic slowdown magnitude also differs from the previous 3.52% estimate;
small samples and intermittent stalls make that magnitude unstable. Neither
outlier removal nor cherry-picking fast invocations resolves the confounder.

## Stage 3 and dispatch costs

Stage 3 was exported alone, using the actual tensor entering that stage from the
same model/input. The profiles include one measured invocation and a separate
instrumented pass. They are diagnostic snapshots, not repeated standalone-stage
benchmarks. Isolating a stage can change compilation/fusion relative to the
whole detector, so these times cannot be subtracted from whole-model latency.

| Input size and variant | Isolated stage call | Profiled conv/matmul time | Profiled separate cast time |
| --- | ---: | ---: | ---: |
| Small generic FP32 | 87.03 ms | 86.19 ms | none classified |
| Small generic FP16 | 52.86 ms | 51.51 ms | 0.031 ms |
| Small native FP32 | 89.35 ms | 85.73 ms | none classified |
| Small native FP16 | 24.02 ms | 23.24 ms | 0.030 ms |
| Full generic FP32 | 1317.87 ms | 1310.24 ms | none classified |
| Full generic FP16 | 4682.89 ms | 4117.06 ms | 1.977 ms |
| Full native FP32 | 1317.16 ms | 1311.85 ms | none classified |
| Full native FP16 | 662.23 ms | 658.28 ms | 0.367 ms |

The categories use dispatch names: convolution/matmul, f32/f16 conversion,
copy/transpose, and other. Conversion operations fused **inside** a convolution
remain charged to that convolution. Thus the result is not "all conversions
are free": separate boundary conversions are small, while widened-FP16
convolution kernels can be costly. Native FP16 substantially reduced the
isolated-stage call in these snapshots, but the whole-model outliers remain.
Profiling and measured-call times come from separate passes, explaining why
columns need not sum to the measured call.

## Measured process memory

These were **separate instrumented full-size runs**, one process per variant,
each with time-based warmup and two measured calls. The sampler read process
status, `smaps_rollup`, guest memory and thread state, then slept 0.2 seconds.
Collection overhead means the actual interval is longer than 0.2 seconds.
The recorded timings from these runs are excluded from the latency table.

| Variant | Highest observed VmHWM | Highest sampled PSS | Median sampled PSS |
| --- | ---: | ---: | ---: |
| Generic FP32 | 548.88 MiB | 546.98 MiB | 210.70 MiB |
| Generic FP16 | 590.62 MiB | 587.84 MiB | 238.14 MiB |
| Native FP32 | 549.04 MiB | 546.46 MiB | 210.83 MiB |
| Native FP16 | 590.79 MiB | 588.73 MiB | 238.11 MiB |

VmHWM is the kernel's process resident-memory high-water mark as observed while
the process was alive; a last-moment unsampled increase cannot be excluded.
PSS peaks and medians are sampled values. The medians mix startup and inference
phases and are not steady-state allocator footprints. Memory includes process,
model and transient runtime allocations; it is not a stage-only measurement.

The FP16 process showed about **42 MiB more resident high-water memory** in both
feature settings, roughly 7.6% above FP32. This contradicts claiming a RAM saving
from the smaller FP16 model file. Additional buffers, changed fusion/lifetimes,
and different kernels are possible explanations, not proven allocation causes.
Only one instrumented process was measured per variant; this is not a replicated
memory study and does not measure host-emulator peak RAM.

Available guest memory briefly reached zero in both FP16 captures; the FP32
captures reached lows of about 8 and 30 MiB. Sampled process `VmSwap` stayed zero.
This suggests guest memory pressure deserves controlled investigation, but does
not prove that pressure caused any uninstrumented latency outlier. These runs
were separate, and guest `VmSwap` does not measure host compression or swapping
of the emulator process.

## Output checks

All four newly captured small-model outputs were finite with shape `[1,192,320]`.
Generic FP16 versus its FP32 control had maximum absolute map difference
**0.00185925** and zero pixels crossing threshold 0.3. Native FP16 had maximum
difference **0.00253382** and one crossing pixel. Both fail strict
`rtol=atol=1e-4` agreement. These are map checks on one image, not detection F1.
The output captures were untimed and collected after a restart on December 10.
Full-size comparison modules and input were reused from the preceding experiment;
its output checks remain the available full-size quality evidence.

## What to do next

The strongest next causal test is a **controlled memory-headroom comparison**:
repeat the same binaries with a larger fixed guest RAM allocation, changing only
that variable and recording host memory pressure too. More guest RAM could worsen
host pressure, so it must not be assumed to solve the problem. First verify that
the host can accommodate it. Compare complete distributions and both controls,
not just the fastest samples.

In parallel with that investigation, obtain host scheduling visibility through
an available Instruments setup or an administrator-run `powermetrics` capture.
Do not claim P/E-core equivalence from guest affinity, worker count, or process
CPU percentage. If placement cannot be measured adequately, move the decisive
mobile comparison to a physical Android device with verifiable cluster affinity
and thermal/frequency recording.

Native macOS inference is not required for either step. The remaining question
is how the Android workload behaves under controlled execution conditions.

AI assistance ran the approved follow-up diagnostics and prepared the verifier
and report. No precision acceptance budget, model architecture, guest RAM
allocation, core affinity, or host QoS setting was changed.
