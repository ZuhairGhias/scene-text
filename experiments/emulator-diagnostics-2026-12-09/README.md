# Emulator timing and memory diagnostics

Follow-up to the full-resolution experiment. Timing/profiling logs record December
9, 2026; output verification and this follow-up documentation were completed on
December 10. See [the report](../../docs/experiments/2026-12-10-emulator-diagnostics.md)
and `summary.json` for findings and limitations.

The scripts snapshot the executed workflow. The only packaging addition to the
three driver scripts is a guard requiring execution from `results/<run>/`, so
models and raw captures do not get generated in the tracked experiment folder.
`summary.json` contains statistical summaries, dispatch summaries, output checks,
and SHA-256 hashes of local artifacts. Raw samples, binaries, images, and memory
captures remain ignored in `results/emulator_diagnostics_2026-12-09/`.

## Execution order and prerequisites

Use the same pinned environment, checkpoint, ApproxMLIR source build and IREE
compiler/runtime as [the preceding experiment](../stage3-fullsize-2026-12-09/README.md).
The scripts reuse its `input.npy`, `img_2.jpg`, full-size modules, and emulator
runtime binaries. They do not install software or download data.

1. Create a **fresh** `results/<run>/` directory and copy `control.py`,
   `prepare_diagnostics.py`, `run_diagnostics.py`, and `memory.sh` into it.
   Inspect the fixed ADB/tool and device-workspace paths before using another
   machine. Change the device output directories for a repeat to preserve old
   samples. ADB and host process inspection require host access.
2. Boot `DBNet_API33_ARM64`. Run `python3 results/<run>/control.py`. It measures
   four sessions of the same full-size generic FP32 binary, three measured
   invocations per session, with the same two-worker CLI settings. Every two
   seconds it samples host `ps` and `vm_stat`; these are not core-residency traces.
3. After controls finish, run
   `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python results/<run>/prepare_diagnostics.py`.
   It exports small whole-model and small/full isolated-stage modules, each with
   generic/native features and FP32/FP16 stage variants. Do not compile during
   measured benchmark runs. The small image uses max_long=320/max_short=192;
   its padded shape is asserted to be 192x320. The full input is unchanged.
4. Copy `memory.sh` to the existing full-size device workspace. Execute it as
   `adb shell su 0 sh <device-script> <module.vmfb> <unique-label>` for
   `knob0.vmfb`, `knob1.vmfb`, `knob0_fullfp16.vmfb`, and `knob1_fullfp16.vmfb`,
   sequentially. Root here is inside the userdebug Android emulator. Each process
   has two measured invocations plus time-based warmup. The script reads process
   status, smaps_rollup, guest memory and task stat files, then sleeps 0.2 seconds.
   Pull `<label>-memory.txt` and `<label>-memory-run.log` into the run directory.
   These instrumented timings must not enter the latency comparison.
5. Run `python3 results/<run>/run_diagnostics.py`. It first collects eight isolated
   stage profiles with `--dispatch_statistics`, then runs 16 whole-model sessions:
   small/full, generic/native, FP32-A/FP16-A/FP16-B/FP32-B. Each comparison session
   measures three invocations after a one-second minimum warmup duration. Profiling
   uses one measured invocation and a separate instrumented pass. Progress is
   printed after each session. No two benchmark processes run concurrently.
6. Separately collect four small whole-model outputs with `iree-run-module`,
   two workers, function `dbnet`, the saved small input, and `--output=@<file>`.
   Save as `small/whole-k{0,1}-{generic,native}-output.npy`. The final captures in
   this experiment were untimed and followed an emulator restart.
7. Run the verifier with the saved layout:

```bash
.venv/bin/python experiments/emulator-diagnostics-2026-12-09/summarize.py \
  results/emulator_diagnostics_2026-12-09 --output /tmp/diagnostic-summary.json
```

The verifier checks counts, successful one-invocation timing rows, dispatch
presence, memory fields, output shapes/finiteness, and computes summaries and
artifact hashes. It does not assert that approximate outputs pass FP32 tolerance.
Memory capture labels in the archived run are `diag-0-generic`, `diag-1-generic`,
`diag-0-native`, and `diag-1-native`.

## Tool limitations

Only Command Line Tools were installed: `xctrace` could not run without full Xcode.
`sudo -n powermetrics` required administrator authentication. Neither was bypassed;
no host P/E-core residency is claimed. Host settings showed AC power, Low Power
Mode off, and 8/2 physical cores in the performance-level queries. Guest thread
last-processor IDs were sampled, not pinned, and do not identify host P/E cores.

AI assistance prepared and executed these diagnostics under the user's approval
of the three follow-up investigations. No model architecture, checkpoint, device
RAM setting, affinity, QoS, or acceptance threshold was changed.
