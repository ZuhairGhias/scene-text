# Full resolution DBNet stage 3 experiment

Experiment date: December 9, 2026. This directory preserves the experiment scripts,
small statistical summaries, and hashes. Generated graphs, binaries, image data,
output maps, raw benchmark samples, and logs remain ignored under
`results/stage3_fullsize_2026-12-09/`, following the repository artifact policy.
The complete final emulator capture is its
`emulator-evidence/dbnet-fullsize-20261209/` subdirectory. These large local
artifacts are not uploaded by a Git push; `artifact-manifest.json` identifies them.

`summary.json` contains all eight session summaries, descriptive pooled statistics,
output checks, instruction-site counts, module sizes, and memory-measurement limits.
The native-feature batch has severe control drift; its pooled ratio is not a valid
causal estimate. The companion report is `../../docs/experiments/2026-12-09-fp16-emulator.md`.

## Reproduction

Run from the repository root. Prerequisites are the pinned pretrained weights,
`data/cache/mini_icdar2015.tar.gz`, the existing Python environment (JAX 0.12.0.1),
the locally built ApproxMLIR checkout at
`results/approxmlir_android_stage3_2026-11-28/approxMLIR` (revision `2bb01c4`,
`build-pinned/bin/approx-opt`), and the IREE 3.13 compiler at
`android_benchmark_apk/build/compiler-3.13/bin/iree-compile`. These scripts do not
install dependencies or download assets. `prepare.py` reuses the existing
`approxmlir/run_knob.py` graph construction and real ApproxMLIR substitution.
Its only packaging changes from the executed script are a required fresh output
argument and refusing an existing directory.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  experiments/stage3-fullsize-2026-12-09/prepare.py \
  --output results/stage3_fullsize_repeat
python3 experiments/stage3-fullsize-2026-12-09/compile-native.py \
  results/stage3_fullsize_repeat
ninja -C android_benchmark_apk/build/native-arm64-v8a -j 2 \
  iree/tools/iree-run-module iree/tools/iree-benchmark-module
```

The runtime source and compiler revision must both be
`89ece87b89852100c0a4ac3d515e14842d090967`. Generic compilation uses StableHLO,
`llvm-cpu`, target triple `aarch64-none-linux-android29`, and CPU `generic`.
Native compilation adds only `--iree-llvmcpu-target-cpu-features=+fullfp16`.
No O3 flag was added. Both graphs retain FP32 inputs/outputs; only stage 3 changes.
The input is test `img_2`, prepared at 736x1312 with the shared preprocessing.
It matches the teammate tensor size, not their unavailable `img_5` content.

With the existing `DBNet_API33_ARM64` emulator booted, create a fresh device
workspace, copy the two runtime executables, input, and four modules, and copy
both shell scripts. The archived shell scripts use
`/data/local/tmp/dbnet-fullsize-20261209`; change that directory for a repeat to
avoid overwriting evidence. Run `run-generic.sh`, then `run-native.sh` using
`adb shell sh`. Do not compile or run another benchmark concurrently.
Both scripts use local-task with two workers, batch size one, minimum warmup
**time** of one second, one invocation per repetition, and ABBA order. Generic
uses 10 repetitions/session; native uses 5. This is not the APK's 10-warmup,
50-measurement protocol. No core affinity or QoS modification was applied.

Before or after timing, obtain outputs for each module using:

```bash
iree-run-module --module=knob0.vmfb --device=local-task \
  --task_topology_group_count=2 --function=dbnet --input=@input.npy \
  --output=@knob0-output.npy
```

Run inside the device workspace; substitute the module/output names for the other
three variants. Pull JSON/logs and outputs back to the fresh host output directory.
Validate finite [1,736,1312] outputs, compare maps and pixels at threshold 0.3,
and compute latency statistics only from benchmark rows with `run_type=iteration`.
Aggregate rows must not be counted again. p95 in the summary uses nearest rank.

The compiler executable dump retains `.s` files. Count half arithmetic separately
from conversion instructions: FP32 arithmetic plus `fcvtl`/`fcvtn` is not native
FP16 arithmetic. Counts in the summary are static instruction sites, not execution
counts. The prior 192x320 binary was also disassembled with LLVM objdump and
`--mattr=+fullfp16`; the binary hash and local disassembly are in the manifest.

AI assistance prepared and ran this experiment under explicit user authorization.
No detector implementation or acceptance budget was changed.
