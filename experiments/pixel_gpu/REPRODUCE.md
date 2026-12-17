# Reproduce the GPU experiments

For the follow-up on whole-model FP16, ApproxMLIR stages and GPU subgroup
settings, see [Pixel profiles and offline timing checks](PROFILES.md).

Start with the three published files and [Pixel quick start](PIXEL.md) to inspect one
DBNet dispatch trace. The source workflow below reproduces the two precision
experiments and the DBNet upsampling comparison. It uses no training.

| Comparison | Pixel 10 Pro | RTX 2080 SUPER | Evidence |
| --- | --- | --- | --- |
| DBNet, FP16 operands at two convolutions | 206.64 → 206.68 ms standalone | 5.10% median paired saving | [Timing](results/precision-timing.json), [quality](results/pixel-quality.json) |
| CRAFT, FP16 operands at seven convolutions | 0.44% paired saving, 2/4 pairs faster | 9.11% paired saving, 4/4 faster | [Summary](results/craft/results.json), [Pixel pairs](results/craft/pixel-timing.json), [RTX pairs](results/craft/rtx-timing.json) |
| DBNet, direct FP32 upsampling | 178.88 → 89.38 ms standalone | | [Pixel timing](results/upsampling/timing.json), [matched GPU traces](results/upsampling/trace.json) |

Timing measures warmed batch-one invocation with prepared input. The DBNet
quality comparison covers 500 ICDAR 2015 Challenge 4 images at 320 × 192.
The CRAFT pilot uses 160 × 96 and has 1.83% recall. A standalone median pools
retained repetition means. A paired percentage is computed within each pair
or block before aggregation. The dispatch charts in [PIXEL.md](PIXEL.md)
illustrate individual invocations. Use the matched trace summary for the
17.81 → 0.17 ms upsampling comparison.

[Verification runs](results/verification.json) include the 500-image rescoring
and additional, separate timing series. DBNet's repeated Pixel blocks favored
FP16 by 1.32% and 2.17%, compared with -0.43% and -0.36% originally. CRAFT's
two RTX repeats favored FP16 by 13.22% and 11.22%. On the Pixel, the CRAFT
repeat had one faster pair out of four and a median paired saving of -14.95%.
Its pooled medians were 138.90 and 138.64 ms. The variation across pairs
limits the precision of a phone speedup or slowdown estimate.

The separate [DBNet RTX verification](results/dbnet-rtx.json) records the original
driver and new measurements. The FP32 desktop check used source rebuilds on the
same demo image as the phone. All eight desktop outputs were byte-identical to
one another and within tolerance of PyTorch. The precision reruns used the
original five module hashes and a newly prepared `img_260`. DBNet mixed
precision saved 5.10% on driver 581.42 (10/10 rounds faster). Two separate
runs on 610.88 saved 5.37% and 8.21% (7/10 faster in each). Driver version
and session both changed, so these runs cannot isolate a driver effect.
Direct FP32 upsampling on 610.88 took 9.39 ms versus 52.15 ms for the baseline
on the demo fixture. This desktop check covers one image.

## Environment and inputs

Run the shell examples from the repository root in Bash. Build on Linux x86-64
or WSL with the project's Python 3.12 environment. The Android tools require a
physical, ADB-authorized Vulkan device. The source build of the arm64 tools
requires Android NDK r27c, Git, CMake, Make, a host C/C++ compiler, tar and patch.
The download scripts use curl and unzip.
The build script expects `ANDROID_NDK_HOME` to point to the NDK directory.

```sh
uv sync --locked --group evaluation
source .venv/bin/activate
python -m unittest discover -s tests
exp=experiments/pixel_gpu
work=artifacts/gpu-study  # Choose a new directory for each repeat.
mkdir -p "$work"
(cd data && sh download_icdar2015.sh)
(cd models && sh download_model.sh)
bash "$exp/build_pixel_runner.sh"
android=artifacts/pixel-runner-build/android/tools
adb devices -l
```

Set `SERIAL` to the device ID printed by ADB. For native Windows GPU or ADB
access from a WSL checkout, run the host Python commands in Windows Python with
NumPy, using Windows-visible paths and the corresponding Windows executables.
The Linux Python environment handles preprocessing, compilation and scoring.
Each timing or map capture takes a new output directory. Recorded compiler and
runtime revision: `89ece87b89852100c0a4ac3d515e14842d090967`. Source rebuilds
can differ in binary hashes. Check the reference maps before interpreting timings.

## DBNet upsampling

```sh
python approxmlir/convert_weights.py
python "$exp/export_fp32.py" models/dbnet_resnet18_weights.npz "$work/dbnet.mlir"
python "$exp/build_fp32.py" "$work/dbnet.mlir" "$work/up"
for run in 1-baseline 2-direct 3-direct 4-baseline; do
  python "$exp/pixel.py" benchmark "$work/up/${run#*-}.vmfb" --serial "$SERIAL" \
    --runner "$android/iree-benchmark-module" --out "$work/up-time-$run"
done
```

The baseline includes IREE's im2col pass and the same Vulkan launch corrections
as the direct variant. Pool the last three iteration records in each timing JSON
per model, with the unit converted to ms, to reproduce the reported standalone
statistic. Check the [retained means](results/upsampling/timing.json) and
[original four logs](https://github.com/ZuhairGhias/cs521-scene-text/tree/6e09609a1d87177bf06081a10d937e73f8cc7fd4/experiments/pixel_gpu/kit/pixel-next/results/20261205T004526927162Z-standalone-head).
The hashes refer to the original files with their original line endings.
Replace `benchmark` by `profile` and choose fresh output directories
to reproduce the four matched traces. Export each bundle as described in
[PIXEL.md](PIXEL.md). Per retained submission, sum valid device durations for
dispatch IDs above 86, then take the median of the six sums per model.

## DBNet mixed precision

Build the pinned `approx-opt` with [the project recipe](../../approxmlir/README.md)
and set `APPROX_OPT` to its absolute executable path. This workflow calls the
binary directly. If the project recipe set `APPROX_OPT_ML`, use
`export APPROX_OPT="$APPROX_OPT_ML"`. The five-model desktop
protocol uses two single-layer variants, a two-layer variant and an additional
FP16-result control. The report compares `both` against `control`.

```sh
mkdir -p "$work/precision"
for variant in control neck head both both-half; do
  python "$exp/build_approx_knobs.py" --model "$work/dbnet.mlir" --variant "$variant" \
    --approx "$APPROX_OPT" --iree "$(command -v iree-compile)" --out "$work/precision/$variant"
  cp "$work/precision/$variant/dbnet.vmfb" "$work/precision/$variant.vmfb"
  cp "$work/precision/$variant/build.json" "$work/precision/$variant-build.json"
done
python "$exp/dataset.py" prepare --detector dbnet --images data/icdar2015/images --inputs "$work/dbnet-inputs"
input="$work/dbnet-inputs/img_260.f32"
python "$exp/dbnet_reference.py" models/dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth \
  "$input" "$work/oracle"
```

The pinned `iree-base-runtime==3.13.0` package supplies the host executables.
On Linux with a native Vulkan GPU, set `HOST_TOOLS="$(dirname "$(command -v iree-run-module)")"`.
On Windows, run the GPU commands with native Python and point `HOST_TOOLS` at
the directory containing the matching Windows executables. The measured RTX
binaries are the native tools in the Windows runtime wheel, under
`iree/_runtime_libs/`. Run `iree-run-module --dump_devices=vulkan` on the
benchmark host and match the name and type to the physical GPU. Set `GPU_URI`
to that device's full `vulkan://GPU-...` URI. A WSL device named llvmpipe
runs on the CPU. Use the native Windows tools for the RTX in that case.
The five-variant benchmark saves the device report and raw repetitions.

Each of ten counterbalanced rounds launches each model in a fresh process.
Discard the first of four ten-invocation means, then take the median of the
other three. Compute `100 × (1 − both/control)` per round and take the median
of those ten percentages. Positive values mean lower latency.

```sh
python "$exp/benchmark_approx_knobs.py" --tools "$HOST_TOOLS" --device "$GPU_URI" --include-half \
  --models "$work/precision" --input "$input" --reference "$work/oracle/control.f32" --out "$work/dbnet-rtx"
python "$exp/repeat.py" --serial "$SERIAL" --runner "$android/iree-benchmark-module" --pairs 2 \
  --function dbnet --shape 1x3x192x320xf32 --input "$input" --baseline "$work/precision/control.vmfb" \
  --candidate "$work/precision/both.vmfb" --baseline-reference "$work/oracle/control.f32" \
  --candidate-reference "$work/oracle/mixed.f32" --tolerance 0.002 --out "$work/dbnet-phone"
python "$exp/paired/build.py" artifacts/pixel-runner-build
python "$exp/paired/measure.py" --serial "$SERIAL" --runner "$android/paired-dbnet" --run-module "$android/iree-run-module" \
  --baseline "$work/precision/control.vmfb" --candidate "$work/precision/both.vmfb" \
  --input "$input" --out "$work/dbnet-paired"
```

The last command verifies standalone outputs and alternates invocations within
12 and 24 blocks, reversing which model is loaded first. Keep its results
separate from the standalone four-process series.

For the corresponding desktop FP32 upsampling check, reuse the same Android
fixture and choose the RTX device explicitly. This command uses four fresh-process
pairs. The published 178.88 and 89.38 ms medians come from the Pixel protocol above.

```sh
fixture=android_benchmark_apk/assets/fixtures
python "$exp/repeat.py" --runner "$HOST_TOOLS/iree-benchmark-module" --device "$GPU_URI" \
  --function dbnet --shape 1x3x192x320xf32 --input "$fixture/input.f32" \
  --baseline "$work/up/baseline.vmfb" --candidate "$work/up/direct.vmfb" \
  --baseline-reference "$fixture/reference.f32" --candidate-reference "$fixture/reference.f32" --out "$work/up-desktop"
```

## CRAFT selective FP16

The build uses the EasyOCR detector source directly, the released pretrained
weights and a PyTorch reference for each precision setting. It checks the
weight archive by SHA-256. The seven selected VGG layers are listed in
[build.py](craft/build.py). CRAFT uses JAX StableHLO and the same IREE im2col
setting in both builds.

```sh
git clone --depth 1 --branch v1.7.2 https://github.com/JaidedAI/EasyOCR.git "$work/EasyOCR"
test "$(git -C "$work/EasyOCR" rev-parse HEAD)" = c4f3cd7225efd4f85451bd8b4a7646ae9a092420
curl -fL https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip -o "$work/craft.zip"
craft="$work/craft"
python "$exp/craft/build.py" --easyocr "$work/EasyOCR" --weights "$work/craft.zip" \
  --image data/icdar2015/images/img_1.jpg --out "$craft"
models=(--baseline "$craft/baseline.vmfb" --candidate "$craft/mixed.vmfb" --input "$craft/input.f32"
        --baseline-reference "$craft/baseline-reference.f32" --candidate-reference "$craft/mixed-reference.f32")
python "$exp/repeat.py" "${models[@]}" --runner "$HOST_TOOLS/iree-benchmark-module" --device "$GPU_URI" --out "$work/craft-desktop"
python "$exp/repeat.py" "${models[@]}" --serial "$SERIAL" --runner "$android/iree-benchmark-module" --out "$work/craft-pixel"
```

Run the same-input FP32 and mixed models in four pairs (AB, BA, BA, AB).
Each fresh process runs five repetitions of five invocations. The summary
retains the last three repetition means per process and reports both
pooled medians and the median of the four within-pair savings.

To inspect the CRAFT layers on the Pixel, capture the FP32 model separately
from the wall-time runs. Use the matching host `iree-profile` exporter.

```sh
python "$exp/pixel.py" profile "$craft/baseline.vmfb" --craft baseline --serial "$SERIAL" \
  --runner "$android/iree-benchmark-module" --out "$work/craft-trace"
iree-profile export --format=ireeperf-jsonl --output="$work/craft-trace/events.jsonl" "$work/craft-trace/dispatches.ireeprof"
python "$exp/show_dispatches.py" "$work/craft-trace/events.jsonl"
```

The original trace is summarized [in pipeline order](results/craft/baseline-dispatches.csv).
The seven selected matmul invocations have shapes 15360x64x576, 3840x128x576,
3840x128x1152, 960x256x2304 (twice) and 240x512x4608 (twice).
Their medians total 31.73 ms out of 105.46 ms across GPU dispatches.
Each row takes the median at its command position over the final three submissions.

## Capture and score actual device outputs

Use the matching Android `iree-run-module` built above. The scorer uses the
repository's polygon evaluator with an IoU threshold of 0.5. The CRAFT decoder
uses text, link, and low-text thresholds of 0.7, 0.4 and 0.4. For DBNet, the
mask and candidate-region thresholds are 0.3. The evaluator scores boxes at a confidence threshold of 0.5.

```sh
python "$exp/dataset.py" prepare --detector craft --images data/icdar2015/images --inputs "$work/craft-inputs"
capture() {
  python "$exp/dataset.py" capture --detector "$1" --model "$2" --inputs "$work/$1-inputs" \
    --serial "$SERIAL" --runner "$android/iree-run-module" --maps "$work/maps-$3"
}
capture craft "$craft/baseline.vmfb" craft-fp32
capture craft "$craft/mixed.vmfb" craft-mixed
capture dbnet "$work/up/baseline.vmfb" dbnet-stock
capture dbnet "$work/up/direct.vmfb" dbnet-direct
capture dbnet "$work/precision/control.vmfb" dbnet-control
capture dbnet "$work/precision/both.vmfb" dbnet-mixed
score() {
  python "$exp/dataset.py" score --detector "$1" --gt data/icdar2015/gt --inputs "$work/$1-inputs" \
    --baseline "$work/maps-$2" --candidate "$work/maps-$3" --out "$work/$3-quality.json" "${@:4}"
}
score craft craft-fp32 craft-mixed --easyocr "$work/EasyOCR"
score dbnet dbnet-stock dbnet-direct
score dbnet dbnet-control dbnet-mixed
```

Each capture writes `capture.json` beside the maps. It records the model and
runner hashes, device argument, and SHA-256 of the input and output tensors
concatenated in image ID order. Save these receipts with the run. Use separate
map directories for the two models. For desktop captures, replace
`--serial "$SERIAL" --runner "$android/iree-run-module"` with
`--device "$GPU_URI" --runner "$HOST_TOOLS/iree-run-module"` and use the
native executable extension when needed.

The original phone capture grouped independent calls to amortize model loading.
This quality-only runner loads one model per image and records its two CRAFT
score channels or its DBNet probability map. Timing comes from the dedicated
benchmark runs. The final JSON reports the number of byte-identical maps, the
largest absolute map difference, box counts, images with changed box
coordinates, their IDs, precision, recall and F1. DBNet also reports mask flips. Existing checkouts with the older dataset layout
can use `--gt data/icdar2015/annotations` in place of `--gt data/icdar2015/gt`.

Codex assisted with implementation, execution and analysis.
