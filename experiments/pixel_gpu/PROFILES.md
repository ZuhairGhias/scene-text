# Does FP16 speed up DBNet on the Pixel GPU?

**Keep direct FP32 upsampling for latency.** With the same upsampling rewrite on
both sides, whole-model FP16 took longer in 45 of 72 paired blocks. Its median
latency increased at all three compiler subgroup settings.

| Subgroup setting | Median paired change vs FP32 | Blocks faster with FP16 |
| --- | ---: | ---: |
| 32 | +5.52% | 7/24 |
| 64 | +3.33% | 10/24 |
| 128 (device default) | +3.32% | 10/24 |

### Check the numbers offline

Run from the repository root with Python 3.12. Both commands use only the standard library.

```sh
python experiments/pixel_gpu/paired/blocks.py
python -S -m unittest discover -s tests -p 'test_pixel_profiles.py'
```

[Raw times](results/profiles/blocks.csv) cover 26 series, 312 blocks and 1,248
synchronous Vulkan calls. Each series started with four warmups per model.
The first loaded model is A. Blocks alternate ABBA and BAAB. We average each
model's two times per block, then take the median of
`100 × (candidate / control − 1)` across blocks. **Negative means faster.**
The two millisecond columns are separate medians. At 128 they read 118.39 and
118.03 ms, even though FP16 lost 14 of the 24 head-to-head comparisons.

We timed one preloaded MMOCR demo image at 320 × 192, batch one. The clock
includes the FP16 input and output casts. It excludes loading, image preparation,
box extraction and OCR. Android reported thermal status 0 before and after each
series. Clocks were unlocked and timing used no wake lock. These tests measure
latency only. The [earlier upsampling study](REPRODUCE.md#dbnet-upsampling)
used a separate session and timing method.

## What changed in the compiler

The Pixel 10 Pro (Tensor G5, PowerVR DXT-48-1536 MC1, driver `25.3@6908880`)
reported Vulkan 1.4.317 and subgroup sizes 32–128. The subgroup setting guides
IREE's code generation. The driver chooses the physical width.

- `android` uses the Android limits of 128 threads and 16 KiB per workgroup.
  Profiles `32`, `64` and `128` use the phone's limits of 1,024 threads and 32 KiB.
  All four supply the FP16 capabilities before IREE forms dispatches.
- `late` adds those capabilities after dispatch formation. Comparing whole-model
  FP16 at 128 with this earlier build suggested a 5.57% saving. Against the
  matched `android` FP16 build the saving was 0.37% with 12 wins in 24 blocks.
  Changing the target alone gave no clear advantage at the default width.

### Why four builds were excluded

Two [ApproxMLIR stage configurations](https://github.com/ZuhairGhias/cs521-scene-text/pull/11)
produced different probability maps on repeated calls with identical input,
on both the `late` and `128` profiles. One fused shader combined a conversion from
FP16 to FP32, a transpose and a matrix multiplication. A single
[optimization barrier](build_profiles.py) after the Stage 4 conversion separated
these operations. Dispatches rose from 97 to 99. The four revised builds gave
byte-identical repeats. The test isolates a sensitive fusion boundary but leaves
the underlying compiler or driver cause open.

| Backbone on profile 128 | Pixels disagreeing with reference before → after | FP32 → revised median | Revised wins |
| --- | ---: | ---: | ---: |
| `1111` FP16 in all four stages | 2,347 → 4 | 115.03 → 322.14 ms | 0/12 |
| `2222` FP16 with FP32 convolution sums | 2,331 → 0 | 115.21 → 2,514.81 ms | 0/12 |

Pixel counts use the first output against the FP32 fixture at threshold 0.30.
[Build and repeat records](results/profiles/builds.json) include both trials.
Each stage comparison used one loading order. The other comparisons used both.

## Detection quality

We scored all 500 ICDAR 2015 Challenge 4 images using profile 128. The mask
and candidate box thresholds were 0.30. Box counts and coordinate comparisons
include all candidates. F1 uses a box score of 0.50 and a matching IoU of 0.50.

| Model | Precision | Recall | F1 | Boxes | Images with changed boxes vs FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0000` FP32 | 52.17% | 16.23% | 24.75% | 821 | — |
| `whole` FP16 | 52.17% | 16.23% | 24.75% | 817 | 176 |
| `1111` with barrier | 51.93% | 16.23% | 24.72% | 822 | 90 |
| `2222` with barrier | 52.17% | 16.23% | 24.75% | 821 | 29 |

[Scores and tensor hashes](results/profiles/quality.json) use numeric image order.
A changed box can be a small coordinate shift. Equal F1 can hide those changes.
Recall limits conclusions about accuracy at higher resolutions.

## Rebuild the models

Follow [Environment and inputs](REPRODUCE.md#environment-and-inputs) first.
Keep the same Bash session with `exp`, `work`, `android` and `SERIAL` set.
Use a fresh work directory without spaces. The pinned ApproxMLIR build needs
Ninja and about 25 GB of free space. Extract only the exporter from PR #11.

```bash
revision=44fb610a8b7c5225a9329ca11a836688bdf0e582
git fetch --no-tags origin "$revision"
mkdir -p "$work/stage-source"
stack=$(realpath "$work/stage-source")
git archive "$revision" approxmlir | tar -x -C "$stack"
(cd "$stack" && bash approxmlir/build_approxmlir.sh)
export APPROX_OPT_ML="$stack/approxMLIR/build/bin/approx-opt"
export PYTHONPATH="$stack/approxMLIR/runtime" JAX_PLATFORMS=cpu

python approxmlir/convert_weights.py
fixture=android_benchmark_apk/assets/fixtures
python -c 'import numpy as np, sys; np.save(sys.argv[2], np.fromfile(sys.argv[1], "<f4").reshape(1,3,192,320))' \
  "$fixture/input.f32" "$work/input.npy"
python "$stack/approxmlir/run_stacked.py" --device cpu --save-mlir \
  --weights models/dbnet_resnet18_weights.npz --input "$work/input.npy" \
  --configs 0000,1111,2222 --out "$work/stages"
python "$exp/build_profiles.py" "$work/stages" "$work/128"
python "$exp/paired/build.py" artifacts/pixel-runner-build
```

Use the exported MLIR for the GPU builds. The exporter's CPU timings are
separate. The default build produces all four scored models. Compare the printed
SHA-256 digests with the build records. To compile the other timed profiles, run

```bash
for profile in android 32 64; do
  python "$exp/build_profiles.py" "$work/stages" "$work/$profile" \
    --profile "$profile" --models 0000 whole
done
python "$exp/build_profiles.py" "$work/stages" "$work/late" --profile late
```

For diagnostics only, add `--models 1111 2222 --fused` to the 128 or late build
with a fresh output directory. Keep these unstable variants out of timing.

## Repeat on the phone

The paired runner compares each model with its own standalone output before
timing and checks it again afterward. It stops on a mismatch. Run the primary
comparison with both loading orders, then use a single order for each stage test.

```bash
measure_pair() {
  local control=$1 candidate=$2
  shift 2
  python "$exp/paired/measure.py" --serial "$SERIAL" --runner "$android/paired-dbnet" \
    --run-module "$android/iree-run-module" --input "$fixture/input.f32" \
    --baseline "$work/$control.vmfb" --candidate "$work/$candidate.vmfb" \
    --out "$work/timing/$control/$candidate" --no-wake-lock --blocks "$@"
}
measure_pair 128/0000 128/whole 12 12
measure_pair 128/0000 128/1111 12
measure_pair 128/0000 128/2222 12
```

The terminal reports the combined latency change. The per-order `summary.json`
retains the original savings convention, where positive means faster. To run
the other 12 comparisons after compiling the additional profiles, use

```bash
for width in 32 64; do
  measure_pair "$width/0000" "$width/whole" 12 12
done
for model in 0000 whole; do
  for width in 32 64 128; do
    measure_pair "android/$model" "$width/$model" 12 12
  done
  measure_pair "late/$model" "128/$model" 12 12
done
measure_pair late/0000 late/1111 12
measure_pair late/0000 late/2222 12
```

## Rescore all 500 images

Run quality capture separately. The original capture grouped 100 images at a
time and used a temporary wake lock during the slowest run. The workflow below
uses the standard per-image runner. Compare the input and output digests in
each `capture.json` with the [quality records](results/profiles/quality.json).

```bash
inputs="$work/profile-inputs"
python "$exp/dataset.py" prepare --detector dbnet --images data/icdar2015/images --inputs "$inputs"
for model in 0000 whole 1111 2222; do
  python "$exp/dataset.py" capture --detector dbnet --model "$work/128/$model.vmfb" \
    --inputs "$inputs" --serial "$SERIAL" --runner "$android/iree-run-module" \
    --maps "$work/maps-$model"
done
for model in whole 1111 2222; do
  python "$exp/dataset.py" score --detector dbnet --inputs "$inputs" \
    --gt data/icdar2015/gt --baseline "$work/maps-0000" \
    --candidate "$work/maps-$model" --out "$work/score-$model.json"
done
```
