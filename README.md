# Selective Reduced-Precision Compilation for Mobile Scene-Text Detection

This CS 521 project investigates whether one detector block can run at lower
numerical precision through a compiler transformation, reducing inference latency
while preserving useful detection accuracy. IREE is the initial compiler/runtime;
ApproxMLIR provides relevant background and is optional infrastructure.

The baseline is pretrained **MMOCR DBNet / ResNet-18 / FPNC on ICDAR2015**. It
locates text regions as quadrilaterals. This existing model uses standard
convolutions and unchanged pretrained weights. Training, recognition, translation,
tracking, and application development are outside scope.

## Current Status

- The pretrained detector runs locally and produces probability maps and boxes.
- The inference adapter matches pinned upstream inference modules exactly on
  two synthetic inputs and one real scene image; the demo has 22 matching regions.
- Stock IREE compiles and executes the unchanged network. Its maximum probability
  difference on the demo is about 4.23e-6; all 22 region geometries match.
- Local PyTorch block/operator profiles and stock-IREE kernel benchmarks exist.
- A one-command labeled evaluation/profiling runner is available. On all 500
  ICDAR2015 test images, PyTorch achieved best-threshold F1 0.8159 versus the
  checkpoint's published 0.8169. This is close, not exact reproduction.
- An IREE smoke comparison on five identical labeled images had no measured
  precision/recall/F1 loss and all prediction-agreement checks passed.
- Mobile execution, full compiled-dataset evaluation, and the precision
  transformation remain upcoming work. See [CURRENT_PLAN.md](CURRENT_PLAN.md).

These are feasibility checks and pilot measurements, not published benchmark
results. The initial IREE control needs further checks of existing compiler
settings before choosing the final performance baseline.

## Getting Started

Use Linux x86-64, including Ubuntu in WSL2, with Python 3.12 and
[uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root:

```bash
uv sync --locked
uv run --locked python scripts/smoke_test.py
```

The environment pins CPU PyTorch 2.8.0, TorchVision 0.23.0, and IREE 3.13.0.
The first sync downloads packages. The existing smoke test checks a tiny
ONNX-to-IREE computation. No CUDA or Android setup is required for local work.

OpenCV requires system libraries. On Ubuntu, an import error mentioning
`libGL.so.1` or `libgthread` can be resolved with `libgl1` and
`libglib2.0-0t64`. The development environment already has these libraries.

## Run and Profile the Detector

```bash
uv run --locked python scripts/profile_detector.py --fetch --output results/pytorch_run1
```

`--fetch` downloads the pinned official checkpoint and an upstream scene image.
Downloads remain local; the checkpoint's complete SHA-256 and the image's Git
blob hash are verified. Existing downloads are checked and never overwritten.
The upstream checkpoint includes framework metadata, so it is loaded only after
its exact checksum matches.

The default run uses batch size one, four CPU threads, three warmups, ten timing
iterations, and three profiling iterations. It preserves the upstream resize
limits (1333 long side / 736 short side), RGB normalization, divisor-32 padding,
and quad extraction thresholds.

Outputs include:

- `detections.png`, `probability.png`, `mask.png`: inspectable visualizations.
- `detections.json`, `input.npy`, `probability.npy`: predictions and compiler inputs.
- `report.md`, `profile.json`: readable results and complete run metadata.
- `blocks.csv`, `operators.csv`, `trace.json`: detailed profiles.

Choose a new `--output` directory for each run; nonempty directories are refused.
Uninstrumented timings exclude downloads, model loading, image decoding, and
visualization. Instrumented block times are recorded separately because profiling
adds overhead. The measured blocks are disjoint.

## Compile and Profile Stock IREE

```bash
uv run --locked python scripts/profile_iree.py --baseline results/pytorch_run1 --output artifacts/iree_run1 --dispatches
```

This exports the inference graph to ONNX, compiles for the host CPU with stock
O3 settings, checks probability maps and region geometries, and benchmarks model
invocations. The optional `--dispatches` flag also compiles and benchmarks generated
standalone HAL kernels. It can take several minutes at the default image size.

The output contains compiler logs, exported models, source IR, correctness checks,
benchmark JSON, a ranked `dispatches.csv`, and a readable `report.md`.
Isolated kernel benchmarks use dummy buffers; their times cannot be added to
obtain model latency. Inspect the generated IR when mapping kernels to model blocks.

The HAL benchmark-dump path is used because flow benchmark exports trigger a
constant-evaluation failure in this compiler build. Normal stock compilation works.
No precision change is applied by either profiling script.

## Run Initial Baseline Experiments

After creating the PyTorch and IREE outputs above:

```bash
uv run --locked python scripts/experiment_baseline.py --baseline results/pytorch_run1 --mlir artifacts/iree_run1/dbnet.mlir --output results/experiments_run1
```

This runs timing jobs sequentially: PyTorch with 1/4/8 threads and a smaller
input, then five existing float32 IREE configurations. The compiler comparison
uses unchanged inputs and weights: stock O3, channels-last layout plus transpose
propagation, im2col, their combination, and a tiled/microkernel variant. The layout conversion is checked in
intermediate IR; no new compiler transformation is implemented.

The output contains a readable report, summary JSON, exact commands, raw timing
samples, output-agreement checks, generated IR, and logs. These are short local
pilots on one unlabeled image, not accuracy or mobile results. Smaller images
change the workload and must not be presented as a compiler speedup. Timed-out
runs are excluded; choose a fresh output directory to repeat the experiment.
Use `--skip-pytorch --iree-config stock` (or another named configuration) to
repeat one compiler comparison. This set can take several minutes.

## One Command: Profiling and Labeled Accuracy

From WSL/Linux, run:

```bash
uv run --locked --group evaluation python scripts/benchmark_detector.py --fetch-data --iree-images 5 --output results/validated_run1
```

This runs the guard/scorer unit tests, evaluates all 500 ICDAR2015 test images
with PyTorch, records per-image timing samples, profiles the first labeled scene,
and optionally compiles/checks IREE on the requested number of identical images.
`--iree-images 5` is a compiled **smoke check**, not full IREE accuracy evaluation.
Use `--iree-images 500` for a full compiled comparison; CPU execution can take
considerably longer. Omit the flag for the full PyTorch baseline alone.

The optional `evaluation` group pins MMEval 0.2.1 and SciPy 1.16.2. We reuse
OpenMMLab's polygon scorer, including ignored `###` regions and vanilla matching
at IoU 0.5. Precision, recall, and F1 are reported at a fixed confidence threshold
(0.5 by default). The separate published-protocol threshold sweep, 0.3 through
0.8, is diagnostic: candidates do not choose a new threshold to hide regressions.
The exact checkpoint's published best-threshold F1 is 0.8169.

Safety checks:

- Precision, recall, and F1 drops are all zero-tolerance by default when comparing
  with a reference. Allowed drops require explicit CLI budget flags.
- Full-baseline F1 must reach the predeclared reproduction floor of 0.8169 minus
  0.005 (0.5 percentage points), with rounding tolerance. A passing floor is
  not by itself a claim of exact reproduction; inspect the measured score.
- Normal IREE checks require close probability maps, equal region counts, and
  order-independent matched-box IoU of at least 0.99.
- `--allow-numeric-drift` enables approximation experiments but keeps the labeled
  quality guards active. Float32 external inputs/outputs remain the supported ABI.
- A real-label negative control verifies that empty predictions are rejected.
  Missing images/predictions, changed reference data/settings, or invalid outputs
  fail closed. Failures return a nonzero exit code.
- A subset with no non-ignored ground-truth text is rejected rather than
  reported as artificially perfect accuracy.

Use `--reference results/validated_run1/predictions.json` for later same-data
comparisons. Add existing compiler options using repeated `--compile-flag=...`.
The runner exports/compiles per input shape, so dataset images are never forced
into the demo image's static shape. It runs timing jobs sequentially.

For quick iteration, use `--limit 5` or `--dataset mini`. Both are explicitly
partial evaluations and cannot reproduce the published 500-image score.
Keep tuning/calibration data separate from the final test set.

Downloads stay ignored. The full public ZIP archives are verified against
MMOCR's published MD5 checksums and their SHA-256 values are recorded. Mini data
is SHA-256 pinned. Extraction accepts only the expected image/annotation files.
If the official server's certificate chain fails, `--dataset-transport http`
explicitly permits public-data download with those checksum checks; TLS
verification is never disabled, and checkpoint downloads remain HTTPS.

Each output includes `report.md`, `summary.json`, predictions, a dataset manifest,
raw samples, profiles, commands, tool versions, and source/test snapshots.
Nonempty output directories are refused. These host results are not mobile
measurements, and a subset PASS is not a full-dataset guarantee.

## Verify the Inference Adapter

```bash
uv run --locked --group validation python scripts/verify_reference.py
```

This optional check installs MMCV-lite and downloads checksum-pinned source
definitions from MMOCR v1.0.1 and MMDetection v3.1.0. It independently runs their
original backbone, neck, head, and postprocessing computations with the same
weights. Registry/loss/data-container wrappers are supplied locally. It verifies
preprocessing, probability maps, and boxes; it does not reproduce a full dataset
evaluation. The report is saved as `results/reference_validation.json`.

The adapter validates every inference tensor and normalization buffer. Only the
unused training threshold branch is excluded. Attribution and modification
notices are in `scripts/dbnet.py`; the upstream license is retained in
`third_party/MMOCR_LICENSE`.

## Repository and Reproducibility

`AGENTS.md` defines the default assistance policy. `CURRENT_PLAN.md` tracks work.
`scripts/` contains setup, detector, validation, and profiling entry points.
`pyproject.toml` and `uv.lock` specify the reproducible environment.

Environments, cached source, weights, datasets, generated models, and results
are ignored. Each run records sources, checksums, precision, shapes, CPU/thread
settings, software versions, and timings. Recreate the environment on each machine;
host-compiled artifacts are not portable phone binaries.

## References and Assistance

- [DBNet paper](https://arxiv.org/abs/1911.08947)
- [MMOCR model configuration and checkpoint](https://github.com/open-mmlab/mmocr/tree/v1.0.1/configs/textdet/dbnet)
- [MMEval HmeanIoU](https://mmeval.readthedocs.io/en/latest/api/generated/mmeval.metrics.HmeanIoU.html)
- [IREE ONNX import](https://iree.dev/guides/ml-frameworks/onnx/)
- [IREE benchmarking](https://iree.dev/developers/performance/benchmarking/)
- [IREE Android deployment](https://iree.dev/building-from-source/android/)
- [ApproxMLIR](https://github.com/uiuc-arc/approxMLIR)

AI assistance produced the initial scaffold, this pretrained inference adapter,
profiling/validation code, and documentation with explicit task-specific permission.
These are baseline support work. The compiler contribution remains upcoming;
subsequent implementation follows AGENTS.md. Preserve assistance records and
acknowledge their use in course submissions.
