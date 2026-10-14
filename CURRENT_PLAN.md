# Current Plan: Selective Reduced-Precision Compilation

## Proposal

**Working title:** Selective Reduced-Precision Compilation for Mobile Scene-Text Detection.

Investigate whether a compiler transformation that runs one selected detector
block at lower numerical precision can reduce inference latency while preserving
useful detection accuracy. Compare with an unchanged stock-IREE control and
relevant existing precision settings on the same inputs and hardware.

## Scope

- One pretrained detector, one labeled scene-text benchmark, one selected
  inference block, and one fixed approximation choice.
- IREE is the initial compiler/runtime. ApproxMLIR is optional background or
  future infrastructure rather than a required integration dependency.
- Start with local Linux/WSL CPU execution; subsequently validate one Android CPU
  target before investing heavily in the transformation.
- Training, automatic precision search, runtime switching, multiple
  devices/backends, recognition, translation, tracking, and app development are
  outside scope.

The selected baseline is MMOCR DBNet / ResNet-18 / FPNC, trained on ICDAR2015,
using standard convolutions. Its architecture and pretrained weights are preserved.

## Completed Local Baseline

- [x] Create the locked Python/IREE/ONNX environment and verify the setup smoke test.
- [x] Inspect the pretrained model, supported operators, configuration, and license.
- [x] Pin the official checkpoint checksum and a real upstream scene image.
- [x] Implement the inference adapter and preserve normalization, resizing, padding,
  and quad extraction.
- [x] Validate against the original pinned inference computations on two synthetic
  shapes and one scene image: exact probability maps and 22 matching regions.
- [x] Save probability/mask visualizations, boxes, tensor inputs, and run metadata.
- [x] Profile disjoint model blocks and operators; measure the uninstrumented
  network and image-processing stages separately.
- [x] Export and compile the unchanged graph with stock IREE; verify the demo maps
  within 4.23e-6 and all 22 region geometries.
- [x] Collect initial whole-model and isolated compiled-kernel CPU timings.
- [x] Run initial CPU thread/resolution experiments and existing stock-IREE flag checks.
  Save raw samples, output agreement, intermediate IR, and exact commands.
- [x] Add one command for labeled accuracy, profiling, prediction agreement,
  and fail-closed quality checks, with pinned MMEval/SciPy dependencies.
- [x] Evaluate the unchanged PyTorch detector on all 500 ICDAR2015 test images.
- [x] Compare IREE on five identical labeled images and exercise negative controls.

The task-specific exception authorized the pretrained model, profiling,
validation, and necessary dependencies. Subsequent compiler implementation
returns to the default policy in AGENTS.md.

The owner separately authorized the combined evaluation framework as initial
setup. This exception does not authorize implementing the compiler optimization.

## Initial Observations

The local pilot uses a Ryzen 7 3700X CPU, four threads/workers, batch size one,
and a padded input shape of 1x3x736x1248.

The first PyTorch profile ranked the prediction head at about 36% and the
feature-fusion neck at about 26% of instrumented network time. The initial IREE
kernel ranking highlights the high-resolution neck smoothing convolution
(`neck.smooth_convs[0]`) and the head's first convolution. These observations
are candidates for investigation, not a final optimization choice.

The initial stock-IREE whole-network median was about 11.1 seconds on this host,
compared with about 0.79 seconds for the initial PyTorch network run. This means
existing compiler layout/codegen choices need attention before declaring a fair
final IREE baseline. Both measurements are preliminary; they do not establish a
mobile result or a precision-related opportunity.

The standalone kernel timings use dummy buffers and cannot be summed as an
end-to-end breakdown. Check source mappings again when flags or shapes change.
The demo image is unlabeled, so no detection F1 has been measured.

## Initial Experiments: October 14

PyTorch full-resolution network medians were 1984 ms (1 thread), 823 ms
(4 threads), and 651 ms (8 threads). Half resize limits reduced the padded
input from 736x1248 to 384x640 and the four-thread network median to 206 ms,
but changed the detected region count from 22 to 23. This is not a compiler
speedup or evidence of improved detection accuracy.

The clean four-worker IREE pilots measured stock O3 at 11.38 seconds,
channels-last plus transpose propagation at 19.04 seconds, and the
channels-last/im2col/tiled-microkernel variant at 12.97 seconds. Each completed
run preserved all 22 region geometries, with probability differences below
6e-6. The layout conversion changes all 31 convolutions in intermediate IR.
These checks have not produced a faster stock configuration or established a
final optimized baseline.

The standalone im2col and combined layout/im2col timing attempts exceeded
their subprocess limits and are excluded. An early overlapping layout timing
is also excluded and was repeated cleanly. Timeout cleanup now terminates
native child processes as well as their launcher.

The four-thread PyTorch profile places the neck and head at about 30% each.
Keep their high-resolution convolutions as candidates; investigate the compiled
slowdown before selecting the precision transformation. Full results and caveats
are in the local ignored `results/initial_experiments/report.md`.

## Labeled Accuracy and Profiling

The complete PyTorch test run achieved precision 0.8842, recall 0.7573,
and F1 0.8159 at the published-protocol best threshold (0.7), versus the
checkpoint's published F1 0.8169. The 0.10-percentage-point reproduction gap
has not yet been attributed to a specific cause.

The initial fixed operating threshold remains 0.5: precision 0.8098,
recall 0.7829, F1 0.7961. Report both operating-point and best-threshold
results; do not confuse confidence-threshold differences with compiler effects.
Freeze the operating point before optimizing; do not retune it per candidate.

The five-image IREE smoke comparison had zero measured P/R/F1 loss against
the same five PyTorch images. Maps differed by at most 3.82e-6 and all matched
region geometries had IoU 1.0. This is NOT full IREE accuracy evaluation.

Desktop CPU timings were about 848 ms median network time across the 500
images, 840 ms for the representative warm PyTorch profile, and 13.47 seconds
for the representative IREE VM invocation. These are not mobile results.

Fourteen scorer/guard unit tests pass. Empty predictions are rejected, a
different reference dataset causes a nonzero exit, and all-ignored subsets
cannot claim accuracy. Default regression budgets allow no precision, recall,
or F1 drop; approximation mode relaxes numerical agreement, not quality checks.

Use the one-command workflow in README.md. Completed results are in the ignored
`results/icdar2015_validation/`; its reference predictions and dataset manifest
can be used for later same-data comparisons.

## Next Small Tasks

- [ ] Review the model and profiling scripts together; explain the selected
  convolution's inputs, outputs, and role in feature fusion.
- [ ] Repeat detection/profiling on 3-5 distinct saved scene images.
- [ ] Check existing IREE layout and codegen options, verify their effect in the
  generated IR, and compare equivalent inputs and worker settings. Initial
  layout/im2col/tiling checks are complete; further investigation remains.
- [ ] Establish the final stock-IREE control after those checks. Preserve raw
  timings, compiler flags, correctness comparisons, and hardware metadata.
- [ ] Confirm the narrow compiler contribution with the instructor and write the
  one-page proposal with concrete tasks and effort estimates.
- [x] Select ICDAR2015 test data and precision/recall/F1/latency metrics.
- [ ] Investigate the small published-score reproduction gap if exact reproduction
  is required; preserve the measured reference rather than changing gates to pass.
- [ ] Keep tuning/calibration inputs separate from final test inputs.
- [ ] Confirm CPU/GPU feasibility on the phone and choose one target before
  committing to a precision transformation. Desktop bottleneck rankings are provisional.
- [ ] Run the unchanged control on one Android CPU target and check its outputs.
- [ ] Verify useful lower-precision execution for the candidate block, including
  conversion overhead; implement at most one compiler transformation.
- [ ] Compare the final control, relevant existing precision choices, and the
  selected-block version. Record sustained timings and thermal conditions.

## Local Outputs and Commands

See README.md for portable setup and run commands. Completed pilot artifacts are:

- `results/local_dbnet/`: first PyTorch detections, timing samples, and block profile.
- `results/reference_validation.json`: pinned upstream-module comparisons.
- `artifacts/iree_dbnet_verified/`: stock-IREE correctness checks, source IR,
  model benchmarks, isolated kernel rankings, and readable report.
- `results/initial_experiments/`: thread/resolution study, stock repeat,
  combined findings report, and excluded-pilot records.
- `results/layout_initial/`, `results/tiled_initial/`: clean compiler comparisons.
- `results/layout_im2col_initial/`: clean combined benchmark timeout and logs.
- `results/icdar2015_validation/`: full PyTorch labeled baseline, five-image
  IREE smoke comparison, profiles, predictions, integrity manifest, and source snapshots.
- `results/validation_smoke1/`: initial five-image combined workflow check.

These outputs are local and ignored. Reproduce them using the documented scripts
instead of committing generated data or host-specific compiled binaries.

## Course Deliverables

| Due | Deliverable |
| --- | --- |
| October 22, 11:59 p.m. Champaign local time | One-page proposal with team names, problem, planned implementation, tasks, and effort estimates. |
| November 13-19 | Ten-minute TA meeting; email the one-page progress report beforehand. Demonstrate tested, non-trivial project code. |
| December 9 | Final report up to five pages in two-column format, excluding references/appendix; code and experimental data archive with installation/run instructions. |

**Next goal:** review the accuracy/performance baseline, freeze its operating
point, and validate the chosen phone target before selecting a compiler change.
