# Current Plan: Reference Detector and Compiler Feasibility

Updated October 9, 2026.

## Goal

Establish a fair, reproducible local scene-text detector baseline and identify one
feasible compiler contribution for the October 22 proposal. Start with saved
images on Linux/WSL. Check mobile execution after the local IREE detector works
and before investing heavily in an optimization.

The candidate is pretrained DBNet with ResNet-18. IREE provides compilation and
execution; ApproxMLIR is being investigated for one approximation, potentially
mixed precision. Model compatibility and a useful speedup remain unverified.

## Completed Setup

- [x] Create the Python 3.12 environment with locked IREE/ONNX dependencies.
- [x] Import, compile, and execute a tiny ONNX computation on CPU; verify output.

This is environment validation. No detector or performance baseline exists yet.

## Track A: Reproduce the Detector

- [ ] Select the exact implementation and pretrained checkpoint. Record source,
  license, version, and weights checksum.
- [ ] Inspect required operators and dependencies, including any custom
  deformable convolutions, before choosing the installation/export path.
- [ ] Run the original implementation on one saved image and draw its text regions.
- [ ] Repeat on 3-5 fixed images; save predictions and the command used.
- [ ] Explain the inference path: image preparation, feature extraction,
  probability map, thresholding, and box/polygon extraction.

**Deliverable:** repeatable detections and a short walkthrough of the inference
code. Preserve the checkpoint's expected preparation and postprocessing settings.

## Track B: Check ApproxMLIR Feasibility

- [ ] Ask the instructor for a supported example and compatible tool revisions.
- [ ] Run one small supported example with original and approximate computations.
- [ ] Check how the detector's exported graph could enter that workflow. The
  paper's ML examples use JAX; the existing scaffold uses ONNX.
- [ ] Identify existing support, one small missing capability, and an alternative
  scope if the intended path is impractical. Confirm the contribution with staff.

**Deliverable:** a working example and concrete integration notes. Contributors
can work on these two tracks independently and compare progress weekly.

## Integrate: Establish the Stock-IREE Control

- [ ] Export the chosen detector's inference graph and compile with stock IREE.
- [ ] Compare probability maps and detected regions against the reference.
- [ ] Benchmark using suitable existing compiler/runtime settings, fixed input
  size, warmups, repeated measurements, and recorded thread settings.
- [ ] Measure model execution and box extraction separately, plus total latency.
- [ ] Profile the actual inference computations before selecting an optimization.

**Deliverable:** local correctness comparisons, preliminary timings, and a
performance breakdown. These timings describe the development machine.

## Proposal and Subsequent Evaluation

- [ ] Agree on one contribution and distinguish it from existing compiler options.
- [ ] Choose one labeled benchmark and metrics: detection precision, recall, F1,
  and inference latency. Separate tuning inputs from final evaluation inputs.
- [ ] Include relevant existing precision settings if pursuing mixed precision.
- [ ] Write the one-page proposal with concrete tasks and effort estimates.
- [ ] After local compilation works, run the unchanged control on one mobile
  backend. Verify outputs before making mobile performance claims.
- [ ] Implement one narrow change, evaluate it, and preserve reproducible results.

Training, recognition, translation, tracking, and application development remain
outside scope. Differentiable Binarization mainly supports training; inspect the
exported inference graph to determine which computations actually execute.

## Course Deliverables

| Due | Deliverable |
| --- | --- |
| October 22, 11:59 p.m. Champaign local time | One-page proposal PDF with team names, problem, implementation summary, tasks, and effort estimates. |
| November 13-19 | Ten-minute TA progress meeting; email the one-page progress report beforehand. Demonstrate tested, non-trivial project code. |
| December 9 | Final report up to five pages in two-column format, excluding references/appendix; code and experimental data archive with installation/run instructions. |

**Next step:** choose and inspect one detector implementation/checkpoint, then
produce text-region detections on one saved image. In parallel, investigate a
supported ApproxMLIR example.
