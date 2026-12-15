# Current project plan and team checklist

Updated November 3, 2026. This document consolidates the proposal-stage plan and
shared checklist into one active plan. Owners, scope, and scheduling are
provisional; update them as evidence changes. Earlier plans remain in Git history.

## Project question and comparisons

Can one targeted compiler approximation make pretrained DBNet faster on a mobile
device while keeping detection quality within an agreed budget?

The proposal's planned approach is mixed precision for a selected part of DBNet,
managed through ApproxMLIR or a small extension to its supported workflow. The
exact transformation, integration route, target block, mobile backend, and numeric
quality budget remain to be finalized from compatibility checks and measurements.

Use the pretrained MMOCR DBNet / ResNet-18 / FPNC detector; training is outside
scope. Text recognition, translation, tracking, and camera-application development
are also outside scope. Start with saved images and a command-line mobile runner.

Compare three versions with the same weights, preparation, inputs, and
postprocessing: PyTorch reference, unmodified IREE control, and modified IREE.
The contribution's speedup is unmodified-IREE latency / modified-IREE latency
on the same device/backend. Measure detection precision, recall, and F1 as well
as latency. A faster isolated layer is an intermediate result; report its effect
on the whole detector.

## How to use this checklist

- Pick an unchecked task with satisfied dependencies. Put the task ID in the
  branch/PR description and identify the owner and reviewer.
- Each owner supplies the commands, source/tool revisions, evidence location,
  and remaining limitations needed for another teammate to reproduce the result.
- Check a task only after its completion criteria are met and a teammate has
  reviewed the evidence. Small implementation commits can precede task completion.
- Open tasks mean evidence has not been integrated here; work may already exist
  on another branch or machine. Review existing work before rebuilding it.
- Keep model weights, dataset archives, compiled artifacts, and raw measurements
  outside Git. Commit code, setup instructions, small written summaries, and
  manifests with hashes and shared artifact locations.
- Change this document when a dependency, target, owner, or scope changes. Record
  the reason in the decisions section. Additional previews are optional.

## Verified starting point

These foundations are present on `zuhair/baseline` through `44e0986`:

- [x] Locked Python 3.12 environment and ONNX-to-IREE CPU setup smoke test.
- [x] Pinned pretrained MMOCR DBNet / ResNet-18 / FPNC weights and downloader.
- [x] ICDAR2015 test-data setup: 500 images and 500 matching annotation files.
- [x] PyTorch preparation, backbone, neck, head, and strict inference-weight loading.
- [x] Single-image region extraction, scores, original-coordinate boxes, and overlay.
- [x] CPU/CUDA network benchmark and GPU block/convolution profiling.

The detector has not yet been independently verified against upstream MMOCR on
this branch. Full-test-set F1, actual DBNet execution through IREE, ApproxMLIR
integration, and phone execution still need reproducible evidence here. Reports
on the separate baseline-evaluation branch are useful leads, not completed runs.

Current PyTorch profiling suggests `neck.smooth_convs.0.conv` and
`det_head.binarize.0` as small candidates. Both are 3x3 convolutions mapping
`[1,256,184,328]` to `[1,64,184,328]` for the current input. The whole neck is a
larger candidate. Recheck the bottleneck in the intended compiled backend.

## Ownership and immediate independent work

Assignments follow the proposal; owners can agree to swap tasks.

| Track | Primary owner | Default reviewer | Start now |
| --- | --- | --- | --- |
| Detector correctness, accuracy, desktop stock-IREE control | Zuhair | Srijan | Z4: run unchanged DBNet through IREE; Z1/Z2 prepare the correctness contract |
| ApproxMLIR compatibility and compiler transformation | Srijan | Zuhair | S1: reproduce a supported example and record tool revisions |
| Mobile execution, profiling, and comparisons | Sam | Zuhair | M1/M2: identify the device/backend and run an IREE smoke test |
| Design choices and final evidence | All | Another teammate | T1: agree on interfaces and measurement boundaries |

The baseline walkthrough is currently paused for profiling. Resume the remaining
reference/accuracy work when it is needed for the shared milestones below; the
other two tracks can proceed independently now.

## Zuhair: reference and evaluation track

- [ ] **Z1 — Freeze the reference contract and reusable prediction boundary.**
  Needs: verified starting point. Review: Srijan.
  Keep the existing architecture and helpers; expose a small reusable prediction
  path instead of copying `infer.py` into evaluators. Document model/checkpoint
  identity, official source versions/license notices, resize/normalization/padding,
  pixel cutoff, region-score cutoff, candidate limit, expansion, minimum width,
  and coordinate rescaling. Match upstream's candidate-limit convention.
  Done when inference, evaluation, and compiled-output checking can share the
  same preparation and postprocessing without visualization or disk writes.

- [ ] **Z2 — Verify upstream agreement.**
  Needs: Z1. Review: Srijan.
  Compare the local adapter with the pinned original MMOCR computations on 3–5
  fixed images, covering preparation, probability maps, scores, and boxes.
  Record input IDs, versions, tolerances, differences, and reproduction commands.
  Done when differences are understood and a teammate can rerun the comparison;
  a matching tensor shape alone does not complete this task.

- [ ] **Z3 — Establish ICDAR2015 PyTorch accuracy.**
  Needs: Z1/Z2. Review: Sam.
  Use a documented ICDAR2015-compatible evaluator, including ignored `###`
  regions and the matching/IoU convention. Evaluate all 500 test images with a
  frozen configuration; verify image/annotation coverage and save predictions,
  precision, recall, F1, and an experiment manifest. Keep threshold sweeps and
  approximation tuning separate from final test evaluation.
  Done when the complete result is reproducible and any gap from published or
  reference-branch numbers is explained rather than hidden by retuning.

- [ ] **Z4 — Export and run unchanged DBNet through stock IREE.**
  Needs: the existing network and prepared input (available); coordinate with
  Z1 and start alongside Z2/Z3. Review: Srijan.
  Export the network, import it to MLIR, compile, and run the real pretrained
  model on one prepared input. Start with the current locked IREE version;
  coordinate version changes with S1. Establish desktop CPU execution, then the
  desktop GPU backend needed for comparison. Record every command, target,
  compiler option, and model/artifact hash. Retain a representative imported IR
  and a small input/golden-output artifact for teammates.
  Done when the actual detector runs through IREE and its output agrees with the
  reference within a stated tolerance. The existing tiny smoke test is separate.

- [ ] **Z5 — Establish compiled accuracy and desktop timing controls.**
  Needs: Z3/Z4. Review: Srijan.
  Run stock-IREE outputs through the same postprocessor/evaluator on all 500
  images. Record quality differences against PyTorch. Benchmark prepared-input
  network execution with warmups, repeats, thread/device settings, precision,
  shapes, and synchronization recorded. Measure preparation, transfer, and
  postprocessing separately where relevant. Investigate unexpectedly poor stock
  performance before treating it as an optimization opportunity.
  Done when a trustworthy stock-IREE accuracy/latency report is available, with
  a fair baseline configuration and limitations stated.

- [ ] **Z6 — Evaluate the modified detector and assemble comparison results.**
  Needs: Z3/Z5 and S5; mobile results come from M5. Review: Sam.
  Reuse the frozen evaluator to measure modified outputs; compare PyTorch,
  stock IREE, and modified IREE. Report absolute F1 change and same-backend
  whole-network speedup, including cast/call overhead. Preserve raw evidence and
  a concise results table. Report an unsuccessful approximation honestly.
  Done when desktop and mobile quality/performance claims are supported by the
  same recorded configurations and can be traced to source/artifact revisions.

- [ ] **Z7 — Open the baseline PR and revisit the model.**
  Needs: Z1; the PR may be a draft while measurements remain open. Review: Srijan
  or Sam before merge.
  Describe the implemented scope and pending evaluations accurately, link the
  evidence, and keep changes reviewable. After opening the PR, walk through the
  model again with Zuhair: backbone, FPNC, head, shapes, and weight loading.
  Optionally draw the requested layer/data-flow diagram. This learning review
  does not block Srijan's or Sam's independent work.

## Srijan: compiler and approximation track

- [ ] **S1 — Reproduce a supported ApproxMLIR example and toolchain.**
  Needs: none. Review: Zuhair.
  Record ApproxMLIR, IREE, LLVM, frontend, build options, patches, and hardware.
  Reuse existing feasibility work where possible and attach runnable commands
  and raw evidence. Separate demonstrated behavior from proposed integration.
  Done when another teammate can reproduce one supported transformation and its
  runtime/quality comparison with the recorded revisions.

- [ ] **S2 — Prove the detector integration route on a small real workload.**
  Needs: S1 and Z1; coordinate with Z4. Review: Zuhair.
  Establish how our exported graph or selected block enters ApproxMLIR/IREE.
  Use actual checkpoint weights and a known input; first reproduce an unchanged
  FP32 result. If a different frontend is necessary, document the reason, effort,
  and numerical comparison before proposing a full model port.
  Done when one real detector/block computation traverses the intended workflow
  and the required missing capability, if any, is concrete and bounded.

- [ ] **S3 — Map and profile candidate computations in compiled IREE.**
  Needs: Z4; use M3/M4 as mobile evidence becomes available. Review: Sam.
  Map candidate PyTorch blocks to imported operations and generated dispatches;
  fusion may change the boundaries. Measure stock compiled execution and identify
  the time-consuming operations, layouts, and precision support. Keep inclusive
  parent times separate from child/kernel times.
  Done when a candidate and fallback have measured compiled costs and a reason
  to expect the proposed transformation could help on the intended device.

- [ ] **S4 — Implement one selected compiler approximation.**
  Needs: S2 and the provisional target decision in T2. Review: Zuhair.
  Keep scope to one transformation, initially for one block or operation family.
  For mixed precision, specify exactly what is converted, accumulation/output
  types, weight handling, and the FP32 interface/cast boundaries. Identify our
  contribution relative to existing ApproxMLIR functionality and IREE options.
  Show the transformation in IR and add focused regression checks for selection,
  types, and outputs. Small feasibility prototypes can precede final tuning.
  Done when the unchanged and transformed variants build reproducibly from the
  same model and differ only in the documented transformation/configuration.

- [ ] **S5 — Test the tradeoff and hand off a reproducible variant.**
  Needs: S4; Z3 and the numeric quality budget are required for quality selection.
  Review: Zuhair, with Sam checking device compatibility.
  Use development inputs for configuration search. Include conversions and
  function-boundary overhead in timing. Check finite outputs and use the shared
  detector evaluator for quality; mask agreement alone is insufficient.
  Compare against relevant existing precision options. Record tested choices,
  selected configuration, failures, compiler revisions, and rebuild commands.
  Done when Zuhair and Sam can rebuild/run the same selected variant without
  Srijan's private environment or manual code edits.

## Sam: mobile track

- [ ] **M1 — Select and document one real device/backend.**
  Needs: none. Review: Srijan.
  Record device/SoC, OS, CPU/GPU, driver/runtime capabilities, target backend,
  available precision features, and access method. Choose one primary backend
  first; keep alternatives explicit. Coordinate compiler/runtime revisions with
  S1/Z4. Device identity and command-line access are enough to begin.
  Done when the target and a short setup/reproduction note are available.

- [ ] **M2 — Run an IREE smoke program on the phone.**
  Needs: M1. Review: Zuhair.
  Build or obtain the appropriate runtime/tools, transfer a small compiled
  example and fixed inputs, run it, and verify outputs. Record host/target build
  instructions and device commands. This can proceed before full DBNet export.
  Done when a teammate can repeat the phone smoke test; laptop CUDA execution
  does not substitute for this check.

- [ ] **M3 — Run stock DBNet on the phone and check outputs.**
  Needs: M2 and Z4. Review: Zuhair.
  Compile for the phone target, run fixed prepared inputs, and return device
  outputs for comparison with the reference. Use the shared postprocessor and
  coordinate metadata. Host-side box extraction is acceptable for initial
  network-only measurements; record where each stage executes.
  Done when unchanged DBNet runs on the chosen backend and output differences
  are understood. Share target configuration and artifact/input hashes.

- [ ] **M4 — Establish repeatable mobile stock timing and profiling.**
  Needs: M3. Review: Srijan.
  Measure warm repeated inference; record sample count, median/p90, input shape,
  threads, precision, backend, synchronization, device temperature/power state,
  and relevant background conditions. Separate cold startup, transfers, and
  postprocessing from resident-input network timing. Profile the compiled
  candidate regions when supported and feed findings to S3/T2.
  Done when repeated runs provide a credible control with variability reported.

- [ ] **M5 — Compare stock and modified IREE on the same phone.**
  Needs: M4 and S5. Review: Zuhair.
  Run both variants under equivalent settings. Provide phone-produced outputs
  for the shared full-test accuracy evaluation and measure whole-network timing
  as well as the targeted computation. Include casts and runtime overhead.
  Label network-only and complete-detector latency distinctly; a complete
  on-device latency claim requires on-device postprocessing too.
  Done when the mobile speed/quality comparison is reproducible, including a
  clear conclusion if the desktop gain does not transfer to the phone.

## Shared decisions, review, and delivery

- [ ] **T1 — Agree on the experiment contract.**
  Lead: Zuhair; all review. Start now.
  Agree on the model/checkpoint, preparation/postprocessing, input/output shapes,
  artifact naming and hashes, primary desktop/mobile backends, timing boundaries,
  evaluator/protocol, tuning inputs, and final test set. Define how a teammate
  obtains ignored artifacts. Keep interfaces small and source-controlled.
  Done when the three tracks can exchange inputs/outputs without private glue.

- [ ] **T2 — Select the target and freeze the approximation design.**
  Lead: Srijan; all review. Needs: Z4/S2/S3 and initial mobile compatibility M3.
  Record the selected block, measured cost, expected benefit, transformation
  boundary, required compiler work, and fallback. Provisional prototyping can
  start here. Before selecting/tuning for quality, use Z3 to set a numeric F1
  loss budget and state whether it is absolute or relative. Record why the work
  is a compiler contribution and how it differs from existing flags.
  Done when implementation ownership and success/failure criteria are explicit.

- [ ] **T3 — Review and merge work in manageable PRs.**
  Lead: each task owner; reviewer is another teammate.
  Include task IDs, scope, reproduction commands, validation, and limitations.
  Check upstream attribution/license notices and keep generated assets ignored.
  Review shared interface changes before dependent tracks adopt them. The
  baseline PR/model walkthrough is Z7; compiler and mobile work get their own
  focused reviews. Done when reviewed changes are integrated and the checklist
  points to the evidence/PRs.

- [ ] **T4 — Prepare the progress meeting/report.**
  Lead: all; Zuhair assembles accuracy/control evidence, Srijan compiler evidence,
  Sam device evidence. The proposal targets November 13 for the report; the
  recorded course milestones list a November 13–19 meeting window. Prepare a
  one-page progress report to send before the ten-minute TA meeting; confirm the
  scheduled slot and current submission instructions.
  Include actual status of all three variants, a measured target, demonstrated
  compiler/device work, current results, and integration risks with a fallback.
  Use a short reproducible demonstration; do not present preliminary timings as
  full-dataset accuracy or completed mobile evidence.

- [ ] **T5 — Complete the final comparison and reproducibility handoff.**
  Lead: all. Needs: Z6/M5 and reviewed compiler work.
  Produce the final report, plots/tables, source archive, artifact manifest, and
  installation/run instructions. Have a teammate reproduce the documented path
  from a clean checkout. Explain unsuccessful results and remaining limitations.
  The recorded course milestones list December 9 for final submission and a
  five-page two-column report excluding references/appendices; confirm current course
  instructions when scheduling delivery. After the final PR is open, revisit
  the model/compiler/mobile path together and update the layer diagram if useful.

## Handoff milestones and commit boundaries

| Milestone | Evidence | Enables |
| --- | --- | --- |
| Reference trusted | Z1–Z3 | Reliable quality constraints and comparisons |
| Compiler/device route works | Z4, S1/S2, M1–M3 | Target choice and portable experiment interfaces |
| Target justified | S3, M4, T2 | Focused compiler implementation |
| Variant reproducible | S4/S5 | Desktop/mobile quality and performance comparisons |
| Result supported | Z5/Z6, M5 | Progress/final claims |
| Work reviewed and reproducible | Z7, T3–T5 | Team handoff and submission |

Commit after a coherent task substep has been verified: prediction interface,
upstream comparison, evaluator, export/run path, profiling, compiler proof,
transformation, or mobile runner. Keep formatting/editor changes separate from
research behavior when practical. A milestone can span several small commits.

Near-term sequence: start Z4, S1, and M1/M2 in parallel; finish T1 and reference
checks; run the real detector on IREE and the phone; use compiled profiles to
choose the target; implement one variant; evaluate its speed/quality tradeoff.
The proposal's November 10 preliminary mobile-result target is a planning target
subject to the compatibility evidence, not a claim of completed work.

## Decisions and evidence index

| Date | Decision/status | Evidence or next update |
| --- | --- | --- |
| November 3 | Preserve proposal ownership: Zuhair baseline, Srijan compiler, Sam mobile | Owners may revise assignments here |
| November 3 | Pretrained model and data fixed; local single-image detection and profiling work | Source snapshot through 44e0986; reproduce with setup_assets.sh, scripts/infer.py, scripts/benchmark.py |
| November 3 | Main baseline accuracy checklist temporarily paused to choose a target | PyTorch neck/head profile is preliminary; confirm compiled/device costs in S3/M4 |
| November 3 | Primary mobile backend, exact ApproxMLIR route, final target, and F1 budget remain open | Fill in M1, S2, T2; link task evidence and PRs as they land |
| November 27 | T2 provisional: FP16 backbone stages (stage 3 first) on Arm CPU via ApproxMLIR func_substitute; S4 adds a transform that generates the FP16 region automatically; GPU not targeted | approxmlir/T2_DECISION.md; S3 profile in approxmlir/README.md (Grace Arm CPU 1.78x, casts small everywhere). Open: Arm stage sweep, F1 budget from Z3, Pixel rerun targeting its CPU |

References: [MMOCR model config](https://github.com/open-mmlab/mmocr/blob/v1.0.1/configs/textdet/dbnet/_base_dbnet_resnet18_fpnc.py),
[ApproxMLIR](https://github.com/uiuc-arc/approxMLIR),
[IREE ONNX import](https://iree.dev/guides/ml-frameworks/onnx/),
[IREE Android tools](https://iree.dev/building-from-source/android/),
[IREE benchmarking](https://iree.dev/developers/performance/benchmarking/).

AI assistance was used to draft and consolidate this plan. Contributors review
and maintain its assignments, evidence, and research decisions under
[AGENTS.md](AGENTS.md).
