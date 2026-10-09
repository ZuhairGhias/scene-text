# CS 521: Mobile Scene-Text Compiler Optimization

This project investigates compiler optimizations for faster English scene-text
detection on mobile devices. The detector identifies boxes or polygons containing
text. The research will evaluate inference speed and detection accuracy using a
pretrained model, IREE, and potentially ApproxMLIR.

DBNet with a ResNet-18 backbone is the current candidate. The checkpoint,
implementation, and compiler change will be selected after feasibility checks.
Training, text recognition, translation, tracking, and application development
are outside the current scope.

## Current Status

The repository contains a reproducible Python environment and an ONNX-to-IREE
CPU smoke test. The test has previously passed. A detector baseline, ApproxMLIR
integration, and mobile execution have not yet been implemented.

The instructor has given positive feedback on the general direction. The precise
research contribution remains to be confirmed. See [CURRENT_PLAN.md](CURRENT_PLAN.md)
for the tasks leading to the proposal and baseline.

## Getting Started

The current environment targets Linux x86-64, including Ubuntu in WSL2. It uses
Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
From the repository root in a Linux shell:

```bash
uv sync --locked
uv run --locked python scripts/smoke_test.py
```

The first sync downloads the dependencies. IREE compiler and runtime packages
are pinned to 3.11.0; `uv.lock` records the resolved environment. An existing local
uv installation in `.tools/` can also be used via `.tools/uv`.

The smoke test creates a tiny addition/ReLU model, imports it from ONNX, compiles
it for the host CPU, and checks the output against NumPy. Successful completion
prints `PASS`. Generated files are written to `artifacts/smoke/`. This check does
not measure detector performance. CUDA and Android tools are unnecessary for it.

ApproxMLIR compatibility with this IREE version and the ONNX import path must be
checked separately before setting up that compiler workflow.

## Repository Layout

- `AGENTS.md`: agent assistance and editing policy.
- `CURRENT_PLAN.md`: milestones, checklists, and course deadlines.
- `pyproject.toml`, `uv.lock`, `.python-version`: Python environment specification.
- `scripts/smoke_test.py`: initial compiler/runtime check.
- `artifacts/`, `models/`, `data/`, `results/`: ignored local outputs and downloads.

Commit source and reproducibility notes. Keep environments, downloaded weights,
datasets, and generated outputs local. Record sources, checksums, licenses, and
commands so another contributor can reproduce an experiment. Recreate `.venv`
on each machine rather than copying it; compiled artifacts may depend on the host.

## References

- [DBNet paper](https://arxiv.org/abs/1911.08947)
- [DBNet implementation](https://github.com/MhLiao/DB)
- [IREE ONNX import](https://iree.dev/guides/ml-frameworks/onnx/)
- [IREE benchmarking](https://iree.dev/developers/performance/benchmarking/)
- [IREE Android deployment](https://iree.dev/building-from-source/android/)
- [ApproxMLIR implementation](https://github.com/uiuc-arc/approxMLIR)
- [ApproxMLIR paper](https://proceedings.mlsys.org/paper_files/paper/2026/file/bbd3e0e9913824bbc46e7e87b11461ae-Paper-Conference.pdf)

AI assistance was used for the initial environment scaffold and documentation.
Research implementation follows the contributor-authored workflow in AGENTS.md;
assistance should be acknowledged in course submissions.
