# Android DBNet / IREE CPU benchmark

- model_name: DBNet ApproxMLIR FP32 control
- variant: approxmlir-knob0-fp32
- device: Google Pixel 10 Pro
- android: 17 / API 37
- abi: arm64-v8a
- app_version: 0.1.0
- runtime_revision: e4a3b0405d7d23554da26403658d0e8c3c5ecf25
- fixture_id: dbnet-small-v1
- input_shape: [1,3,192,320]
- workers: 2
- preset: cpu-2w-10warmup-50measure-v1
- warmups_completed: 10
- measurements_completed: 50
- model_sha256: 8cff3dbaacd7c839162e017be1f45cd2ff7928b9d74c01dcd9558b5f86d51a94
- input_sha256: 4aa3aaac2ca701c0527c3fd629f15566dab856f86fcb71f9536007f01b1d5bb0
- reference_sha256: 05b2470ac735b676cd27cc7fcce46b6f6888070edf9b858d68e00fb979cce085
- started_utc: 2026-11-17T05:01:36.954396Z
- finished_utc: 2026-11-17T05:03:19.124555Z

## Outcomes

- Completion: COMPLETE
- Execution: PASS
- Numerical agreement: PASS
- Labeled detection quality: NOT EVALUATED

Maximum absolute difference: 3.5762786865234375E-6; rtol=1e-4, atol=1e-4 (addition requires exact agreement).

## Warm invocation timings

| Median ms | p95 ms | Minimum ms | Maximum ms |
| ---: | ---: | ---: | ---: |
| 1541.697 | 2104.911 | 1420.411 | 2164.349 |

## Measurement context

Synchronous IREE local-task invocation, two workers, inputs prepared before timing. Native monotonic clock; p95 uses nearest rank. Excludes loading, prior-output release, input preparation, output readback, correctness comparison, and rendering. Internal invocation allocations remain included.

Thermal status before/after: 0 / 0 (Android codes: 0 none, 1 light, 2 moderate, 3 severe, 4 critical, 5 emergency, 6 shutdown; -1 unavailable).

One fixed fixture checks numerical agreement, not detection precision/recall/F1. Emulator results do not establish physical-phone performance. Compare only identical fixtures, devices, runtimes, and presets. Compilation metadata and every raw sample are in results.json.
