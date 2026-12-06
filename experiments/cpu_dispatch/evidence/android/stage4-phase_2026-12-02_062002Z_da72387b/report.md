# Android DBNet / IREE CPU benchmark

- model_name: DBNet FP32 stage4-phase
- variant: stage4-phase-fp32
- device: Google Pixel 10 Pro
- android: 17 / API 37
- abi: arm64-v8a
- app_version: 0.3.1
- runtime_revision: 89ece87b89852100c0a4ac3d515e14842d090967
- fixture_id: dbnet-small-v1
- fixture_contract: dbnet-small-v1
- input_shape: [1,3,192,320]
- workers: 2
- preset: cpu-2w-10warmup-50measure-v1
- warmups_completed: 10
- measurements_completed: 50
- model_sha256: 4cb4efb26a31c4bef99ffbb315643dc47703d6dce8391f15748735d70067f8b7
- input_sha256: 4aa3aaac2ca701c0527c3fd629f15566dab856f86fcb71f9536007f01b1d5bb0
- reference_sha256: 05b2470ac735b676cd27cc7fcce46b6f6888070edf9b858d68e00fb979cce085
- started_utc: 2026-12-02T06:20:02.730326Z
- finished_utc: 2026-12-02T06:21:09.539026Z

## Outcomes

- Completion: COMPLETE
- Execution: PASS
- Numerical agreement: PASS
- Labeled detection quality: NOT EVALUATED

Maximum absolute difference: 3.874301910400391E-6; rtol=1e-4, atol=1e-4 (addition requires exact agreement).

## Warm invocation timings

| Median ms | p95 ms | Minimum ms | Maximum ms |
| ---: | ---: | ---: | ---: |
| 1073.761 | 1168.990 | 1025.345 | 1185.209 |

## Measurement context

Synchronous IREE local-task invocation, two workers, inputs prepared before timing. Native monotonic clock; p95 uses nearest rank. Excludes loading, prior-output release, input preparation, output readback, correctness comparison, and rendering. Internal invocation allocations remain included.

Thermal status before/after: 0 / 0 (Android codes: 0 none, 1 light, 2 moderate, 3 severe, 4 critical, 5 emergency, 6 shutdown; -1 unavailable).

One fixed fixture checks numerical agreement, not detection precision/recall/F1. Emulator results do not establish physical-phone performance. Compare only identical fixtures, devices, runtimes, and presets. Compilation metadata and every raw sample are in results.json.
