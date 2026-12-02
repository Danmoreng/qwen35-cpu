# Single-request Q4 decode on the Ryzen 5 7600

Commit `1c1b7b0` changed the AVX-512 VNNI dispatch for a single H128/Q4-G32-DOT4 activation vector. Its 256-bit kernel handles eight output rows at a time. The previous 512-bit kernel pairs two eight-row weight tiles and reuses the activation broadcasts across sixteen rows. Both kernels implement the same dot product. The dispatch affects the dense projections for each output token and the vocabulary head. Multiple input vectors use a separate matrix-multiply path.

On AMD family 19h processors with AVX-512 VNNI, the Q4 matrix-vector product and fused greedy argmax now select the sixteen-row kernel. It delegates an eight-row remainder to the existing 256-bit kernel. The backend still identifies as AVX-512 VNNI in both builds.

## Single-request commit replay

| Build | Median decode tok/s | Measured range |
| --- | ---: | ---: |
| Before the pull (`edfbd26`) | 115.51 | 111.52–116.05 |
| Parent of the dispatch change (`a1549a1`) | 115.71 | 112.16–116.40 |
| Dispatch change (`1c1b7b0`) | 111.66 | 108.23–112.43 |
| Pulled main (`2d5a23a`) | 111.06 | 107.89–111.84 |
| Pulled main with Zen 4 dispatch fix | 115.07 | 110.34–115.99 |

The pulled build and a kernel-only variant also ran in a separate three-run screen. Switching only the matrix-vector and argmax dispatch to the sixteen-row kernel raised forced decode from 108.83 to 115.80 tok/s. The checkout before the pull measured 114.97 tok/s in that series.

## Paired validation

| Workload | Stock tok/s | Fixed tok/s | Change |
| --- | ---: | ---: | ---: |
| 0.8B forced decode, B1 P512 | 110.70 | 115.78 | +4.59% |
| 0.8B greedy decode, B1 P512 | 111.87 | 116.35 | +4.01% |
| 2B forced decode, B1 P512 | 49.29 | 49.12 | −0.36% |
| 4B forced decode, B1 P512 | 21.95 | 22.03 | +0.40% |
| 0.8B forced decode, B16 P512 | 591.24 | 590.37 | −0.15% |
| 0.8B forced decode, B16 P4096, shared 4,095-token prefix | 324.51 | 323.72 | −0.24% |
| 0.8B prefill, B1 P4096 | 1,517.08 | 1,504.63 | −0.82% |

GCC 16.2.1 Release, six physical cores pinned to CPUs 0–5, FP16 KV. The sequential runner reversed case order on alternate rounds and discarded one warmup per case. The commit replay uses seven measured runs per build. The other medians use three. P512 decode counts 127 forwards for 128 outputs per request. Batch rates aggregate all 16 requests. The P4096 batch counts 31 decode forwards per request after prefix setup. Prefill counts model-forward tokens.

The stock and fixed CLI emitted bitwise-identical logits across all 248,320 vocabulary entries at each of the 128 forced positions. The greedy benchmark produced the same 128 token IDs in every run. The updated build passed all 26 CTest checks and the model-backed HTTP server smoke test.

[Per-run results, replay inputs, binary hashes and logit checksums](../results/zen4-b1-decode-2026-12-02.json)
