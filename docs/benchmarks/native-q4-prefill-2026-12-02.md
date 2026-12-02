# Native Q4 prefill on the Ryzen 9 9955HX3D

The December 2 comparison pairs the published 0.8B executable with the optimized native build and ik_llama.cpp on the same laptop. Native uses the same 466,156,736-byte checkpoint in both cases. The IK IQ4_K_R4 + Q8 map has the same 466,124,032 bytes of tensor payload. The [release comparison](native-q4-2026-12-02.md) covers the other quantizations.

The optimized native build gains 12.1% on a 512-token prompt and 10.3% on a 4,096-token prompt at B1. IK completes the shorter prompt 6.7 ms sooner. Native leads IK by 3.9% in throughput at 4,096 tokens.

## Performance

All rates are median tokens per second. B16 reports aggregate throughput for sixteen requests. The prefill timer includes the first full-vocabulary logits. Decode covers the following 127 forced positions.

| Workload | Native v0.4.0 | Optimized native | Native change | IK IQ4_K_R4 + Q8 map |
| --- | ---: | ---: | ---: | ---: |
| Prefill, 512-token prompt, B1 | 3,423.8 | 3,839.0 | +12.1% | 4,041.0 |
| Prefill, 4,096-token prompt, B1 | 3,072.8 | 3,388.7 | +10.3% | 3,261.9 |
| Prefill, 512-token prompts, B16 | 3,483.8 | 3,879.6 | +11.4% | 2,807.6 |
| Decode after 512 prompt tokens, B1 | 116.3 | 116.2 | -0.1% | 115.8 |
| Decode after 4,096 prompt tokens, B1 | 101.4 | 101.3 | -0.1% | 103.7 |
| Decode after 512 prompt tokens, B16 | 633.2 | 634.4 | +0.2% | 408.0 |

Each case used eight threads pinned to CPUs 0–7, a context limit of 16,384, the same prompt and output token IDs, and one warmup. The sequential runner reversed the case order on alternate rounds. The table includes every measured run in its median, seven at B1 and five at B16. The IK B16 binary uses the release comparison's larger graph capacity. Some passes showed substantial timing variation. The [measurement record](../results/native-q4-prefill-2026-12-02/measurements.json) includes individual samples, RSS, system telemetry summaries, input hashes, executable and shared-library hashes, and the runner matrices.

## Implementation and selection

- The H128 input packer computes the 32 identity-basis Q8 gate outputs of each DeltaNet input projection from the same normalized activations. Each worker owns four tokens and writes the corresponding output tail. This path uses the four-token AVX-VNNI Q8 kernel. In the first isolated screen, gate packing alone raised median B1 prefill from 3,461 to 3,653 tokens/s at 512 tokens and from 3,093 to 3,247 at 4,096.
- The AVX-512 VNNI prefill kernels use 32 output rows and four prompt tokens per inner tile for the nonlinear Q4 panel and for larger packed Q8 products. Fewer integer and FP32 accumulators are live at once. The existing per-block scale and FMA order are preserved. Tests also covered wider row tiles, transposed token lanes and explicit instruction-level broadcasts.
- The AVX-512 DeltaNet scan computes the next token's decayed key dot while the current updated state is in a register. The final iteration writes the updated state for the next chunk.
- Packed 0.8B Q8 input projections can normalize in their activation workers. Eligible Native Q4 chunks add the preceding MLP residual in the next layer's input preparation. The long-context AVX-512 attention packer widens 16 FP16 key/value channels at a time and shares its key transpose with the existing eight-channel packer.

A separate instrumented series measured the summed wall time inside the native matrix calls. At P512 the Q4 calls fell from 72.60 to 69.62 ms and the packed Q8 calls from 20.48 to 17.23 ms. At P4096 the corresponding times fell from 560.20 to 537.89 ms and 151.24 to 124.46 ms. The full-attention stage at P4096 fell from 284.57 to 274.11 ms. Each figure is the median of three runs with one output position.

## Quality and regression coverage

Full FP32 vocabulary dumps matched the release byte for byte for four forced positions after prompts of 31, 33, 131, 512 and 4,096 tokens. All per-position measurements in the published BF16 comparison also matched the release CSVs byte for byte.

| Scoring fixture | Positions | Optimized PPL | Mean KL from BF16 (nats) |
| --- | ---: | ---: | ---: |
| Mixed | 1,024 | 6.08669 | 0.034897 |
| WikiText-2 | 8,192 | 14.79734 | 0.035432 |

The [quality fixtures and teacher hashes](../results/native-q4-2026-12-02/quality.json) identify every window and the scoring convention. CPU tests cover row and K-panel tails, the Q8 gate projection with materialized and fused RMSNorm, residual outputs, and the paged and contiguous FP16 attention caches.

The 2B and 4B deployment checkpoints also ran through the sequential prefill comparison on this Ryzen. These B1 cases returned a single set of logits, with one warmup and three measured runs. A separate four-position full-vocabulary comparison checked bit parity at each size and length.

| Model | Prompt tokens | Release tokens/s | Optimized tokens/s | Change |
| --- | ---: | ---: | ---: | ---: |
| 2B | 512 | 1,759.1 | 1,774.4 | +0.9% |
| 2B | 4,096 | 1,697.4 | 1,705.9 | +0.5% |
| 4B | 512 | 711.9 | 716.9 | +0.7% |
| 4B | 4,096 | 652.3 | 661.8 | +1.5% |

Build the native runner from `5a103fa48e78` in Release mode. The comparison used GCC 16.2.1 and IK revision `aa4fb11b2090`. To repeat an individual series, extract its matrix from the JSON record, substitute the local executable and model paths, and run `scripts/benchmark-inference-seq.ps1 -Matrix <matrix.json> -OutputDir <directory> -Affinity 255 -WarmupRuns 1 -Runs <count>`.
