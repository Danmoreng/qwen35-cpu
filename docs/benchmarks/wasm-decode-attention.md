# WASM SIMD full attention during decode

The qwen35-cpu WASM backend now runs a paired-head SIMD kernel for single-token full attention with a contiguous FP32 KV cache and a head width of 256. The kernel packs two query heads together and computes eight cache positions per tile. Both query heads share each value load when accumulating the outputs. SIMD keeps the scalar FP32 accumulation order over columns and over context positions.

![Previous and updated H128 versus Tesseracted pure Q4_K on a Ryzen 5 7600.](../results/wasm-decode-attention-2026-11-29/decode.png)

## End-to-end greedy text generation

Median decode tokens/s, one warmed request per measurement. The confirmation series reversed the case order of the initial series. Each series used one discarded warmup round and three measured rounds. Both workloads generated 128 tokens after the first prediction. The 32-step row measures the first 32 steps of the same short-context requests.

| Prompt tokens | Decode steps | Previous H128 | SIMD H128 | LLM.OS pure Q4_K | Change vs previous | SIMD vs LLM.OS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 32 | 92.6 | 93.7 | 88.4 | +1.2% | +6.0% |
| 128 | 128 | 88.8 | 93.1 | 87.6 | +4.9% | +6.3% |
| 512 | 128 | 82.6 | 86.2 | 77.4 | +4.3% | +11.3% |

Over 128 decode steps, SIMD H128 finished ahead of LLM.OS in 3 of 3 corresponding rounds with the shorter prompt and 3 of 3 with the longer prompt. A process sampler recorded an average of 0.48 logical cores of unrelated host activity during the confirmation series.

Initial series, with the same machine, inputs and thread count, before the final softmax change to preserve scalar behavior with a non-finite first score:

| Prompt tokens | Decode steps | Previous H128 | SIMD H128 | LLM.OS pure Q4_K | Change vs previous | SIMD vs LLM.OS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 32 | 85.7 | 82.4 | 82.5 | -3.9% | -0.1% |
| 128 | 128 | 80.1 | 83.1 | 81.4 | +3.8% | +2.1% |
| 512 | 128 | 71.8 | 71.1 | 74.9 | -1.0% | -5.2% |

The long-context ranking changed between series. The final H128 implementation led in the confirmation series, while the initial prototype trailed LLM.OS by 5.2%. The variation limits predictions for other hosts.

## Attention kernel timing

Separate instrumented cases in the confirmation series measure wall time inside the six full-attention layers per generated token. The end-to-end comparisons above use the instrumentation-disabled builds' normal inference path.

| Prompt tokens | Previous H128, ms/token | SIMD H128, ms/token |
| ---: | ---: | ---: |
| 128 | 0.517 | 0.222 |
| 512 | 1.570 | 0.706 |

## Reproduction and checks

All runs used the Qwen3.5-0.8B base model, Linux, Chromium 159.0.8154.6, six threads pinned to logical CPUs 0–5 on an AMD Ryzen 5 7600 and an empty prefix cache. H128/Q4-G32-DOT4 and Tesseracted's pure Q4_K each contain 424,934,656 tensor bytes. The browser harnesses use the full vocabulary, temperature zero and repetition penalty one. The previous and updated H128 binaries returned identical greedy IDs, including the first prediction, across all 129 positions at both prompt lengths in both series. The two quantizations were allowed to generate their own continuations.

Prefill used 32-token chunks. After 128 or 512 prefix tokens, one additional prompt token generated the first prediction outside the decode timer. The baseline engine commit was `acdce8a6662f5c8188275f78a3410905d1c4831e`. The relative standing applies to this CPU, browser and workload. Raw timing ranges are recorded with the graph and in the evidence.

The WASM kernel test compares per-head score rows and gated output, with sentinels, against the scalar backend bit for bit. It also exercises single positions, tails and independently scheduled head pairs. All seven WASM builds passed their kernel, DeltaNet and quantization checks. All 25 native CTest cases passed. The replay archive contains the worker harnesses and matrices. The earlier comparison documents how to reconstruct and check the pure Q4_K pack with the original published Tesseracted module. [Samples, generated IDs and artifact hashes](../results/wasm-decode-attention-2026-11-29/measurements.json) · [Benchmark harness](../results/wasm-decode-attention-2026-11-29/replay.zip) · [Model packing and validation](llmos-cpu-wasm.md)
