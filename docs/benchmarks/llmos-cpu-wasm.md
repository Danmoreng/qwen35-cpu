# Qwen3.5-0.8B on one CPU

On the AMD Ryzen 5 7600, qwen35-cpu processed a 512-token prompt 1.37× as fast as Tesseracted LLM.OS in Chromium with equal tensor payloads. For 128 tokens of subsequent greedy decode, LLM.OS was 3.6% faster. With the shorter workload, qwen35-cpu was 6.1% faster during decode.

![Prefill and decode throughput of the Qwen3.5-0.8B base model on six Ryzen CPU cores.](../results/llmos-08b-2026-11-29/cpu-throughput.png)

## Throughput

Medians in tokens/s from the monitored series. PP measures prompt processing. TG measures subsequent autoregressive generation. Each pair of columns belongs to one request shape.

| Engine | Target | Weights | PP128 | TG32 | PP512 | TG128 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| qwen35-cpu | Native | H128/Q4-G32-DOT4 | 1,602.4 | 120.3 | 1,535.7 | 115.2 |
| qwen35-cpu | WASM | H128/Q4-G32-DOT4 | 321.5 | 91.9 | 278.1 | 81.4 |
| Tesseracted LLM.OS | WASM | Pure Q4_K, custom pack | 217.9 | 86.7 | 203.2 | 84.3 |
| Tesseracted LLM.OS | WASM | Q4_K_M, published pack | 170.4 | 74.9 | 163.2 | 72.6 |

On the long request, qwen35-cpu in Chromium retained 18.1% of its native prefill rate and 70.7% of its native decode rate. The larger native-to-browser gap was in processing the prompt.

I found no public native Qwen3.5-0.8B build of Tesseracted's Zig runtime on 29 November 2026. The author's native reference numbers come from llama.cpp on older Qwen3 models. The MIT-licensed assembly ancestor includes a native Qwen3-0.6B implementation. Tesseracted also publishes an M3 Max browser result of approximately 74 decode tokens/s for Qwen3.5-0.8B with eight threads. [Tesseracted methodology](https://tesseracted.com/experiments-llm-os/) · [Native assembly implementation](https://github.com/alesha-pro/llm.asm/tree/677cd6c893ae884842c21d3776f44d4b0663148d/01-qwen3-inference) · [Author's source-release comment](https://news.ycombinator.com/item?id=50676455)

## Which weights ran

| Packed artifacts used by the engines | Tensor payload, bytes | File or joined shards, bytes |
| --- | ---: | ---: |
| qwen35-cpu H128/Q4-G32-DOT4, native and WASM | 424,934,656 | 424,964,864 |
| LLM.OS pure Q4_K, locally packed | 424,934,656 | 436,169,472 |
| LLM.OS stock Q4_K_M, supplied by Tesseracted | 523,287,808 | 534,522,624 |

The published WASM module lacks GGML Q4_0 inference dispatch. A diagnostic export of the existing row decoder produced zero for a valid Q4_0 block representing 32 ones. The runtime's supported eight-bit control block produced 32 ones. Timing used the original byte-for-byte WASM module. [Diagnostic output](../results/llmos-08b-2026-11-29/decoder-check.json)

We quantized the Unsloth BF16 GGUF with llama.cpp's `llama-quantize --pure … Q4_K_S 6`. The resulting 187 Q4_K and 133 FP32 tensors were mapped into the published ASML v4 tokenizer and tensor directory. Every serialized tensor was read back and checked by hash. The H128 payload was summed independently from its tensor directory. The stock ASML expands 36 small alpha/beta matrices to FP32, which accounts for the difference between its 523,287,808 tensor bytes and the source GGUF's 521,555,200. Download sizes, tensor bytes and peak RAM measure different things.

We checked all 248,320 logits after 1, 12 and 32 prompt tokens. The pure pack and a control pack with the same 36 matrices expanded to FP32 had bit-identical logits on the LLM.OS precise path. On the default fast path, all three greedy choices matched llama.cpp using the same pure GGUF. These checks validate the repack. This experiment measures speed and contains no comparative perplexity or task-quality evaluation. [Numerical checks](../results/llmos-08b-2026-11-29/validation.json)

## Timing and reproducibility

- Linux x86-64, six inference threads pinned to logical CPUs 0–5, one per physical core. Both browser engines used the same headless Chromium 159.0.8154.6, cross-origin isolation, threads and relaxed SIMD. Workspace engine revision `cb4d37b479daad37d4992d566ed00ab41477003e`. The native and Emscripten harnesses linked their respective production CPU core libraries.
- One request at a time, 1,024-token context, shared prompt token IDs, fresh inference state and no prefix reuse. PP128 and PP512 timed the first 128 or 512 input tokens in calls of 32. A final prompt token produced the first prediction outside both timers. TG32 or TG128 then measured exactly 32 or 128 full-vocabulary greedy steps, with temperature zero and repetition penalty one. Continuations were free-running, so different quantizations could generate different tokens.
- Download, compilation, tokenization and model initialization occurred outside the timers. Each process completed a warm request before its timed request. The repository's sequential runner alternated case order, discarded a full warmup round and then retained three runs per case. All eight cases completed their full token budgets. Warm and measured token sequences matched for every case within each process.
- We repeated the entire series after noticing another local service. During the second series a one-second process monitor observed that service using 0.4% of one logical core on average. All observed non-harness processes together averaged 0.16 logical cores. The host used its ordinary scheduler and clock policy. Whiskers in the figure show the measured range. The independent first series below shows how the rates varied between sessions.

### First series

| Engine | Target | Weights | PP128 | TG32 | PP512 | TG128 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| qwen35-cpu | Native | H128/Q4-G32-DOT4 | 1,526.8 | 113.7 | 1,496.6 | 111.3 |
| qwen35-cpu | WASM | H128/Q4-G32-DOT4 | 326.9 | 90.8 | 291.3 | 80.4 |
| Tesseracted LLM.OS | WASM | Pure Q4_K, custom pack | 218.2 | 85.7 | 204.4 | 82.7 |
| Tesseracted LLM.OS | WASM | Q4_K_M, published pack | 173.3 | 73.4 | 163.5 | 71.7 |

[Replay harness and instructions](../results/llmos-08b-2026-11-29/replay.zip) · [Monitored per-run timings](../results/llmos-08b-2026-11-29/timings.csv) · [First-series per-run timings](../results/llmos-08b-2026-11-29/first-series.csv) · [Revisions, build details, commands and SHA-256 hashes](../results/llmos-08b-2026-11-29/manifest.json) · [PP128 token IDs](../results/llmos-08b-2026-11-29/prompt-128.json) · [PP512 token IDs](../results/llmos-08b-2026-11-29/prompt-512.json)
