# Phase 2 Ryzen CPU comparison

The native engine, llama.cpp and ik_llama.cpp ran in a single sequential
series on December 1, 2026. All 33 cases use the checkpoint, prompt and
forced-output fixtures from the earlier December 1 comparison.

| Engine | Source |
| --- | --- |
| Native | `ff944c92` |
| llama.cpp | [`75bfc7de`](https://github.com/ggml-org/llama.cpp/commit/75bfc7de2e3ef91254aae7dac51a382465b66e76) |
| ik_llama.cpp | [`aa4fb11b`](https://github.com/ikawrakow/ik_llama.cpp/commit/aa4fb11b2090523c74e4caaed714b7eead6385d1) |

## Measurement

Each case used eight threads pinned to physical V-Cache cores 0–7 of the
Ryzen 9 9955HX3D, FP16 KV, one warmup and three measured runs. The runner
alternated case order between rounds. Decode counts 127 actual forwards
after a 512-token prompt with 128 forced outputs. Batch 16 aggregates the
throughput of 16 requests. Prefill counts model-forward work for one
prompt of 512 or 4,096 tokens. The laptop ran Linux 7.3.6-arch1-1 with
the `max-power` profile and `balance_performance` energy
preference.

The ik_llama.cpp single-request cases use the prior stock build. Its
batch-16 cases use the same graph-capacity patch and library checksums as
the earlier comparison. [Graph-capacity patch](../results/readme-all-engines-2026-12-01-phase2/ik-b16-capacity.patch)

## Results

Native recorded the highest P512 batch-16 decode median at all three
model sizes. The three native P512 batch-16 medians were within 0.6% of
the earlier same-day series. With 4,096 input tokens, native prefill
measured 3,470.4, 1,728.2 and 670.3 tokens/s at 0.8B, 2B and 4B.
The corresponding earlier same-day medians were 3,207.9, 1,622.6 and
645.5 tokens/s. [Long-context batch-16 decode measurements](cpu-performance-phase2-local-2026-12-01.md#long-context-decode-attention)

[Performance table](../../README.md#cpu-performance) ·
[Case matrix](../results/readme-all-engines-2026-12-01-phase2/matrix.json) ·
[Evidence](../results/readme-all-engines-2026-12-01-phase2/manifest.json) ·
[Measured samples](../results/readme-all-engines-2026-12-01-phase2/samples.csv)
