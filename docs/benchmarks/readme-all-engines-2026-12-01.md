# December 1, 2026 Ryzen CPU comparison

The [README](../../README.md#cpu-performance) uses one sequential December 1
series for the native engine, llama.cpp and ik_llama.cpp. The matrix
contains the same 11 engine/checkpoint combinations and 33 workloads
as the November series. Every checkpoint and prompt fixture matches
its earlier SHA-256.

| Engine | Source |
| --- | --- |
| Native | `a018227e` |
| llama.cpp | [`75bfc7de`](https://github.com/ggml-org/llama.cpp/commit/75bfc7de2e3ef91254aae7dac51a382465b66e76) |
| ik_llama.cpp | [`aa4fb11b`](https://github.com/ikawrakow/ik_llama.cpp/commit/aa4fb11b2090523c74e4caaed714b7eead6385d1) |

## Measurement

All processes use eight threads on physical V-Cache cores 0–7 of the
Ryzen 9 9955HX3D and FP16 KV. The upstream Release builds use native
CPU libraries. Each case has one warmup and three measured runs,
with case order reversed in alternate rounds. Prefill reports the
median forward rate for one prompt of 512 or 4,096 tokens. The native
timer covers model-forward work. The upstream adapters synchronize
prompt processing before reading their timers. Decode uses 512 prompt
tokens and 128 forced outputs. It counts 127 actual decode forwards per
request with full-vocabulary readout. B16 aggregates 16 private requests.
The host ran Linux 7.3.6-arch1-1 on AC power with the
`max-power` platform profile and
`balance_performance` energy-performance preference.

## Batch-16 throughput

| Model | Equal-size format | Aggregate tok/s |
| --- | --- | ---: |
| 0.8B | Native H128/Q4-G32-DOT4 | 655.5 |
| 0.8B | llama.cpp Q4_0 | 551.4 |
| 0.8B | ik_llama.cpp IQ4_K_R4 | 419.2 |
| 2B | Native H128/Q4-G32-DOT4 | 439.7 |
| 2B | llama.cpp Q4_0 | 371.8 |
| 2B | ik_llama.cpp IQ4_K_R4 | 267.2 |
| 4B | Native H128/Q4-G32-DOT4 | 188.7 |
| 4B | llama.cpp Q4_0 | 144.2 |
| 4B | ik_llama.cpp IQ4_K_R4 | 115.3 |

The newest stock ik_llama.cpp revision still aborts on the 0.8B,
512-token, 16-sequence case with the graph-node capacity assertion.
The B16 executable applies the [existing capacity correction](../results/readme-all-engines-2026-12-01/ik-b16-capacity.patch)
rebased onto the current upstream source. The correction reserves
graph metadata for recurrent work repeated per sequence. Stock and
patched B8 produced bit-for-bit equal final logits for both 0.8B IQ4
formats in the preflight. The B1 and prefill rows use the stock
ik_llama.cpp executable.

The native revision `a018227e` adds 256-bit EVEX VNNI B1 decode/argmax
dispatch on AVX-512 hosts, Split-K long-context attention decode for 2B and
AVX2, fused AVX-512 SiLU/H128/Q8 packing, widened `tile_32x8` prefill dispatch,
and L1-tiled AVX2 DeltaNet prefill on top of the earlier December 1 baseline.
[All medians and ranges](../results/readme-all-engines-2026-12-01/performance.csv) ·
[All samples](../results/readme-all-engines-2026-12-01/samples.csv) ·
[Build and measurement manifest](../results/readme-all-engines-2026-12-01/manifest.json)

## Reproduction

Build the CPU-only [adapters](cpu.md#reproduction-and-evidence) from the pinned
upstream revisions. Apply the capacity patch in a separate IK build
for B16. Adapt the executable and checkpoint locations in the matrix
and use a fresh raw output directory.

```sh
OMP_NUM_THREADS=8 taskset -c 0-7 pwsh -NoProfile -File scripts/benchmark-inference-seq.ps1 \
  -Matrix docs/results/readme-all-engines-2026-12-01/matrix.json \
  -OutputDir benchmarks/repeat-december-all-engines -Affinity 255 -WarmupRuns 1 -Runs 3
```
