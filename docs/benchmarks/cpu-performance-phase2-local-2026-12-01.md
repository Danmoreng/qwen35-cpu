# Phase 2 CPU performance experiments

Measured locally on the Ryzen 9 9955HX3D laptop. The native baseline uses runtime revision `011b443`, which is identical to the runtime at plan revision `20238c8`. Release builds used GCC 16.2.1. The sequential runner used one warmup, three measured passes and alternating case order. Full-model comparisons used eight threads pinned to CPUs 0–7. The single-core projection screens used CPU 0.

## Q4 prefill

| Model | P512 forward | Q4 activation prep | Q4 matmul | DeltaNet scan | Full-attention kernel |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B | 141.20 ms | 8.17 ms | 92.70 ms | 16.09 ms | 7.36 ms |
| 2B | 310.14 ms | 12.99 ms | 245.95 ms | 16.00 ms | 7.71 ms |

Runtime-stage and operation-scope timing are reported separately because the measurements can overlap. The local ik_llama.cpp source at `aa4fb11` converts supported IQ4_K_R4 matrices to Q8_K_R16 in tiles for at least 32 tokens. Its typical converted path processes 32 weight rows and up to eight tokens per kernel call, with an additional 16-row kernel. Its worker ranges are predominantly row groups with token splitting at the thread boundaries. The inspected stock instructions use explicit broadcasts and include vector stack references.

X16 projection packing with a native 256-bit EVEX path improved 2B P512 by 1.6% in the single-request benchmark and 1.9% in its batched prefill. The 0.8B P512 batched prefill fell 1.3%. Across all three models, sustained P512 single- and batch-16 decode moved by about 0.3% or less. Repacking the vocabulary head also added about 1.4–2.1% to model loading over projection-only X16. It changed single decode by less than 0.1% in both tested models.

The register-only 16×8 and 48×4 kernels folded every VNNI broadcast and referenced no ZMM stack slots. The existing prefill kernel was faster at 128 tokens on both tested weight shapes. The 2D worker partition trial changed full-model P512/P4096 throughput by −0.47% to +0.59%.


## Adaptive chunks for long prompts

Native 0.8B and 2B VNNI inference uses 256-token prefill chunks for prompts
starting at 4,096 tokens. The first 128 positions still use the existing
row-attention boundary. Explicit chunk configuration takes precedence.
Comparisons at 8,192 tokens used the standard 4,096-token prompt repeated
twice. The 256-token policy raised peak RSS by roughly 24–30 MiB.

| Model | Prompt tokens | Single-request prefill | Batch-16 prefill | Single decode | Batch-16 decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B | 4,096 | +3.06% | +3.13% | +0.07% | +0.09% |
| 2B | 4,096 | +1.18% | +1.79% | +0.07% | +0.89% |

Both workloads delivered 64 tokens per request. A separate two-token screening
run measured +3.48% prefill for 0.8B and +2.72% for 2B at 8,192 prompt tokens.
The 512-token chunk candidate increased memory use and generally lowered
throughput. Four teacher-forced full-vocabulary logit records matched bitwise
for both models at 4,096 and 8,192 tokens. Restored prefixes below the policy
threshold also produced bitwise matches with contiguous and paged KV caches.

[Per-run evidence](../results/cpu-performance-phase2-local-2026-12-01/q4-prefill.json)

## Chunkwise-WY DeltaNet

The blocked 32-token prototype processed state strips with 8×32 AVX-512 and
4×16 AVX2 FP32 microkernels. The synthetic scan was 12.0–19.7% faster.
Across 0.8B, 2B and 4B, the total P512/P4096 prefill change ranged from
−0.21% to +0.87%. The 0.8B P512 baseline spent about 16 ms of its
141 ms forward time in the DeltaNet scan.

Across 8,192 frozen WikiText-2 targets, perplexity rose from 15.80035 to
15.81469 and mean KL to the BF16 teacher rose from 0.0602083 to 0.0603628.
The perplexity change exceeded the 0.01 gate. The prototype also changed
the recurrent state and prefix logits in the exact regression tests.
The engine keeps the sequential DeltaNet path.

[Per-run evidence](../results/cpu-performance-phase2-local-2026-12-01/delta-wy.json)

## Prefill activation and attention preparation

RMSNorm and residual addition now run inside the H128 activation-packing
workers for complete token groups. The isolated test improved native AVX-512
prefill by 1.13–1.78% across the six model and prompt pairs. Repacking the
AVX-512 DeltaNet gate changed prefill by −0.32% to +0.32%, and the engine
keeps the existing head-range gate.

Full-attention preparation normalizes directly into its query workspace
and writes disjoint KV output rows in parallel. Paged KV appends reserve
writable slots and detach the shared partial page before workers start.
The first screen found a 1.29–1.55% AVX-512 prefill gain for 0.8B.

The following combined results use the adaptive-chunk runtime as control.
The 512-token runs delivered 64 outputs per request. The 4,096-token runs
used two outputs to measure prefill.

| Model | P512 B1 prefill | P512 B16 prefill | P4096 B1 prefill | P512 B1 decode | P512 B16 decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B | +2.90% | +3.62% | +3.17% | +0.15% | -0.43% |
| 2B | +2.21% | +2.38% | +3.07% | +0.03% | +0.68% |
| 4B | +1.75% | +1.85% | +1.77% | -0.01% | +0.06% |

[Per-run evidence](../results/cpu-performance-phase2-local-2026-12-01/prefill-preparation.json)

## Request setup and cached image suffixes

The shared 1D RoPE table changed the median 74-token selected readout
from 27.0166 ms to 27.0057 ms. The engine keeps its existing RoPE setup.

The scheduler now shares projection work after the image embeddings
are already reflected in each request's state. In the native-engine
probe with two cached image requests and one text request, the combined
runtime reduced median completion time from 68.86 ms to
56.05 ms (18.6%). All selected logits matched
bitwise. The two image grids represent 180 and 196 projected rows.

[Per-run evidence](../results/cpu-performance-phase2-local-2026-12-01/request-prefill.json)

## Long-context decode attention

The existing single-request Split-K path already uses tiled AVX-512
attention when available. The new kernel accelerates the remaining FP16
GQA-4 decode path on AVX-512. It widens 16 values at a time and shares KV
loads across four query heads when the worker owns the entire group. The
existing softmax, gate and FMA accumulation order are preserved. The
runtime selects it from 2,048 context tokens.

The initial kernel screen compared both builds on the original runtime
baseline (`011b443`) with 64 forced outputs. The percentages are median
decode-throughput changes. Long B16 cases used a registered prefix and
counted decode work after prompt setup.

| Model | B16 P2048 | B16 P4096 | B16 P8192 | B1 P8192 |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | +4.69% | +13.86% | +44.07% | +0.02% |
| 2B | +3.03% | +10.08% | +36.34% | −0.28% |
| 4B | +3.25% | +14.91% | +57.64% | +1.97% |

The integration replay used 32 outputs and the updated runtime at
`4b04280` as control. At 0.8B B16 P4096, throughput rose from 361.0 to
408.7 tok/s (+13.21%). At 4B B16 P512, where the guard selects the
existing kernel, the control measured 189.4–189.9 tok/s and the candidate
180.3–189.6 tok/s (median −1.58%). The dispatch boundary, contiguous and
paged FP16, and full and partial query head groups passed bitwise tests.
The 4B P4096 request also matched full-vocabulary logits at all four
recorded positions in both KV layouts.

[Initial per-run evidence](../results/cpu-performance-phase2-local-2026-12-01/decode-attention.json) ·
[Integration replay](../results/cpu-performance-phase2-local-2026-12-01/decode-attention-integration.json)

## Tiled attention prefill

In the instrumented 0.8B P4096 run, full-attention kernels accumulated
337 ms of wall time. QK and PV accounted for about 73% of the reported
packing, QK, softmax and PV worker time. The 16-wide FP16 KV pack gained
1.19% in the confirmation against the original runtime. Wider row groups
screened at +0.63% (six rows) and +1.51% (eight rows), and eight rows
confirmed at +1.48%.

The selected kernel shares each 32-column panel load across eight query
rows from 1,024 context tokens. GCC emitted zero ZMM stack references in
both wide kernels. The integration gains over the E1 runtime were 1.61%
for 0.8B P4096 and 1.09% for 2B P8192. The 0.8B P512 control moved +0.35%.
The 2B P4096 replay matched full-vocabulary logits bitwise with contiguous
and paged KV. The independent KV-packing candidate remains experimental.

[Profile, screening and confirmation](../results/cpu-performance-phase2-local-2026-12-01/tiled-attention-prefill.json)


## Link-time optimization

GCC `-flto=auto` moved native 0.8B single-request prefill by +0.09% at
P512 and −0.64% at P4096 in the short screen. Sustained P512 single
decode moved −0.27%. Strict AVX2 resolved to `avx2+fma+f16c` in both
builds and measured 125.9 tok/s. All 26 Linux CTests passed under IPO.
The disassembly scan found no additional functions emitting EVEX
instructions and no EVEX instructions in the inspected dispatchers.
Windows was outside this local check. The standard Release flags remain
the default.

[Screen and Linux ISA audit](../results/cpu-performance-phase2-local-2026-12-01/release-lto.json)


## Vision cold-image latency

The Q8_0-expanded encoder ran with four, six and eight threads on eight
physical cores. The isolated first-image timings in the thread screen
were 210/147/126 ms for the 180-token image and 230/156/131 ms for the
196-token image. The separate HTTP confirmation used five questions,
one uncached image per measurement, and an immediate replay of the same
image. Values are median server milliseconds from three measured passes.

| Image tokens | Cold, 4 threads | Cold, 8 threads | Warm, 4 threads | Warm, 8 threads |
| --- | ---: | ---: | ---: | ---: |
| 180 | 353.3 | 316.7 | 49.2 | 49.3 |
| 196 | 406.3 | 392.4 | 49.2 | 49.4 |

Cold medians improved by 10.4% and 3.4% respectively. The 196-token
sample ranges overlap. The answer payloads matched exactly. Four remains
the default for shared cores. Eight can reduce cold latency with idle
cores available.

At eight threads the compact Q4 projectors used about 108–135 MiB of
peak probe RSS versus 240–254 MiB for expanded Q8_0. Their first encodes
took 161–169 ms in these two cases, versus 126–131 ms for expanded Q8_0.
A 12-fixture held-out replay reproduced every answer for each of the
three formats. The prior 492-question study remains the broader quality
reference and shows worse Brier scores for the two Q4 projectors.
[Quality reference](qev-vision-sidecar.md#decision-quality) ·
[Thread, HTTP and replay evidence](../results/cpu-performance-phase2-local-2026-12-01/vision-cold.json)
