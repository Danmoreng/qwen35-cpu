# December 1, 2026 Ryzen README benchmark refresh

## Base-model throughput

The December 1 series repeats the [November 20 workloads](laptop-refresh-9955hx3d.md#base-model-throughput)
for the native engine. It alternates the current build `ce5e42c` and
the original November binary `a3e9935`, whose checksum matches the
published November manifest. Both use the same Ryzen 9 9955HX3D,
physical cores 0–7, eight workers, checkpoint bytes, fixed prompt and
output tokens, FP16 KV and full-vocabulary readout. Each case has a
warmup and three measured runs. README prefill uses the native
model-forward timer, and decode counts the 127 forwards per 512-input
request after the first token. B16 is aggregate throughput.

| Model | B1 decode change | B16 decode change | Prefill 512 change | Prefill 4,096 change |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | -1.8% | +0.9% | +7.0% | +8.9% |
| 2B | +1.0% | -1.0% | +3.4% | +2.9% |
| 4B | +0.7% | -0.3% | +2.4% | +6.1% |

Percentages compare the two native medians on December 1. The archived
0.8B binary measured 101.5 tok/s at B1 and 520.8 tok/s at B16 in that
series. Its published November medians were 121.5 and 647.2 tok/s.
The host ran Linux 7.3.6-arch1-1 in December and 7.3.4-arch1-2 in
November. The first December README refresh combined these native
rates with the dated November comparator rates. The
[full December comparison](readme-all-engines-2026-12-01.md) then
remeasured all engines in one series.
[Combined rates](../results/readme-refresh-2026-12-01/performance.csv) ·
[Native replay](../results/readme-refresh-2026-12-01/native-paired.csv) ·
[Samples](../results/readme-refresh-2026-12-01/native-samples.csv) ·
[Manifest](../results/readme-refresh-2026-12-01/manifest.json)

## qev-0.8b decision latency

Each ticket starts with a fresh server that has reported ready. The 64
routing requests run in sequence against one resident server. The values
are medians over three measured rounds of the within-round p50. Every
response generated zero tokens and read zero cached tokens.

| Workload | November build replay (ms) | December build (ms) |
| --- | ---: | ---: |
| First ticket, 74 tokens | 43.59 | 42.77 |
| First ticket, 579 tokens | 187.40 | 168.93 |
| 64 distinct German routing requests | 62.31 | 57.36 |

Choices, token counts and cache counts matched for all 66 inputs.
The full answer fields matched on three inputs. The largest absolute
change in a returned option probability was 0.96 percentage points.
[Decision samples and provenance](../results/readme-refresh-2026-12-01/decisions.json)

## 0.8B quality verification

The current native CLI reproduced full-vocabulary logits for all 16
WikiText-2 windows scored in the December attention study. The
verification covered 8,192 target tokens with the same weights and
token fixtures. Native PPL was 15.80035, and mean KL was 0.060208
nats against the local llama.cpp rerun of the same BF16 checkpoint.
That teacher scored PPL 14.38172. The comparator quality rows
retain the frozen October BF16 reference.
[Per-window hashes and scores](../results/readme-refresh-2026-12-01/native-quality.json)

## Reproduction

Use the binary and input hashes in the manifest and adjust local build paths.
The matrix contains both native builds. Use a new directory for the raw run.

```sh
OMP_NUM_THREADS=8 pwsh -NoProfile -File scripts/benchmark-inference-seq.ps1 \
  -Matrix docs/results/readme-refresh-2026-12-01/matrix.json \
  -OutputDir benchmarks/repeat-december-readme -Affinity 255 -WarmupRuns 1 -Runs 3
```
