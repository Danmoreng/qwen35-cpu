# CPU performance plan experiments on the Ryzen 9 9955HX3D

The December 1, 2026 study covers the first two workstreams in the
[CPU performance plan](../cpu-performance-plan.md). The starting revision
was `df4e7770a1262937a91ab1121b7e39bd4c33dc51`.

## Prefill and batch decode

MLP preparation now produces a SiLU gate block in local scratch before
the H128 transform and Q8 packing. The packed path runs in the existing
preparation workers for prefill and batch decode, starting at eight tokens
with the default configuration. Incomplete groups prepare one hidden row
at a time. For AVX-512 prefill chunks of at least 128 tokens, the existing
DeltaNet workers also normalize and gate the output heads they just computed.

Median model-forward prefill rates are in tokens/s. P32, P512 and P4096
denote single prompts of 32, 512 and 4,096 tokens. All checkpoints use
H128/Q4-G32-DOT4.

| Model | Dispatch | Prompt | Starting revision | Selected build | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.8B | AVX-512/VNNI | 32 | 1,647.5 | 1,689.6 | +2.6% |
| 0.8B | AVX-512/VNNI | 512 | 3,357.1 | 3,580.4 | +6.7% |
| 0.8B | AVX-512/VNNI | 4,096 | 2,889.8 | 2,980.0 | +3.1% |
| 0.8B | AVX2 | 32 | 1,334.8 | 1,282.6 | −3.9% |
| 0.8B | AVX2 | 512 | 1,715.7 | 1,759.1 | +2.5% |
| 0.8B | AVX2 | 4,096 | 1,454.8 | 1,494.4 | +2.7% |
| 2B | AVX-512/VNNI | 512 | 1,586.6 | 1,682.7 | +6.1% |
| 4B | AVX-512/VNNI | 512 | 673.0 | 697.4 | +3.6% |

In the same series the MLP-only build reached 3,464.5 tokens/s at 0.8B
AVX-512/VNNI P512 and 2,972.6 tokens/s at P4096. Adding DeltaNet gating
improved P512 by a further 3.3% over that build. The AVX2 P32 result
changed direction between the MLP screen (+1.8%) and confirmation (−3.9%).

Across the four batch-16 workloads the median of the three within-round
decode changes ranged from −0.2% to +3.2%. The 2B batch-16 case had an
individual +21.6% pair and two pairs within 1.3% of baseline. At batch 1
the median paired changes on 0.8B were +0.3% with AVX-512/VNNI and −3.2%
with AVX2. Batch-16 rates count decode tokens across all 16 requests.

## Prototype results

- Parallel full-attention token preparation improved 0.8B P4096 by 2.0%
  with AVX2 and 1.2% with AVX-512/VNNI over the MLP-only build. The
  AVX-512/VNNI P512 case fell 1.4%, so the change remains experimental.
- The executor variant with 32-bit worker generations and a release store
  reduced AVX2 batch-1 decode by 5.9%. Adding conditional worker and caller
  notifications yielded +3.5% on that workload and −5.1% on AVX-512/VNNI
  P512. Both variants passed the partition stress test with zero, short
  and long polling. The speed tradeoffs kept them experimental.
- The per-engine RoPE cache changed throughput by −0.5% for 64 requests
  at P32 and −0.3% for 24 requests at P512 with up to eight resident requests.
  Both cases used one forced output token and AVX-512/VNNI.

## Validation and reproduction

All three checkpoints produced bitwise-identical FP32 logits against the
starting revision at P32, P512 and P4096. Each run captured all 248,320
values for four forced output positions. The batch regression checked
automatic and strict AVX2 dispatch, including incomplete four-token
groups. The chunk regression checked contiguous and paged FP16 KV with
restored prefixes. The Release build also passed CTest and the threaded
SIMD WebAssembly quantization test. [Full-logit hashes](../results/cpu-performance-plan-2026-12-01/logit-parity.json)

Each series used eight threads pinned to CPUs 0–7 on the 96 MiB L3 CCD,
one warmup and three measured rounds with alternating case order. The
machine used its max-power platform profile and GCC 16.2.1 Release builds.
The AVX2 cases explicitly selected the AVX2 weight backend on the same
Ryzen. The prefill cases used an empty prefix cache and full logits for
the first output. The decode cases used fixed continuations.

The manifest contains the matrices, source revisions, executable and input
hashes. To repeat the confirmation, build the starting and selected
revisions. For the intermediate build, apply the MLP-only patch to the
starting revision. Resolve the executable and model paths in the
confirmation matrix and run the sequential harness from the repository
root. [MLP-only patch](../results/cpu-performance-plan-2026-12-01/mlp-only.patch)

```sh
OMP_NUM_THREADS=8 taskset -c 0-7 pwsh -NoProfile -File scripts/benchmark-inference-seq.ps1 \
  -Matrix confirmation.json -OutputDir benchmarks/cpu-performance-repeat \
  -Affinity 255 -WarmupRuns 1 -Runs 3
```

[Per-run samples](../results/cpu-performance-plan-2026-12-01/samples.csv) ·
[Matrices and provenance](../results/cpu-performance-plan-2026-12-01/manifest.json)
