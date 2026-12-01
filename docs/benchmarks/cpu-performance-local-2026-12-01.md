# CPU performance plan follow-up

Each series uses one warmup, three measured passes and physical cores 0–7
on the Ryzen 9 9955HX3D. The AVX2 cases select the AVX2 weight backend on
the same host. Throughput figures compare medians from the same series.
The original series tested MLP preparation and DeltaNet gating in recurrent
workers. [Original experiments](cpu-performance-plan-2026-12-01.md)

## 1. Prefill normalization and DeltaNet output preparation

The fused residual/RMSNorm prototype kept the same four accumulation
chains and wrote the rounded residual during the sum-of-squares pass.
The 0.8B AVX-512/VNNI P32 case lost 3.2%. P512 and P4096 gained at most
0.8% with serial fusion. The AVX-512 batch-1 decode pairs ranged from a
5.1% decrease to a 5.6% increase. Parallelizing the two prefill norm
passes improved 0.8B AVX-512/VNNI P512 by 2.9% over serial fusion in its
screen and reduced 2B P512 by 3.3%. Both norm variants stayed experimental.

For DeltaNet, four-token preparation tiles normalize and gate one head
per token in local scratch before H128 and Q8 packing. The broad variant
passed whole-vocabulary parity on all three base checkpoints. On 0.8B AVX2,
the isolated variant improved P512 by 3.2% and P4096 by 1.4%. A follow-up
measured +2.0% and +1.9% for those workloads, with positive changes in
all six within-round pairs. P64 changed direction between series. The
selected path uses the 0.8B geometry and AVX2, starting at 128 tokens.
It measured +2.4% at P512 and +1.7% at P4096 in the final series.
The strict-AVX2 model regression compares full logits at chunks 32,
64, 128, 512 and 1024 with paged KV and restored prefixes.
[Per-run evidence](../results/cpu-performance-local-2026-12-01/elementwise.json)

## 2. Shared executor publication and huge pages

The shared executor published one generation and participant count, then
woke the pool through one atomic. Inactive workers skipped the mutable
descriptor. The partition stress test passed with zero, short and long
polling. The 0.8B AVX-512/VNNI P4096 median rose 4.2%, while batch-1 decode
fell 6.6% and all three decode pairs slowed. The shared dispatcher stayed
experimental.

The Linux prototype applied `MADV_HUGEPAGE` to the page-aligned interior of
packed Q4 allocations of at least 2 MiB. The host already used the `always`
transparent-huge-page policy. A separate P4096 run peaked at 288 MiB of
anonymous huge pages for stock and 278 MiB for the hinted build. Batch-1
decode medians fell 3.3% on AVX2 and 4.7% on AVX-512/VNNI. The hint stayed
experimental. [Per-run evidence](../results/cpu-performance-local-2026-12-01/executor-memory.json)

## 3. H128 and Q8 register fusion

The AVX2 prototype fed each final butterfly group directly into Q8
packing. The first AVX-512 prototype fed the eight ZMM butterfly values
into the same packer by halves. The second performed the int32 quantization
and byte narrowing in 16-lane vectors. It retained the original float
scale reduction and rounded through FP16 before applying the H128 scale.
The tested instructions fit the existing AVX-512F dispatch. The Q4, Q8
and H128 kernel tests passed. The wide variant matched full logits on
all three base checkpoints at P32, P512 and P4096.

On 0.8B the AVX2 prototype changed the P512 median by +0.8% and P4096 by
−1.7%. The wide AVX-512/VNNI variant changed P512 by −1.7%, P4096 by
−6.6%, batch-1 decode by −0.6% and batch-16 decode by +3.1%. Both fused
paths stayed experimental. [Per-run evidence](../results/cpu-performance-local-2026-12-01/h128.json)
