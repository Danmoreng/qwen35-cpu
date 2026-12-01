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

## 4. Tiled attention and long-context decode

Tiled attention now hoists the KV storage dispatch to the pack boundary
and vectorizes the output gate and softmax reductions. The AVX-512
prototype with eight query rows and 16-wide FP16 widening lost 2.9% at
P512. It reached a 5.2% gain at P4096 compared with 8.1% for the four-row
vector prototype in the same screening series. The selected build retains
four query rows per kernel. In the confirmation, 0.8B P4096 gained 3.3%
with AVX-512/VNNI and 1.6% with AVX2.

For 0.8B AVX-512 decode at a context of at least 2,048 tokens, each
partial shares its KV rows across four query heads. The caller merges the
context sections using their softmax maxima and sums. With 128 decode
steps per request, starting at a 2,048-token prompt improved batch-1
throughput by 3.5%. Starting at 4,096 tokens improved it by 9.9%, from
96.1 to 105.6 tokens/s. The 512-token control changed by +0.3%.

Using the AVX-512 tile for five-row verification slowed the single-core
synthetic 4B-geometry checks by 57–59% versus the existing AVX2 verifier.
The scratch outputs stayed within the prefill kernel's FP32 tolerance.
The wider and verifier variants stayed experimental.

| WikiText-2 input | Scored tokens | Prior PPL | Selected PPL | Prior KL from BF16 | Selected KL from BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen 256-token prompts | 8,192 | 15.7965 | 15.8004 | 0.060119 | 0.060208 |
| Frozen continuations with concatenated 4,096-token histories | 2,048 | 13.2248 | 13.2312 | 0.060885 | 0.060934 |

The BF16 teacher used llama.cpp. Native batch and chunk tests checked
full logits, restored prefixes and paged FP16 KV. The split-merge test
checks uneven ranges, empty partials and both FP16 and FP32 KV.
[Per-run evidence and scoring](../results/cpu-performance-local-2026-12-01/attention.json)

## 5. AVX2 DOT4 decode and prefill

The paired matvec reused each activation broadcast across 16 output rows.
It slowed 0.8B batch-1 forced decode by 0.7%. Prefetching four blocks ahead
slowed it by 2.9%. The no-penalty SIMD argmax produced the same 129-token
greedy continuation across all measured runs and changed throughput by
−0.1%. The DOT4 test passed all 10,080 cases for each build.

Lowering the existing 128-token paired-matmul threshold to 64 slowed P64
by 0.6%. The 16-token threshold slowed P32 by 2.2% and batch-16 decode
by 2.3%. All five variants stayed experimental.
[Per-run evidence](../results/cpu-performance-local-2026-12-01/dot4-avx2.json)

## 6. Chunkwise-WY and shared DeltaNet query/key heads

The 32- and 64-token Chunkwise-WY prototypes differed from the scalar
reference by at most 2.98e-8 in the synthetic state and output test on
both ISAs. In the 0.8B model, the 32-token prototype slowed prefill by
3.3–3.8% and the 64-token prototype by 6.3–7.5% across P512/P4096 and
AVX2/AVX-512. Both failed the existing exact comparison of restored
prefixes and different prefill chunk sizes. Across four frozen WikiText-2
windows (2,048 scored tokens), baseline and 32-token WY perplexity were
12.9123 and 12.9079, with mean KL from the llama.cpp BF16 teacher of
0.055431 and 0.055459. Both WY variants stayed experimental.

4B now normalizes each query and key head once and shares it between the
two corresponding value heads in prefill and decode. This saves 2 MiB
of Q/K scratch at a 128-token prefill chunk and 32 KiB of decode scratch.
The model pilots moved by −0.2% to +0.3% over P512, P4096, B1 and B16.
Whole-vocabulary logits matched the preceding build bitwise across the
three model sizes at P32, P512 and P4096. The grouped-head regression
checks state and output across uneven head splits, and the 4B model
batch test matched single-request logits through B32.
[Per-run evidence and scoring](../results/cpu-performance-local-2026-12-01/deltanet-geometry.json)

## 7. AVX-512 VNNI DOT4 prefill tiles and decode

In this GCC build, disassembly of the matmul entry point contained 43
ZMM instructions referencing the stack or frame pointer for stock, four
for 32×6, 14 for 48×4, and zero for 16×12. These static counts cover the
entire function. GCC emitted register operands for the tested VNNI dots.
The 32×6 variant gained 2.5% at P68 and 1.0% at P4096, with a 1.6%
loss at P512. The 48×4 and 16×12 variants lost 2.6% and 12.7% at P512.

Enabling the 16-token tile at batch 16 in isolation slowed decode by
4.8%. Extending the existing 32×8 kernel to consume complete tiles in a
68-token chunk produced paired changes of +0.4%, +14.1% and −0.4% at
P68. It slowed the P512 control by 0.6%.

The 32-row matvec slowed batch-1 forced decode by 5.2%. Adding
prefetching slowed it by 8.7%. The SIMD argmax changed batch-1 greedy
decode by −3.6%. All 16 greedy runs emitted the same 129 tokens. Each
build passed all 10,080 DOT4 kernel cases. The variants stayed
experimental. [Per-run evidence](../results/cpu-performance-local-2026-12-01/dot4-avx512.json)

## 8. X16 repacking and L1 K blocking

Two real 0.8B projection tensors (MLP down and fused linear-attention
input) were repacked in place with one temporary pair of row panels.
Their packed byte counts stayed the same. In the single-core trial,
X16 with the stock tile schedule improved matvec by 14.1–14.5%.
It changed the 128-token matmul by −0.0% and +0.5%, respectively.
The K16 and K32 expanded-weight variants slowed both P128 projections
by 9.3–15.3%.

The integrated prototype repacked 0.8B's eligible projection weights
at load time and scheduled each worker on full X16 panels. It reused
the existing tile schedule in the X16 kernels. The model gained 8.5%
at P32 and 1.6% at P512, changed by −0.3% at P4096 and +0.5% at B16,
and lost 10.0% in forced B1 decode and 9.6% in greedy B1 decode.
The repacked kernels passed 1,260 exact cases and the model passed
full-logit batch and chunk/prefix tests. The X16 and K-blocking
prototypes stayed experimental.
[Per-run evidence](../results/cpu-performance-local-2026-12-01/dot4-x16.json)

## 9. AVX-512 DeltaNet prefill and contiguous decode

The prefill kernel now transposes each state tile with SIMD and
recomputes the rounded decay in the update pass. This removes one write
per state element per token. In the 0.8B screen, removing the stores
alone changed P4096 by +1.5%, transpose alone by +0.0%, and both by
+1.6%. With the final flat tile storage, the model gained 1.7% at
P4096 and 0.8% at P512. P512 gained 1.1% on 2B and 0.8% on 4B. 0.8B
single-request decode was unchanged. Whole-vocabulary logits matched
across the three checkpoints at P32, P512 and P4096.

The contiguous 16-wide decode prototype gained 1.0% at 0.8B B16 and
was flat at B1. It passed the numerical kernel comparison and failed
the existing exact AVX2 and batched-state comparisons. Four frozen
WikiText-2 windows (2,048 tokens) gave PPL 12.9123 for the baseline and
12.9059 for the prototype, with mean KL from the llama.cpp BF16 teacher
of 0.055431 and 0.055347. The decode prototype stayed experimental.
The measurements cover the local Zen 5 host. Zen 4 and Xeon were
outside the local test matrix.
[Per-run evidence and scoring](../results/cpu-performance-local-2026-12-01/deltanet-avx512.json)

## 10. Compiler and build experiments

### AVX-512BW and AVX-512DQ

The trial enabled both flags in the isolated GNU VNNI translation
units and checked both features in runtime dispatch. The DOT4 suite
passed. Across the two 0.8B comparisons, B16 medians rose 2.2% and
3.0% with mixed within-round pairs. B1 medians fell 1.9% and 1.7%,
and P4096 changed by +3.5% and −0.3%. The added flags stayed experimental.

### GCC profile-guided optimization

The experiment trained on 0.8B with P512 prefill, short B1 and B16
decode, and B1 decode starting at P4096. GCC generated 40 profile
files. B1 medians rose 1.0% and 2.4% in the two series. B16 changed
by −2.6% and +4.8%, P512 by −0.8% and +0.7%, and P4096 by +4.7%
and +1.0%. The within-round results varied in both series. The
default Release build keeps its existing compiler settings. Both
compiler experiments matched 0.8B full logits at P32, P512 and P4096.

To reproduce the GCC workflow, configure a dedicated Release build
directory with `QWEN35_BUILD_SERVER=OFF` and an absolute profile
directory. Set `CMAKE_CXX_FLAGS` to
`-fprofile-generate=<profile_dir> -fprofile-update=atomic` and set
`CMAKE_EXE_LINKER_FLAGS` to `-fprofile-generate=<profile_dir>`.
Build `qwen35_cpu_bench` and run the four training workloads above.
Reconfigure the same build directory with
`CMAKE_CXX_FLAGS="-fprofile-use=<profile_dir> -fprofile-correction"`
and clear `CMAKE_EXE_LINKER_FLAGS`. Rebuild the benchmark and measure
the uninstrumented binary. GCC warned about missing counts for
tokenizer, SafeTensors and CLI translation units outside this training
set.

### AVX-512 BF16 for the 4B MTP sidecar

The isolated BF16 dot kernel rounded each activation to BF16.
Using the pinned 4B BF16 sidecar at draft depth 4, it raised batch-1
decode throughput by 2.6% after 512 prompt tokens and by 1.4% after
4,096. The 65-token greedy output and draft accept counts matched the
existing MTP path on both prompts. The AVX2 fallback also matched
its respective control. The direct kernel passed the existing MTP
engine tests.

The direct kernel's largest hidden-state error against the FP32
NumPy probe was 0.09165, above the 0.005 tolerance. A second kernel
accumulated the BF16-rounded activation and its BF16-rounded
residual in separate dot products. The largest error fell to
0.00055, and the final hidden row matched bitwise between sequential
and batched preparation. The corrected kernel preserved the greedy
output and draft accept counts. Its median throughput changed by
−0.8% after 512 prompt tokens and −1.9% after 4,096. Both candidates
stayed experimental.
[Per-run evidence and numerical probe](../results/cpu-performance-local-2026-12-01/build-options.json)

## Cumulative local comparison

The full sequence compares the original review revision `df4e777`
with the selected runtime in `d0f91e2`. Both builds use the same
H128/Q4-G32-DOT4 artifacts and prompt fixtures. Prefill figures count
forward tokens. Decode uses forced continuations and counts generated
tokens after the first token. B16 values are aggregate across requests.

| Model | Workload | Baseline tok/s | Optimized tok/s | Change |
| --- | --- | ---: | ---: | ---: |
| 0.8B | AVX-512/VNNI prefill, 512 prompt tokens | 3210.3 | 3572.0 | +11.3% |
| 0.8B | AVX-512/VNNI prefill, 4,096 prompt tokens | 2738.3 | 2932.8 | +7.1% |
| 0.8B | AVX-512/VNNI B1 decode, 32 prompt tokens | 98.3 | 98.0 | -0.3% |
| 0.8B | AVX-512/VNNI B1 decode, 4,096 prompt tokens | 78.9 | 85.8 | +8.8% |
| 0.8B | AVX-512/VNNI B16 decode, 32 prompt tokens per request | 552.8 | 572.9 | +3.6% |
| 0.8B | AVX2 prefill, 512 prompt tokens | 1699.4 | 1811.7 | +6.6% |
| 0.8B | AVX2 prefill, 4,096 prompt tokens | 1433.7 | 1523.9 | +6.3% |
| 0.8B | AVX2 B1 decode, 32 prompt tokens | 104.2 | 104.7 | +0.5% |
| 0.8B | AVX2 B16 decode, 32 prompt tokens per request | 586.6 | 587.7 | +0.2% |
| 2B | AVX-512/VNNI prefill, 512 prompt tokens | 1578.0 | 1691.3 | +7.2% |
| 2B | AVX-512/VNNI B16 decode, 32 prompt tokens per request | 376.9 | 369.6 | -1.9% |
| 4B | AVX-512/VNNI prefill, 512 prompt tokens | 651.9 | 693.5 | +6.4% |
| 4B | AVX-512/VNNI B16 decode, 32 prompt tokens per request | 159.4 | 160.0 | +0.4% |

The selected builds passed all 25 native CTest tests, the WASM DeltaNet,
DOT4 and quantization tests, and 0.8B chunk/prefix regression tests on
AVX2 and AVX-512. The 4B model batch test matched full logits through B32.
[Per-run comparison and validation](../results/cpu-performance-local-2026-12-01/final-comparison.json)
