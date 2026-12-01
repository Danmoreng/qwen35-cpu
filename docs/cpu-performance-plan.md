# CPU Inference Performance Improvement Plan (Qwen3.5-0.8B Focus)

This document captures a concrete, code-level optimization roadmap for native CPU
inference in `qwen35-cpu`, focused primarily on **Qwen3.5-0.8B** across both
**prefill** and **decode** on **AVX2** and **AVX-512 (VNNI)** hosts (while also
benefiting Qwen3.5-2B and Qwen3.5-4B).

## Baseline Context

From the November 20, 2026 Ryzen 9 9955HX3D baseline (8 physical cores, FP16 KV,
matched 424.9 MB tensor payload for 0.8B H128/Q4-G32-DOT4):

| Workload (0.8B) | Native H128/Q4-G32-DOT4 | ik_llama.cpp IQ4_K_R4 | Gap |
| --- | ---: | ---: | ---: |
| Decode B=1 | 121.5 tok/s | 126.2 tok/s | -3.7% |
| Decode B=16 | 647.2 tok/s | 425.1 tok/s | +52.2% |
| Prefill 512 | 3,348.4 tok/s | 3,703.7 tok/s | -9.6% |
| Prefill 4,096 | 2,912.2 tok/s | 3,195.1 tok/s | -8.9% |

Profile breakdowns (`docs/benchmarks/prefill-9955hx3d.md` and
`docs/results/i7-avx2-followup-2026-11-20/stage-profile.json`) show where time
goes on 0.8B:

- **Prefill 512:** Q4 matrix projections account for ~55% of wall time (46% at
  P4096); Q4 input preparation (H128 + Q8 packing) is ~4.4–5.0%; the remaining
  ~40–50% is Gated DeltaNet (18/24 layers), Full Attention (6/24 layers, ~20% at
  P4096), and serial elementwise/normalization stages.
- **Decode B=1:** ~120 `parallel_for_rows` dispatches per token (~55–65 µs per
  barrier on 0.8B at 121.5 tok/s), serial H128 + Q8 input preparation before
  every projection, the 248,320-row `lm_head` (~27% of 0.8B weights), 18
  DeltaNet state updates, and 6 Full Attention layers (where only 4 of 8 cores
  participate because `n_heads / 2 == 4`).

---

## Architecture-Independent & AVX2 Workstreams

These items apply to both AVX2 and AVX-512 hosts and can be implemented and
tested directly on AVX2 hardware.

### 1. Parallelize and Fuse Serial Prefill & Batch-Decode Elementwise Stages
- **Files:** `src/runtime/prefill.inl`, `src/runtime/cpu_engine.inl`,
  `src/cpu/q4_h128.cpp`, `src/runtime/weights.inl`
- **Current bottleneck:**
  - `fused_mlp_prepare` in `src/runtime/prefill.inl` is currently gated on
    `layer.mlp_down.q8_0_backend == cpu::Q8_0Backend::wasm_simd`. On x86 (AVX2
    and AVX-512), `silu_mul_f32` runs **single-threaded** across the full
    `batch_size * intermediate` buffer (128 × 3,584 on 0.8B; 128 × 9,216 on 4B),
    writes `mlp_hidden` to memory, and then launches a separate parallel pass to
    read it back for H128 + Q8 packing.
  - DeltaNet post-norm + SiLU gating (`run_linear_attention_batch_cpu_q8`),
    Full-Attention Q/K split + per-head RMSNorm + RoPE + FP16 KV store
    (`run_full_attention_batch_cpu_q8`), and residual-add + RMSNorm
    (`run_forward_cpu_q8_batch`) all run single-threaded across `batch_size`.
- **Plan:**
  1. Enable fused parallel `silu_mul` + H128 + Q8 packing on x86 (without
     materializing the full `mlp_hidden` buffer to RAM; keep a 4-token tile in
     L1 scratch). Apply the same fusion in `forward_batch` (`cpu_engine.inl`)
     for B=16 decode.
  2. Fuse DeltaNet post-RMSNorm + SiLU gate directly into the parallel H128 + Q8
     preparation pass for `linear.out_proj`.
  3. Parallelize Full-Attention token preparation (Q/K split, RMSNorm, RoPE,
     FP16 KV store) across tokens when `batch_size >= 16`.
  4. Fuse `residual = x + attn_out` with `rms_norm` (one read of `x` and
     `attn_out`, avoiding a second pass over `residual` in both prefill and B=1
     decode `forward.inl`), and parallelize batch RMSNorm/residual-add over
     tokens in prefill.
- **Parity:** Bitwise-exact on all logits.
- **Expected impact:** +3–6% prefill on both AVX2 and AVX-512; modest B=16
  decode gain.

### 2. Lock-Free Low-Overhead Thread-Pool Dispatch & Huge Pages
- **Files:** `src/cpu/executor.cpp`, `src/runtime/weights.inl`
- **Current bottleneck:**
  - In `CpuExecutor::Impl::parallel_for_rows_impl`, the caller executes
    `slot.generation.fetch_add(1, release)` (a full `lock xadd` per worker) plus
    an unconditional `slot.generation.notify_one()` for every participating
    worker on every kernel launch — even while workers are spinning. Likewise,
    the last finishing worker always calls `completed_workers_.notify_one()`.
  - Weight buffers (`packed_q4_0_blocks`) use standard `std::vector` without
    64-byte alignment guarantees or `MADV_HUGEPAGE` on Linux, increasing dTLB
    pressure across concurrent threads.
- **Plan:**
  1. Replace per-worker `fetch_add(1)` with a plain `store(next_gen, release)`
     (the caller is the sole writer), and guard `notify_one()` behind an atomic
     `sleeping` flag set only when a worker (or caller) actually falls back from
     spinning to `wait()`.
  2. Evaluate a single shared generation/job-descriptor cache line broadcast for
     all active workers to reduce L1/L2 coherency traffic on B=1 decode.
  3. Hint `madvise(..., MADV_HUGEPAGE)` on large weight buffers on Linux (and
     cache RoPE `cos`/`sin` tables on `CpuModel` instead of recomputing
     `std::cos`/`std::sin` per request in `CpuEngine::Impl::initialize`).
- **Parity:** Bitwise-exact.
- **Expected impact:** +2–4% on 0.8B B=1 decode and lower cold/short-request
  decision latency.

### 3. Register-Fused H128 + Q8 Activation Preparation (AVX2 & AVX-512)
- **Files:** `src/cpu/q4_h128.cpp`, `src/cpu/q4_h128_avx2.cpp`,
  `src/cpu/q4_h128_avx512.cpp`, `src/cpu/q4_0_avx2.cpp`, `CMakeLists.txt`
- **Current bottleneck:**
  - `q4_h128_prepare_activation_1` (called serially 5× per layer in B=1 decode)
    and `q4_h128_prepare_activations_4` (3–5% of prefill time) run the H128
    butterfly, spill 128 floats to a stack buffer, make a cross-TU call into an
    AVX2-only quantizer (`q8_0_quantize_vector_1_avx2` /
    `q8_0_quantize_vectors_4_avx2`), and then execute a separate pass to multiply
    scales by `1 / sqrt(128)`.
  - `quantize_q8_block_packed` writes two 128-bit stores instead of one 256-bit
    store and uses two `_mm_hadd_epi32` instructions for the byte sum.
- **Plan:**
  1. Add a fused AVX2 `q4_h128_prepare_activation_1_avx2` (and 4-token variant)
     that quantizes immediately after the final butterfly stage while data is in
     registers/hot L1 and folds `q4_h128_inverse_sqrt_size` into the block
     scale, eliminating cross-TU overhead and redundant scale passes.
  2. Add an AVX-512 fused variant (enabling `-mavx512bw;-mavx512dq` on the
     AVX-512 VNNI/AVX-512 TUs in `CMakeLists.txt`) that keeps all 8 ZMM
     registers (`v0..v7` = 128 floats) in registers straight from the H128
     butterfly through Q8 quantization and byte-sum computation.
- **Parity:** Bitwise-exact (preserving FP16 scale rounding and nearest-half-away-from-zero
  int8 rounding).
- **Expected impact:** +1–3% on B=1 decode and +1–2% on prefill.

### 4. Tiled Full Attention Vectorization & AVX2/AVX-512 Decode Attention
- **Files:** `src/cpu/full_attention_tiled_simd.inl`,
  `src/cpu/full_attention_avx2.cpp`, `src/cpu/full_attention.cpp`,
  `src/runtime/layers.inl`
- **Current bottleneck:**
  - The final output normalization + sigmoid gate loop in
    `full_attention_tiled_simd.inl` (lines 343–349) is completely **scalar**
    with 256 `std::exp()` calls and FP divisions per query row, even though
    `tile_exp()` is already defined in the same file.
  - Softmax max/sum loops (lines 289–311) are scalar, `std::fill` runs even on
    full unmasked tiles (`valid == B`), and the K/V pack loop checks
    `a.keys_f16 || ...` inside the innermost loop.
  - For 0.8B/2B B=1 decode, `n_heads = 8` gives `attention_pairs = 4`, leaving
    **half of an 8-core CPU idle** during full-attention decode, and
    `causal_attention_decode_gqa_pairs_avx2` only shares KV cache loads across
    2 of the 4 GQA heads (2× redundant KV reads).
- **Plan:**
  1. Vectorize the output normalization + sigmoid gate loop, softmax max/sum
     reductions, and hoist the FP16/FP32 branch out of the K/V pack loop in
     `full_attention_tiled_simd.inl` (helps both AVX2 and AVX-512 immediately).
  2. Add a 4-head GQA decode kernel (sharing each K/V load across all 4 query
     heads per KV head) and Split-K (FlashDecoding) partitioning over
     `sequence_length` (using `merge_attention_partial`) when context length is
     large enough to saturate all worker threads on 0.8B/2B.
  3. On AVX-512: widen `qk<R>` / `pv<R>` query tiles to `R = 8` or `12`
     (utilizing 16–24 ZMM accumulators instead of 8), use 16-wide
     `_mm512_cvtph_ps` in K/V packing, and add native AVX-512 decode and
     `verify5` kernels.
- **Parity:** Bitwise or within existing tiled-attention FP32 tolerance.
- **Expected impact:** +5–10% on long-context prefill (P4096+) and faster
  long-context B=1 decode.

### 5. AVX2 Q4-DOT4 Decode & Prefill Improvements
- **Files:** `src/cpu/q4_dot4_simd.inl`, `src/cpu/q4_dot4_avx2.cpp`
- **Current bottleneck:**
  - `q4_dot4_matvec_avx2` processes only 8 rows (1 `Q4_0BlockX8`) per loop with
    1 YMM FP32 accumulator and no software prefetching.
  - `q4_dot4_argmax_avx2` writes 8 logits to stack and runs a scalar loop even
    when `repetition_penalty <= 1.0F`.
  - `q4_dot4_matmul_avx2` only enables `paired_tile` for `count >= 128`
    (missing 64-token adaptive chunks on short decision inputs and B=16/32
    batches).
- **Plan:**
  1. Test a 16-row (2× `Q4_0BlockX8`) AVX2 matvec reusing the 8× `broadcast4`
     activation loads across both row tiles, plus `_mm_prefetch` on upcoming
     blocks.
  2. Vectorize the `penalty <= 1.0F` fast path of `q4_dot4_argmax_avx2` in YMM
     registers.
  3. Benchmark lowering the `paired_tile` threshold in `q4_dot4_matmul_avx2`
     (e.g. `count >= 64` or `count >= 16`) on AVX2 hardware.
- **Parity:** Bitwise-exact.
- **Expected impact:** +2–5% on AVX2 decode and short-chunk prefill.

### 6. Chunkwise-WY DeltaNet Prefill (Major Algorithmic Win, AVX2 & AVX-512)
- **Files:** `src/cpu/delta_net.cpp`, `src/cpu/delta_net_avx2.cpp`,
  `src/cpu/delta_net_avx512.cpp`, `src/runtime/prefill.inl`
- **Current bottleneck:**
  - DeltaNet accounts for 18 of 24 layers on 0.8B (75% of layers). Both AVX2 and
    AVX-512 prefill kernels run token-by-token rank-1 updates over the 128×128
    state (~1 FLOP/byte, L1 load/store bound). AVX2 does not even have a
    transposed-tile prefill kernel yet.
- **Plan:**
  1. Implement a **Chunkwise-WY Gated DeltaNet** prefill kernel (chunk size
     $C = 32$ or $64$ tokens per head): compute the $C \times C$ intra-chunk
     triangular system $T = (I + \text{strict\_lower}(M))^{-1}$ and express the
     chunk state transition and outputs as high-arithmetic-intensity FP32 SGEMMs
     ($C \times 128 \times 128$), reading and writing the 64 KB state matrix
     once per chunk instead of $2C$ times.
  2. Keep a dedicated unit test comparing chunkwise WY against the exact
     sequential recurrence (bounded FP32 error, analogous to tiled attention)
     and verify WikiText-2 PPL/KL parity.
  3. Also eliminate duplicate Q/K copies and duplicate L2 normalizations on 4B
     (`values_per_key == 2`) in `run_linear_prefill_prepare` and
     `run_linear_attention_step`.
- **Parity:** Bounded FP32 equivalence (not bitwise-identical to sequential
  scan); requires PPL/KL verification before enabling by default.
- **Expected impact:** 3–5× faster DeltaNet prefill → **+5–10% end-to-end 0.8B
  prefill** on both AVX2 and AVX-512.

---

## AVX-512 / AVX-512 VNNI Workstreams (Validate on Ryzen / AVX-512 Host)

These items target AVX-512 / AVX-512 VNNI CPUs (such as the Ryzen 9 9955HX3D)
and must be runtime-tested and benchmarked on AVX-512 hardware.

### 7. Eliminate ZMM Register Spills & Dispatch Gaps in `q4_dot4_prefill_avx512.cpp`
- **Files:** `src/cpu/q4_dot4_prefill_avx512.cpp`
- **Current findings (verified in GCC `-O3` assembly):**
  - `tile_32x8` keeps ~39 ZMM values live simultaneously on a 32-register ISA,
    causing **36 ZMM stack spill/reload sites** in `q4_dot4_matmul_avx512` (7 of
    16 FP32 accumulators spill and reload on every 32-column block).
  - `if (count >= 64 && count % 8 == 0)` skips `tile_32x8` completely whenever a
    chunk length is not a multiple of 8 (e.g. a 67-token tail chunk).
  - `if (count >= 64)` prevents B=16 decode from using `tile<16>`, forcing two
    passes of `tile<8>` (2× weight loads).
  - `activation.scales[t % 4]` is broadcast twice (inside the `pair` loop).
- **Plan:**
  1. Replace or tune `tile_32x8` to eliminate all ZMM spills (benchmark `32x6`,
     `48x4`, and `16x12` tiles, plus explicit live-range separation for
     accumulators vs integer dots and ensuring GCC folds `broadcast4` into
     `vpdpbusd` `{1to16}` memory operands).
  2. Handle `token + 8 <= count` for any `count >= 16` (or `>= 64`) regardless
     of `count % 8`, and allow `tile<16>` at `count >= 16` for B=16 decode.
  3. Widen `q4_dot4_matvec_avx512` from 16 rows to 32 rows (2× `__m512`,
     halving activation broadcasts, doubling FMA/VNNI ILP, adding
     `_mm_prefetch`) and vectorize `q4_dot4_argmax_avx512` for `penalty <= 1.0F`.
- **Parity:** Bitwise-exact.
- **Expected impact:** +2–5% prefill, +2–4% B=1 decode, +2–5% B=16 decode.

### 8. Load-Time `Q4_0BlockX16` Repacking & K-Blocked L1 Int8 Prefill Kernel
- **Files:** `src/runtime/weights.inl`, `src/cpu/q4_dot4_prefill_avx512.cpp`,
  `include/qwen35x/cpu/q4_0.h`
- **Current bottleneck:**
  - Every `unpack_part` executes two 256-bit loads + a cross-lane
    `vinserti64x4` (and `vinserti128` for FP16 scales) because weights are stored
    in 8-row `Q4_0BlockX8` tiles.
  - On 128-token prefill chunks, each 32-row weight panel is loaded, lane-merged,
    shifted, and masked 16 times per chunk. Earlier full-row scratch unpacking
    overflowed L1d cache.
- **Plan:**
  1. Keep `Q4_0BlockX8` on disk (100% compatible with published Hugging Face
     checkpoints, zero extra RAM). When loading for `avx512_vnni`, repack
     adjacent pairs of `Q4_0BlockX8` in-place into `Q4_0BlockX16` (16 FP16
     scales + 256 nibble bytes = 288 B), turning every weight load into a single
     `_mm512_loadu_si512` and every scale load into a single `_mm256_loadu_si256`
     + `_mm512_cvtph_ps`.
  2. Implement a **K-blocked L1 Int8 prefill micro-kernel** (e.g. `K_tile = 16`
     or `32` blocks = 16–32 KB of unpacked int8 weights for 32 rows, fitting
     entirely inside L1d) so each weight nibble is unpacked once and reused
     across all tokens in the chunk (closing the remaining prefill gap to
     `ik_llama.cpp`).
- **Parity:** Bitwise-exact.
- **Expected impact:** +4–8% prefill, +2–3% decode on AVX-512 VNNI.

### 9. Native 16-Wide AVX-512 DeltaNet Decode & Prefill Cleanup
- **Files:** `src/cpu/delta_net_avx512.cpp`, `src/cpu/delta_net.cpp`
- **Current bottleneck:**
  - `update<Pairs>` splits 256-bit halves across two rows via `vinsertf64x4` /
    `vextractf64x4` solely to match AVX2's 8-lane horizontal sum order, hurting
    throughput on Zen 4/5.
  - `gated_delta_net_prefill_128_avx512` stores `decayed` back to `tile` in pass
    1 only to reload and overwrite it in pass 2, and uses scalar loops for the
    16×128 entry/exit transpose.
- **Plan:**
  1. Remove the redundant `decayed` stores in pass 1 and vectorize the 16×128
     transpose in `gated_delta_net_prefill_128_avx512` (bitwise-exact).
  2. Benchmark a native 16-wide `_mm512_loadu_ps`/`_mm512_storeu_ps` decode
     kernel (processing 16 contiguous columns per row across 4–8 rows) on both
     Zen 4/5 and Xeon, verifying if it also recovers parallel batch decode on
     AMD family 19h.
- **Expected impact:** +1–3% on B=1 / B=16 decode and non-WY DeltaNet prefill.

### 10. Compiler & Build-System Enhancements
- **Files:** `CMakeLists.txt`
- **Plan:**
  1. Add `-mavx512bw;-mavx512dq` to AVX-512 VNNI (and AVX-512 where runtime
     CPUID checks BW/DQ) translation units so 512-bit byte/word quantization and
     masking intrinsics are available.
  2. Add an optional CMake PGO (Profile-Guided Optimization) workflow for
     release builds.
  3. For 4B MTP users on Zen 4/5 / Sapphire Rapids: add an isolated
     `AVX512_BF16` (`vdpbf16ps`) TU for `bf16_f32_matmul_rows`.

---

## Validation & Benchmarking Protocol

Every optimization must satisfy the contributor guidelines in `AGENTS.md`:

1. **Unit & regression tests:** `ctest --test-dir build --output-on-failure` must
   pass all tests, including new kernel tests for every added code path.
2. **Numerical parity:**
   - Bitwise-exact optimizations must match full-vocabulary FP32 logits byte for
     byte against the baseline.
   - Algorithmic changes (Chunkwise-WY DeltaNet, native 16-wide DeltaNet decode,
     tiled attention changes) must pass dedicated tolerance unit tests and
     WikiText-2 PPL/KL verification against the BF16 teacher.
3. **Sequential performance measurement:** Publishable numbers must be measured
   sequentially via `scripts/benchmark-inference-seq.ps1` with 1 warmup and 3
   measured runs, fixed CPU affinity, and preserved provenance.

---

## Tracking Checklist

The [December 1 experiments](benchmarks/cpu-performance-plan-2026-12-01.md)
start the first two workstreams. The [follow-up](benchmarks/cpu-performance-local-2026-12-01.md)
records later trials and dispatch decisions. The checklist tracks evaluation
of each complete workstream.

- [x] **#1** Parallelize & fuse serial prefill/batch-decode elementwise stages (`fused_mlp_prepare` on x86, DeltaNet post-norm+SiLU, Full-Attention token prep, fused residual+RMSNorm)
  - [x] Fuse x86 MLP output projection preparation in prefill and batch decode.
  - [x] Run the DeltaNet output gate in the existing worker dispatch on long AVX-512 chunks.
  - [x] Fuse the DeltaNet output gate into Q8 packing for full 0.8B AVX2 chunks.
  - [x] Evaluate residual addition with RMSNorm and parallel full-attention preparation.
- [x] **#2** Lock-free executor dispatch (`store` + conditional `notify_one`), `MADV_HUGEPAGE`, cached RoPE tables
  - [x] Screen release-store dispatch, conditional notifications and a per-engine RoPE cache. See the report for the workload tradeoffs.
  - [x] Evaluate a shared job publication and the Linux huge-page hint.
- [x] **#3** Evaluate register-fused H128 + Q8 activation preparation on AVX2 and AVX-512.
- [x] **#4** Tiled attention SIMD gate, softmax and packing, plus four-head split-K decode and verifier trials.
- [x] **#5** AVX2 Q4-DOT4 16-row matvec, SIMD argmax, and `paired_tile` threshold sweep.
- [x] **#6** Chunkwise-WY DeltaNet prefill (AVX2 & AVX-512) + 4B Q/K deduplication
- [x] **#7** Eliminate ZMM spills and dispatch gaps in `q4_dot4_prefill_avx512.cpp` + 32-row AVX-512 matvec/argmax
- [x] **#8** Load-time `Q4_0BlockX16` repacking + K-blocked L1 Int8 AVX-512 prefill kernel
- [x] **#9** AVX-512 DeltaNet redundant-store removal, SIMD transpose, and native 16-wide decode
- [x] **#10** Evaluate VNNI BW/DQ flags, GCC PGO and AVX-512 BF16 MTP, and document the optional GCC profile workflow.
