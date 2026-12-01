# CPU Inference Performance Plan — Phase 2 (Codex Execution Guide)

This document is a detailed, code-level engineering playbook for the next round of CPU performance optimizations in `qwen35-cpu`, building on top of commit `011b443` (December 1, 2026).

It covers:
1. Where the engine stands after Phase 1 + follow-up commits (`1c1b7b0`, `7297ac2`, `a018227`, `011b443`).
2. Lessons learned and dead ends **not to repeat**.
3. Six prioritized optimization workstreams with exact files, data layouts, register budgets, mathematical derivations, and implementation blueprints.
4. Exact offline build, correctness, and sequential benchmarking commands (plus hard acceptance gates).

---

## 1. Current Baseline (`011b443`, Ryzen 9 9955HX3D, 8 V-Cache cores 0–7)

From the December 1, 2026 all-engines sequential comparison ([`docs/results/readme-all-engines-2026-12-01/performance.csv`](results/readme-all-engines-2026-12-01/performance.csv), equal-size checkpoints):

| Model | Workload | Native H128/Q4-G32-DOT4 | ik_llama.cpp IQ4_K_R4 | Gap (Native vs. IK) |
| --- | --- | ---: | ---: | ---: |
| 0.8B | Decode B=1 (c512) | **127.5 tok/s** | 126.2 tok/s | **+1.0% (Native #1)** |
| 0.8B | Decode B=1 (c4096) | **93.8 tok/s** | 88.2 tok/s | **+6.3% (Native #1)** |
| 0.8B | Decode B=16 (c512) | **655.5 tok/s** | 419.2 tok/s | **+56.4% (Native #1)** |
| 0.8B | Prefill 512 | 3,693.8 tok/s | **4,043.4 tok/s** | **−8.6%** |
| 0.8B | Prefill 4,096 | 3,207.9 tok/s | **3,400.7 tok/s** | **−5.7%** |
| 2B | Decode B=1 (c512) | **49.0 tok/s** | 48.4 tok/s | **+1.2% (Native #1)** |
| 2B | Decode B=1 (c4096) | **44.8 tok/s** | 43.6 tok/s | **+2.8% (Native #1)** |
| 2B | Decode B=16 (c512) | **439.7 tok/s** | 267.2 tok/s | **+64.6% (Native #1)** |
| 2B | Prefill 512 | 1,731.8 tok/s | **1,974.8 tok/s** | **−12.3%** |
| 2B | Prefill 4,096 | 1,622.6 tok/s | **1,818.4 tok/s** | **−10.8%** |
| 4B | Decode B=1 (c512) | **21.2 tok/s** | 21.1 tok/s | **+0.5% (Native #1)** |
| 4B | Decode B=16 (c512) | **188.7 tok/s** | 115.3 tok/s | **+63.7% (Native #1)** |
| 4B | Prefill 512 | 709.6 tok/s | **791.7 tok/s** | **−10.4%** |
| 4B | Prefill 4,096 | 645.5 tok/s | **698.1 tok/s** | **−7.5%** |

### Key Strategic Takeaway

- **Decode (B=1, B=16, and long-context B=1) is already won across all three sizes (0.8B, 2B, 4B).** Every Phase 2 change MUST preserve (zero regression on) B=1 and B=16 decode!
- **The ONLY remaining gap vs. `ik_llama.cpp IQ4_K_R4` is Prefill (−5.7% to −12.3%).** Closing that gap is the primary target of Phase 2.
- On Qev Vision HTTP (`/v1/systemone`), warm multi-question latency is already **57.6 ms** (5.04× faster after image prefix caching), while cold 5-question latency is **358.3 ms**, of which **~260 ms (~73%)** is spent inside the CLIP/ViT sidecar encoder (`--vision-threads 4`).

---

## 2. Hard Lessons & Dead Ends — Do NOT Repeat These

Every item below was already tested cleanly on this exact Ryzen 9 9955HX3D host and measured slower. Do **not** re-implement them in the same way:

1. **Never route B=1 decode (`matvec` / `argmax`) to 512-bit AVX-512 on Zen 5.**
   - `q4_dot4_matvec` and `q4_dot4_argmax` MUST remain 256-bit EVEX VNNI (`q4_dot4_matvec_evex` / `q4_dot4_argmax_evex` in `src/cpu/q4_dot4.cpp:63,113`). Using 512-bit on B=1 cost −4.8% to −10% due to 512-bit execution/frequency penalties on single-vector bandwidth-bound loops.
   - Conversely, do **not** route `q4_dot4_matmul` for `count >= 4` (B=16 / P=32) down to 256-bit EVEX — that regressed 2B B=16 by −8.4% and 0.8B P=32 by −6.5%.
2. **Do NOT use naive C++ loops for Chunkwise-WY DeltaNet.**
   - Phase 1's WY prototype was −3.3% to −7.5% slower because its $C \times 128 \times 128$ matrix products used plain C++ loops without an SGEMM register-blocked microkernel. Only pursue Workstream B below with a real SIMD SGEMM microkernel.
3. **Do NOT unpack Q4 weights into a separate K-tile stack/heap buffer and re-read them with extra passes over output `C`.**
   - Unpacking into a K16/K32 scratch buffer and reloading/re-storing FP32 output accumulators across K-tiles regressed 2B/4B P=512 by −1.5% to −8.8%. Any K-blocking or unpacking must either stay in registers or amortize across enough tokens (e.g., 32–128 tokens) with zero extra memory traffic on outputs.
4. **Do NOT replace `CpuExecutor`'s per-worker wake mechanism with Dekker `seq_cst` fences or a single shared generation cache line.**
   - Both were tested cleanly and regressed B=1 decode (−0.2% to −6.6%).
5. **Do NOT add `MADV_HUGEPAGE` hints on Linux or software `_mm_prefetch` inside tight DOT4 matvec loops.**
   - Linux THP (`always`) is already active; `MADV_HUGEPAGE` slowed B=1 by −3.3% to −4.7% and `_mm_prefetch` slowed DOT4 matvec by −2.9% to −8.7%.
6. **Do NOT fuse `residual_add + RMSNorm` serially or add a separate `parallel_for_rows` barrier for it.**
   - Only fuse `RMSNorm` (and `residual_add + RMSNorm`) directly into an **existing** parallel worker pass (`run_q4_h128_prepare_packed_tiles`) so barrier count is **zero** and intermediate `normed`/`post_norm` buffers are eliminated.
7. **Always verify zero-spill assembly and `--cpu-batch-full-logits` parity.**
   - Never compare greedy B=16 throughput against `--cpu-batch-full-logits` B=16 throughput (the README benchmark uses `--cpu-batch-full-logits`).

---

## 3. Prioritized Optimization Workstreams

Execute workstreams **one at a time**, in order. For each workstream:
- Prototype cleanly behind existing interfaces.
- Verify unit tests, full-vocabulary logit parity (bitwise where required, or WikiText-2 PPL/KL where algorithmic), and assembly quality.
- Benchmark sequentially against the current `HEAD` on **0.8B, 2B, and 4B** (P=32, P=512, P=4096, B=1, B=16; plus AVX2 where relevant).
- **Keep and commit locally only if net positive with no B=1 / B=16 regressions.**

---

### Workstream A (Highest Priority): `Q4_0BlockX16` + Spill-Free AVX-512 Q4-DOT4 Prefill Kernel

**Target:** Close 50–80% of the remaining −6% to −12% Prefill gap vs. `ik_llama.cpp IQ4_K_R4` while keeping **100% bitwise-exact logits** and **0% B=1 decode regression**.

**Files:**
- `include/qwen35x/cpu/q4_0.h`
- `src/cpu/q4_dot4_internal.h`
- `src/cpu/q4_dot4.cpp`
- `src/cpu/q4_dot4_simd.inl` (EVEX-256 B=1 path)
- `src/cpu/q4_dot4_prefill_avx512.cpp`
- `src/runtime/weights.inl` (load-time in-place repacking)
- `tests/q4_dot4_test.cpp`

#### Step A0 — Diagnostic First: Inspect `ik_llama.cpp` Prefill Kernel on Disk
Before coding, inspect how `ik_llama.cpp` achieves 4,043 tok/s (0.8B P=512) and 1,975 tok/s (2B P=512). The exact benchmarked source tree is already checked out locally at:
- `benchmarks/readme-all-engines-2026-12-01/ik-source/ggml/src/iqk/iqk_mul_mat.cpp` (and related `iqk_quantize*.cpp` / `iqk_gemm*.h` files).

Specifically check:
1. Its AVX-512 VNNI register tile geometry (`nrows × ncols`, e.g., `16×4`, `32×4`, `16×8`, `8×8`, etc.) for `IQ4_K_R4` / `Q4_0_R8` GEMM.
2. How it partitions rows vs. tokens across 8 threads during P=512 / P=4096 (does it split across `M` only, or `M × N` 2D tiling, or chunk size 128 vs. 256 vs. 512?).
3. Whether it uses `{1to16}` embedded memory broadcast operands in `vpdpbusd` and zero stack spills.
4. Run a quick stage profile of `qwen35_cpu_bench` (`--profile-prefill`) on 0.8B and 2B P=512 so we have exact updated millisecond splits (`Q4 matmul` vs `Q4 prep` vs `DeltaNet` vs `Full Attention` vs `elementwise`) post-`7297ac2`.

#### Step A1 — Load-Time In-Place `Q4_0BlockX16` Repacking with 256-Bit EVEX B=1 Path
**Why Codex's Phase 1 X16 experiment failed:**
Codex proved X16 improved single-core matvec by **+14.5%** and full-model P=32 by **+8.5%**, P=512 by **+1.6%**, B=16 by **+0.5%** — but threw it away ONLY because B=1 decode dropped **−10%** when B=1 ran through 512-bit AVX-512!

**The fix — design `Q4_0BlockX16` so BOTH 512-bit Prefill AND 256-bit EVEX B=1 read it natively with ZERO lane-merging and ZERO 512-bit instructions on B=1:**

```cpp
// Exact same size as 2 * sizeof(Q4_0BlockX8) == 288 bytes (zero extra RAM, on-disk .q35h format unchanged!).
struct Q4_0BlockX16 {
  std::uint16_t d[16];     // d[0..7] = rows 0..7, d[8..15] = rows 8..15
  std::uint8_t qs[4][64];  // part p in 0..3: qs[p][0..31] = rows 0..7, qs[p][32..63] = rows 8..15
};
static_assert(sizeof(Q4_0BlockX16) == 2 * sizeof(Q4_0BlockX8));
```

Verify both consumers:
1. **512-bit Prefill / B=16 (`q4_dot4_prefill_avx512.cpp`):**
   - Weight load for `part` becomes a **single** `_mm512_loadu_si512(block.qs[part])` — completely eliminating 2× `_mm256_loadu_si256` + `vinserti64x4`!
   - Scale load becomes a **single** `_mm512_cvtph_ps(_mm256_loadu_si256(block.d))` — completely eliminating 2× `_mm_loadu_si128` + `vinserti128`!
2. **256-bit EVEX B=1 Decode & Argmax (`q4_dot4_evex.cpp` / `q4_dot4_simd.inl`):**
   - Process 16 rows per outer step (or two 8-row halves of `Q4_0BlockX16`):
     - Low 8 rows: `_mm256_loadu_si256(block.qs[part] + 0)` and `_mm_loadu_si128(block.d + 0)`.
     - High 8 rows: `_mm256_loadu_si256(block.qs[part] + 32)` and `_mm_loadu_si128(block.d + 8)`.
   - **Bonus for B=1 Decode:** Because both 8-row halves sit contiguously in one 288-byte `Q4_0BlockX16`, a 256-bit EVEX 16-row matvec (`acc0`, `acc1` in 2 YMMs) reuses every activation load across both halves with sequential cache-line streaming and **zero 512-bit ZMM instructions**!
   - **Important:** Check `q4_dot4_dequantize_row` (used for embedding lookup if `embed_tokens` is repacked) and `lm_head` row counts (`248320 % 16 == 0`, all projection row counts in 0.8B/2B/4B are multiples of 16!). For any tensor where `rows % 16 == 0` and backend resolves to `avx512_vnni`, repack pairs of adjacent 8-row panels in-place at load time in `src/runtime/weights.inl` using a tiny temporary buffer of `2 * blocks` `Q4_0BlockX8`s. Keep `q4_dot4_dequantize_row_x16` (or don't repack `embed_tokens` if dequantizing rows directly, OR support `x16` in `dequantize_embedding_row` — `embed_tokens` IS `lm_head`, which is 27% of 0.8B B=1 decode, so DO repack `embed_tokens` and add the 8-line `q4_dot4_dequantize_row_x16`!).
   - Make sure worker row-partitioning in `src/runtime/weights.inl` aligns every worker's `[row_begin, row_end)` to multiples of **16** (or 32 for prefill) when `is_x16` is true!

#### Step A2 — Eliminate ALL ZMM Spills & Fold `{1to16}` Broadcasts in `q4_dot4_prefill_avx512.cpp`
**Current state (verified in GCC 16.2 `-O3` assembly of `src/cpu/q4_dot4_prefill_avx512.cpp`):**
- `tile_32x8` keeps ~39 ZMMs live simultaneously on a 32-register ISA → **36–43 ZMM stack spills/reloads** inside the hot `blocks` loop!
- Because `broadcast4(bytes)` calls `_mm512_set1_epi32` into a named variable before the `pair` loop, GCC emits separate `vpbroadcastd` instructions and only folds `{1to16}` memory operands in ~8% of `vpdpbusd` instructions.

**Concrete kernels to build and benchmark on top of `Q4_0BlockX16`:**
First check GCC assembly of every candidate with:
```sh
g++ -std=c++20 -O3 -DQWEN35X_Q8_0_HAS_AVX512_VNNI_TU=1 \
  -mavx512f -mavx512vl -mavx512vnni -mfma -mf16c \
  -Iinclude -Isrc/cpu -S -o /tmp/prefill_avx512.s src/cpu/q4_dot4_prefill_avx512.cpp
```
Count ZMM stack spills (`grep -E "zmm.*(%rsp|%rbp)" /tmp/prefill_avx512.s | wc -l`) and `{1to16}` memory-broadcast `vpdpbusd` instructions (`grep "vpdpbusd.*{1to16}" /tmp/prefill_avx512.s | wc -l`). **Target: 0 ZMM spills inside the `block` loop!**

Test these exact spill-free geometries:
1. **`tile_32x6` (32 rows × 6 tokens) with X16:**
   - Register budget: `12 acc` + `12 dot` + `2 weight (low/high for 1 pair at a time!)` + `1 mask` + `2 scale/bcast` = **29 ZMMs (0 spills!)**.
   - **Critical trick:** Unpack **one `pair` (16 rows) at a time** inside the `part` loop (`for pair in 0..1: unpack w_low, w_high; for t in 0..5: dpbusd(dot[pair][t], w_low, bcast(t, low)); dpbusd(dot[pair][t], w_high, bcast(t, high))`) instead of holding `weights[2]` (4 ZMMs) live simultaneously! That drops live weight registers from 4 → 2 ZMMs AND keeps `bcast` local so GCC can emit `vpdpbusd zmm, zmm, dword ptr [reg+imm]{1to16}` directly!
   - Even better: check if **`tile_32x8` with sequential-pair unpacking** (1 pair at a time, only 2 weight ZMMs + 1 mask ZMM) STILL spills because `16 acc + 16 dot = 32 ZMMs`. Yes, `32 + 3 = 35 > 32`!
   - **HOWEVER**, look at **`tile_32x7`** (`14 + 14 + 2 + 1 = 31 ZMMs`) or **`tile_32x6`** (`12 + 12 + 2 + 1 = 27 ZMMs`, leaves 5 ZMMs free for scales & hoisting!) or **`tile_16x12`** (`12 + 12 + 2 + 1 = 27 ZMMs`, 12 tokens per weight load!) or **`tile_16x8` with 2-block K-unrolling** (`8 + 8 + 4 + 1 = 21 ZMMs`, zero spills, high ILP!).
   - **Wait — why did Codex's `32×6` and `16×12` regress in Phase 1?**
     Look closely at `docs/benchmarks/cpu-performance-local-2026-12-01.md` §7:
     1. Codex ran `32×6` WITHOUT `Q4_0BlockX16` (so every weight load still paid 2×256-bit load + `vinserti64x4` per `part`, making weight-load overhead 33% higher per token in `32×6` than `32×8`!). With `Q4_0BlockX16`, weight load cost is cut in HALF!
     2. In `tile_16x12`, Codex tested `16×12` over `Q8_0BlockX4` (3 Q8 panels = 3 base pointers) WITHOUT X16 and WITHOUT verifying why it lost −12.7% (likely strided `Q8_0BlockX4` loads across 3 panels or loop overhead on `128 % 12 != 0` tail chunks!). Note that `128` is divisible by **8** and **16**, NOT by 6 or 12! For `tile_32x6`, `128 = 21*6 + 2` leaves an ugly 2-token tail!
     3. **Solution to the `128` divisibility problem:**
        - Test **`tile_16x8` (16 rows × 8 tokens)** with X16: `8 acc + 8 dot + 2 weight + 1 mask = 19 ZMMs` (ZERO spills, `128 % 8 == 0`, only 2 `Q8_0BlockX4` streams, can hoist `weight_scales` and all 8 `act_scales`, and can even unroll `block` by 2!).
        - Test **`tile_48x4` (48 rows × 4 tokens)** with X16: `12 acc + 12 dot + 2 weight + 1 mask = 27 ZMMs` (ZERO spills, `128 % 4 == 0`, only **1** `Q8_0BlockX4` stream, 3× reuse of every activation broadcast!). Note `rows % 48` needs a 32/16-row epilogue, which is trivial (`1024 = 21*48 + 16`, `3584 = 74*48 + 32`, `2048 = 42*48 + 32`, `6144 = 128*48`!).
        - Test **`tile_32x4` (32 rows × 4 tokens)** with X16 + **2-way `dots` accumulation (`dots_lo` / `dots_hi`? No, single `dots`) + 2-block K-unroll**: `8 acc + 8 dot + 4 weight + 1 mask = 21 ZMMs`, `128 % 4 == 0`, 1 `Q8_0BlockX4` stream!
        - Test **64-row / 128-row output tiling with `tile_32x8` where `accumulators[2][8]` live in an L1 buffer ONLY updated once every `K_GROUP`? NO** — recall Lesson #3, don't write/read FP32 accumulators per block. Instead, **keep `accumulators` in registers and reduce `dots` live count**:
          **WAIT — LOOK AT THIS REGISTER-BUDGET BREAKTHROUGH FOR `tile_32x8`!**
          Why did `tile_32x8` need **16 `dots` registers** live at the same time as **16 `accumulators` registers**?!
          Because it computed `pair = 0` AND `pair = 1` simultaneously!
          What if `tile_32x8` computes **ALL 8 tokens for `pair = 0` (`dots[8]`, 8 ZMMs) → converts & FMAs into `acc[0][0..7]`**, and THEN computes **ALL 8 tokens for `pair = 1` (`dots[8]`, REUSING THE SAME 8 ZMMs!) → converts & FMAs into `acc[1][0..7]`**?!
          Count the registers:
          - `16 acc` (live across blocks — OR better yet, that's `tile_16x8` run twice! Wait: if you do `pair=0` then `pair=1` inside `block`, you load the 8 activation `Q8_0BlockX4` vectors twice from L1, which is 256 bytes = 4 L1 cache lines, ~2 cycles!).
          - Count live ZMMs: `16 acc` + `8 dots` + `2 weight (low/high)` + `1 mask` + `1 scale` + `2 bcast` = **30 ZMMs ≤ 32 → ZERO SPILLS!!**
          - AND `128 % 8 == 0` AND `rows % 32 == 0` AND **BOTH `pair=0` and `pair=1` share the same hot L1 activation blocks**!!
          - **Even better:** compare that directly against pure **`tile_16x8`** (`19 ZMMs`, 0 spills, running `pair=0` for all `blocks` then `pair=1` for all `blocks`, where the entire `8 × blocks × 32 B` = 8–20 KB activation panel stays in L1 across all `pair`s!).
          - Let's also check **`tile_16x16`?**: `16 acc + 8 dots` (do tokens `0..7` then `8..15` sharing `Weights16`? `Weights16` is 8 ZMMs → `16 + 8 + 8 = 32` — tight, whereas **`tile_16x16` doing 1 `part` at a time** needs `16 acc + 16 dot = 32`, spills). Instead, **`tile_16x8` doing 1 `part` at a time** needs only `8 acc + 8 dot + 2 weight + 1 mask = 19 ZMMs`, AND **`tile_16x12`? No, `16x8` and `24x8` (wait, X16 is 16-row aligned so `16x8`, `32x8` split-pair, `32x6`, `48x4`)**!
        - **Also test `-mavx512bw -mavx512dq` + explicit `vpdpbusd` memory-broadcast folding** on the winning X16 tile! In GCC, if `broadcast4(bytes)` is NOT folded into `{1to16}`, check if passing `_mm512_set1_epi32(*reinterpret_cast<const int*>(bytes))` directly inside `_mm512_dpbusd_epi32(...)` (or a tiny `asm` macro for `vpdpbusd %[bcast]%{1to16%}, %[w], %[acc]`) unlocks `{1to16}` folding!

#### Step A3 — Check Thread Partitioning & Prefill Chunk Size on 0.8B / 2B / 4B
Check `src/runtime/cpu_engine.inl:790-792`:
- Currently default chunk size is `64` for `<= 128` tokens and `128` for `> 128` tokens.
- On 0.8B / 2B / 4B P=512 and P=4096, benchmark adaptive chunk sizes `128` vs `256` vs `512` (remember `prefill_chunk_token_count` still splits the first 128 tokens for row-attention, and larger chunks amortize weight reads across 2×–4× more tokens during `Q4 matmul`!). Check both throughput and scratch RAM impact!
- Also check `parallel_for_rows` granularity in `matmul_2d_quantized_batch` (`src/runtime/weights.inl`): for small-row projections (e.g., `o_proj` on 0.8B has 1,024 rows → 128 rows/thread = 4 `32`-row tiles/thread), check whether 2D `(row_tile, token_tile)` work partitioning improves load balance when `rows` is small or not divisible by `8 * 32`.

**Validation & Gate for Workstream A:**
- `ctest --test-dir <build> --output-on-failure` (add X16 unit tests in `tests/q4_dot4_test.cpp` covering `matvec`, `argmax`, `matmul`, `dequantize_row` for all row/block/count edge cases).
- Bitwise-exact full-vocabulary logit parity on 0.8B, 2B, 4B (`cpu_batch_model_test`, `cpu_prefill_chunk_model_test --pages`, and `qwen35_cpu_bench --final-logits-out` vs `011b443`).
- Sequential benchmark on 0.8B, 2B, 4B (P=32, P=512, P=4096, B=1, B=16). Must improve Prefill with **0% regression on B=1 / B=16**.

A future Q4 prefill experiment can unpack each weight panel into Q8 once for
reuse across the token loop. A0 found this approach in ik_llama.cpp. The X16
experiments used on-the-fly unpacking and did not measure the panel approach.

---

### Workstream B (High Algorithmic Lever): Chunkwise-WY DeltaNet Prefill with Real SIMD SGEMM Microkernel

**Target:** 2–4× faster DeltaNet prefill (18/24 layers on 0.8B/2B, 24/32 layers on 4B) → **+4–8% end-to-end Prefill** on both AVX-512 and AVX2.

**Files:**
- `src/cpu/delta_net.cpp`
- `src/cpu/delta_net_avx512.cpp`
- `src/cpu/delta_net_avx2.cpp`
- `tests/delta_net_test.cpp`

#### Mathematical Formulation (Exact Gated DeltaNet Chunkwise-WY)
In `qwen35-cpu`, each head has state $S \in \mathbb{R}^{D_v \times D_k}$ ($D_k = D_v = 128$), and sequential token update for $t = 0, \dots, C-1$ (chunk size $C = 32$ or $64$) is:
$$S_t = \alpha_t S_{t-1} + \beta_t \big(v_t - \alpha_t S_{t-1} k_t\big) k_t^\top, \qquad o_t = S_t q_t$$
where $\alpha_t \in (0, 1]$ is the scalar decay and $\beta_t \in (0, 1)$ is the update gate.

Define cumulative log-decay inside the chunk:
$$g_t = \log(\alpha_t), \qquad G_t = \sum_{j=0}^{t} g_j, \qquad \gamma_t = \exp(G_t) = \prod_{j=0}^{t} \alpha_j$$
Note: Because $\alpha_t$ can be close to $0$ (large negative $g_t$), compute pairwise ratios cleanly as $\gamma_{i,j} = \exp(G_i - G_j)$ for $i \ge j$ (always $\in (0, 1]$, **never overflows!**). To avoid underflow when $G_t$ gets very negative within a chunk, use chunk size **$C = 32$** (and if $\min_{t} \gamma_t < 10^{-10}$, fall back to the exact sequential kernel for that head/chunk — zero numerical hazard!).

Now define the strictly lower-triangular $C \times C$ matrix $A$:
$$A_{i,j} = \begin{cases} \beta_i \, \exp(G_i - G_j) \, (k_i^\top k_j) & \text{if } i > j, \\ 0 & \text{if } i \le j. \end{cases}$$
Compute $T = (I + A)^{-1}$ (unit lower-triangular $C \times C$) via $C$-step forward substitution (only $\frac{1}{6} C^3 \approx 5,400$ FLOPs for $C = 32$ — takes < 1 µs!).

Then define:
1. $W \in \mathbb{R}^{C \times D_k}$: row $i$ is $\sum_{j \le i} T_{i,j} \, \beta_j \, \exp(G_j) \, k_j^\top$ (note: if scaling by $\exp(G_j)$ could underflow, write the $W$ recursion using relative ratios $\exp(G_i - G_j)$ or guard on $\gamma_{C-1} \ge 10^{-6}$!).
2. $U \in \mathbb{R}^{C \times D_v}$: row $i$ is $\sum_{j \le i} T_{i,j} \, \beta_j \, v_j^\top$.
3. **Inter-chunk correction (SGEMM #1):**
   $$U_{\text{corr}} = U - W S_{\text{prev}}^\top \in \mathbb{R}^{C \times D_v}$$
   (Shape: $[C \times 128] \times [128 \times 128] \to [C \times 128]$! Notice $S_{\text{prev}}$ is read ONCE for all $C$ tokens!)
4. **Intra-chunk + inter-chunk outputs (SGEMM #2 + small $C \times C$ matmul):**
   - Compute causal $C \times C$ matrix $P_{i,j} = \exp(G_i - G_j) (q_i^\top k_j)$ for $i \ge j$, $0$ for $i < j$ (via small $C \times 128 \times C$ GEMM).
   - Compute $O_{\text{inter}} = \operatorname{diag}(\exp(G)) \, Q \, S_{\text{prev}}^\top \in \mathbb{R}^{C \times D_v}$ (**SGEMM #2**, shape $[C \times 128] \times [128 \times 128]$, can even be **fused with SGEMM #1** in a single pass over $S_{\text{prev}}$ by stacking $[W; \, \tilde{Q}] \in \mathbb{R}^{2C \times 128}$ so $S_{\text{prev}}$ is read ONLY ONCE for both $W S^\top$ and $\tilde{Q} S^\top$!!).
   - Final chunk output: $O = O_{\text{inter}} + P \, U_{\text{corr}} \in \mathbb{R}^{C \times D_v}$.
5. **State update (SGEMM #3):**
   Let $\tilde{K}_{\text{end}}$ have row $j$ equal to $\exp(G_{C-1} - G_j) \, k_j^\top$. Then:
   $$S_{\text{new}} = \exp(G_{C-1}) \, S_{\text{prev}} + U_{\text{corr}}^\top \, \tilde{K}_{\text{end}} \in \mathbb{R}^{128 \times 128}$$
   (Shape: $[128 \times C] \times [C \times 128] \to [128 \times 128]$ — writes $S$ ONCE per $C$ tokens instead of $C$ times!)

#### Why Phase 1 WY Was Slower — And How to Make It 3× Faster
- **Memory layout of $S$:** $S$ is $128 \times 128$ FP32 = **64 KiB** (fits in L2, slightly larger than 32–48 KiB L1d).
- In the sequential L1-tiled kernel, $S$ is read and written $C = 32$ times per chunk (in 8 KiB tiles = 2 passes × 32 tokens = 64 passes over each element).
- In WY with **fused SGEMM #1+#2** and **SGEMM #3**, $S$ is read **once** and read-modify-written **once** per 32 tokens — **32× less state bandwidth** — **IF AND ONLY IF** the SGEMMs run at near-peak SIMD FMA throughput!
- **Required SGEMM Microkernels (write dedicated, zero-spill kernels):**
  - **AVX-512 (`sgemm_6x32` or `sgemm_8x32`?):**
    - `6×32` microkernel: 6 rows × 2 ZMM columns = **12 ZMM accumulators** (`c[6][2]`), 2 ZMM `B` loads (`b0, b1`), 1–2 ZMM `A` broadcasts (`_mm512_set1_ps` / `{1to16}` FMA memory broadcast!) → **16 ZMMs total (0 spills, 2 FMA/cycle saturation on Zen 5!)**.
    - Alternative `8×32`: `16 acc + 2 B + 1 A = 19 ZMMs` (0 spills, `32 % 8 == 0` AND `128 % 32 == 0` — clean divisibility with ZERO remainder loops!).
    - **Best choice for AVX-512:** **`8×32` FP32 SGEMM microkernel** (`M` tiles of 8, `N` tiles of 32 → `32 = 4×8`, `64 = 8×8`, `128 = 4×32` — **0 tail handling needed!**).
  - **AVX2 (`sgemm_4x16` or `sgemm_6x16`):**
    - `4×16` microkernel: 4 rows × 2 YMM columns = **8 YMM accumulators**, 2 YMM `B` loads, 2 YMM `A` broadcasts → **12 YMMs total (0 spills, `32 % 4 == 0`, `128 % 16 == 0`!)**.
    - Or `6×16` (`12 acc + 2 B + 1 A = 15 YMMs`, slightly higher arithmetic intensity; handles `32 = 5*6 + 2`). Benchmark `4×16` vs `6×16`!
- **Keep $S$ in L1 via 32-row strips:** For each 32-row strip of $S$ (`32 × 128` floats = **16 KiB**, fits completely in L1d!):
  1. Compute $W S_{\text{strip}}^\top$ and $\tilde{Q} S_{\text{strip}}^\top$ (reading the 16 KiB strip from L1!).
  2. Update $U_{\text{corr,strip}}$ and $O_{\text{strip}}$.
  3. Immediately run SGEMM #3 to update $S_{\text{strip}} \leftarrow \gamma_{C-1} S_{\text{strip}} + U_{\text{corr,strip}}^\top \tilde{K}_{\text{end}}$ while $S_{\text{strip}}$ is **STILL HOT IN L1d**!!
  - **Think about that:** Each 16 KiB strip of $S$ enters L1d **ONCE**, does ALL three SGEMMs in L1d, and is written back to L2 **ONCE** per 32 (or 64) tokens!
- **Check `values_per_key == 2` on 4B:** Notice `A`, `T`, `P`, `W`, and $\tilde{K}_{\text{end}}$ depend on `k_head` (`key_head = head / values_per_key`) and `alpha/beta` (which are per `value_head`), so compute per `value_head` (keeping `q_head`/`k_head` hot in L1 across the 2 value heads).

**Validation & Gate for Workstream B:**
- Add a unit test in `tests/delta_net_test.cpp` verifying `max_abs_error < 1e-4` vs. scalar reference across random inputs, extreme decays ($\alpha \to 0$ fallback), uneven batch lengths (`batch = 1, 17, 32, 64, 95, 128`), and `values_per_key = 1, 2`.
- Verify WikiText-2 8,192-token **PPL and KL to BF16 teacher** on 0.8B (must match baseline within noise, e.g., `|ΔPPL| < 0.01`, `|ΔKL| < 0.0002`).
- Note: Update `cpu_prefill_chunk_model_test` / `cpu_prefix_model_test` ONLY if WY is enabled by default — check first whether `cpu_prefill_chunk_model_test` enforces exact bitwise equality or FP32 tolerance! Remember `AGENTS.md`: never silently relax regression tests without documenting the numerical bound and verifying PPL/KL.
- Benchmark 0.8B, 2B, 4B (AVX-512 and `--avx2`) at P=32, P=512, P=4096. Must show clear, reproducible net gain (≥ +2–3% on P=512/P=4096).

---

### Workstream C (Clean, Bitwise-Exact Win): Fuse Prefill RMSNorm + Residual-Add & AVX-512 DeltaNet Gate into Existing H128+Q8 Worker Passes + Parallel Full-Attention Prep

**Target:** **+1.5–4% Prefill** on 0.8B/2B/4B (AVX-512 and AVX2), **100% bitwise-exact**, **0 extra thread-pool barriers**.

**Files:**
- `src/runtime/weights.inl` (`run_q4_h128_prepare_packed_tiles`, lines 210–275 & 1330–1480)
- `src/runtime/prefill.inl` (lines 298–369, 422–490, 714–779)
- `src/cpu/q4_h128_avx512.cpp` & `src/cpu/q4_h128.cpp`

#### Step C1 — Fuse `RMSNorm` and `residual = x + delta; RMSNorm(residual)` into `run_q4_h128_prepare_packed_tiles`
Look at `src/runtime/prefill.inl:714-778`:
Currently, TWICE per layer:
1. `rms_norm_qwen3next_batch(x, batch_size, hidden, input_layernorm, eps, normed)` runs **serially**, writes `normed` (up to 1.25 MB on 4B!) to RAM, then `matmul_2d_quantized_batch(..., normed, ...)` immediately launches `parallel_for_rows` over 4-token tiles to H128+Q8-pack `normed`!
2. `add_f32(x, attention, residual)` runs **serially**, then `rms_norm_qwen3next_batch(residual, ..., post_norm)` runs **serially**, writes `post_norm` to RAM, then `matmul_2d_quantized_batch(..., post_norm, ...)` immediately launches `parallel_for_rows` over 4-token tiles to H128+Q8-pack `post_norm`!

**Blueprint:**
Extend `Q4H128PreparePackedTilesJob` in `src/runtime/weights.inl` with an optional `NormInput`:
```cpp
struct NormPrepareInput {
  const float *x = nullptr;          // primary input (or residual base)
  const float *addend = nullptr;     // optional: if non-null, writes residual[t] = x[t] + addend[t]
  float *residual_out = nullptr;     // optional: destination for x + addend
  const float *weight = nullptr;     // layernorm weight (size = hidden)
  float eps = 1e-6F;
};
```
Inside each worker's 4-token tile (`t = 0..3`):
- Keep a small stack/thread-local `alignas(64) float norm_tile[4 * hidden]` (16 KiB on 0.8B, 32 KiB on 2B, 40 KiB on 4B — fits in L1d!).
- If `addend != nullptr`: compute `residual_out[t] = x[t] + addend[t]` and `rms_norm` into `norm_tile[t]` (matching the exact FP32 rounding of `add_f32` + `rms_norm_f32` so logits are **bitwise identical**!).
- Else: compute `rms_norm(x[t], weight, eps)` into `norm_tile[t]`.
- Immediately call `q4_h128_prepare_activations_4(norm_tile, ...)` while `norm_tile` is **hot in L1d**!
- **Result:** Zero `normed` / `post_norm` RAM round-trips, 8-way parallel RMSNorm + residual add, **0 new executor barriers**, 100% bitwise-exact!

#### Step C2 — Extend Fused DeltaNet Post-Norm + SiLU-Gate → H128+Q8 Packing to AVX-512 (0.8B, 2B, 4B)
Look at `src/runtime/prefill.inl:301-311`:
- `pack_gate` is currently restricted to `dims.hidden == 1024 && backend == avx2`!
- On AVX-512, commit `7297ac2` added a fast 8-ZMM register-resident H128+Q8 packer in `src/cpu/q4_h128_avx512.cpp`.
- Add a helper in `q4_h128_avx512.cpp` (or use `run_q4_h128_prepare_packed_tiles` with `delta_gate`) that takes 4 tokens of `(core_batch, z_gate)` per 128-channel head, runs `rms_norm_f32` + `silu_mul_f32` in a 2 KiB L1 scratch tile (or directly in ZMM registers!), and immediately runs the 8-ZMM H128 butterfly + Q8 pack!
- Benchmark `pack_gate` vs `fused_gate` on AVX-512 for 0.8B, 2B, and 4B (keep whichever is faster per model/chunk size).

#### Step C3 — Parallelize & Zero-Copy Full-Attention Token Preparation (`src/runtime/prefill.inl:422-490`)
Look at `run_full_attention_batch_cpu_q8` (`src/runtime/prefill.inl:422-490`):
1. **Eliminate redundant `memcpy`s:**
   - Instead of copying `q_full` → `q`, running `rms_norm_per_head_qwen3next` → `q_normed`, running `rope_f32` on `q_normed`, and then copying `q_normed` → `query_batch`:
     - Write `rms_norm_per_head` directly from strided `q_full` (stride `q_span = 2 * head_dim`) into `query_batch + token * query_width` and run `rope_f32` in-place on `query_batch + token * query_width`!
2. **Parallelize across `batch_size` when `batch_size >= 16`:**
   - For contiguous FP16/FP32 KV caches (`!state.k_cache_f16.empty()` or `!state.k_cache.empty()`), every token `t` writes to a disjoint slice `position = position_start + t` — trivially parallelizable via `parallel_for_rows(batch_size, ...)`!
   - For paged KV (`state.pages.width() != 0`): add a `state.pages.append_batch_reserve(batch_size)` (or `write_at(position, k, v)`) helper in `include/qwen35x/cpu/kv_pages.h` so parallel workers can write directly to page slots without serializing on `append()`!

**Validation & Gate for Workstream C:**
- Bitwise-exact full-vocabulary logit parity across 0.8B, 2B, 4B (P=32, P=512, P=4096, paged and contiguous KV).
- Sequential benchmark on 0.8B, 2B, 4B (AVX-512 and `--avx2`).

---

### Workstream D: Request-Init RoPE Cache & Concurrent Image Suffix `shared_prefill`

**Target:** Lower cold/short-request latency (HTTP `/v1/systemone`, chat, Vision) and higher concurrent QPS for cached-image follow-up questions. **100% bitwise-exact.**

**Files:**
- `src/runtime/cpu_engine.inl` (lines 1–85, 360–415, 688–727)

#### Step D1 — Cache 1D RoPE `cos`/`sin` Tables on `CpuModel::Impl`
Look at `src/runtime/cpu_engine.inl:395-412`:
Currently, `CpuEngine::Impl::initialize()` allocates and recomputes `capacity * (rope_dim / 2)` values of `std::cos` and `std::sin` on **every single request** (e.g., for `max_context = 4096`, `4096 * 32 = 131,072` `cos`/`sin` calls per request!).
- Move a lazily grown (or precomputed up to `max_context`) read-only `rope_inverse_frequency`, `rope_cosine`, `rope_sine` table onto `CpuEngine::Impl` (protected or single-threaded on the engine thread, since `CpuEngine` is single-owner).
- For text requests (`!s.spec.image`): either point `s.state` at the shared `std::span<const float>` / `const float *` (zero allocation, zero `cos`/`sin`, zero `memcpy`!) or `std::memcpy` from the cached table.
- For image requests (`s.spec.image`): copy the cached 1D table up to `capacity` and call `set_image_rope` only for positions `[image.token_offset, capacity)`.
- **Expected impact:** Eliminates ~0.5–2.0 ms of per-request setup latency on short HTTP Decisions (`74`-token tickets) and Vision requests.

#### Step D2 — Allow `shared_prefill` on Post-Image Prefix-Restored Suffixes
Look at `src/runtime/cpu_engine.inl:689-692`:
```cpp
bool short_readout(const Sequence &s) const {
  auto remaining = s.spec.prompt_tokens.size() - s.result.committed_tokens;
  return !s.spec.image && !s.spec.selected_logit_tokens.empty() && remaining > 0 && remaining <= 128;
}
```
Notice that when a Vision request hits the `Context + Image` prefix cache (`s.result.committed_tokens >= s.spec.image->token_offset + s.spec.image->width * s.spec.image->height`), ALL remaining tokens are pure text tokens, and `s.state.rope_cosine`/`rope_sine` already hold the exact post-image M-RoPE positions!
- Verify `shared_prefill` (`src/runtime/cpu_engine.inl:694-727`) uses each segment's own `part.state->rope_cosine` / `rope_sine` (it does, via `attend(*part.state, part.position, ...)` in `prefill.inl:736`!).
- Allow `short_readout` when `!s.spec.image || s.result.committed_tokens >= image_end`!
- **Impact:** Concurrent follow-up questions on cached images (or concurrent questions mixed with text Decisions) batch their Q4 projections together in `shared_prefill`! Add a concurrent multi-image + text test to verify exact answer parity.

---

### Workstream E: Full-Attention AVX-512 Decode & Long-Context Tiled Attention

**Target:** Faster long-context (4K–16K) decode and prefill on AVX-512 hosts.

**Files:**
- `src/cpu/full_attention_avx512.cpp` (new isolated TU, register in `CMakeLists.txt` under AVX-512 flags)
- `src/cpu/full_attention.cpp`
- `src/cpu/full_attention_tiled_simd.inl`
- `tests/full_attention_tiled_test.cpp`

#### Step E1 — Native 16-Wide AVX-512 GQA-4 Decode Attention Kernel
Currently, full-attention decode on AVX-512 falls back to the 8-wide AVX2 kernel (`src/cpu/full_attention_avx2.cpp`).
- Implement `causal_attention_decode_gqa4_partial_avx512` (16-wide FP32 using `_mm512_cvtph_ps(_mm256_loadu_si256(...))` to widen 16 FP16 K/V elements in a single instruction instead of two 8-wide AVX2 loads, sharing each K/V load across all 4 query heads per KV head!).
- Plug it directly into the existing Split-K path in `src/runtime/layers.inl` (which already supports 0.8B, 2B, and 4B).
- Benchmark on 0.8B, 2B, and 4B at context **512, 2048, 4096, and 8192** (both B=1 and B=16!).

#### Step E2 — Spill-Free `R=6` or `R=8` Tiled Prefill Attention Only for Long Contexts
In Phase 1, `R=8` slowed P=512 by −2.9% (overhead on short contexts where `seq_len <= 512`), while improving P=4096.
- Profile `full_attention_tiled_simd.inl` at P=4096 and P=8192 on 0.8B, 2B, and 4B.
- Test using 16-wide `_mm512_cvtph_ps` in K/V packing (currently 8-wide) independently from changing `R`, and test `R=6` (12 ZMM QK/PV accumulators, zero spills) gated on `seq_len >= 1024`.

---

### Workstream F: Build-System (LTO / PGO) & Vision Sidecar Cold-Latency Trials

#### Step F1 — Link-Time Optimization (`-flto=auto`) Screen
- Test a clean Release build with `-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON` (or `-flto=auto` on GCC 16.2) across 0.8B, 2B, 4B (P=512, P=4096, B=1, B=16).
- **Important:** Verify ISA isolation is preserved under LTO (no AVX-512 instructions leaking into AVX2/scalar TUs — inspect with `objdump -d` and run `--avx2` tests on `qwen35_cpu_bench` and all CTests!).
- Only enable by default if measurably positive AND verified safe for runtime ISA dispatch across Linux/Windows.

#### Step F2 — Qev Vision Sidecar Cold-Latency Optimization
In `benchmarks/perf-review-2026-12-01/vision-prefix-bench.json`, cold 5-question Vision HTTP latency is **358.3 ms** vs. warm **57.6 ms** — meaning **~260 ms** is spent in `QevVisionSidecar::encode` (`--vision-threads 4`).
1. Benchmark `--vision-threads 4` vs `6` vs `8` on cold 180-token and 196-token image uploads (`taskset -c 0-7`, `benchmarks/perf-review-2026-12-01/bench-vision-prefix.py`).
2. Evaluate default `--vision-threads` heuristic when `--threads 8` is passed (e.g., `std::min(inference_threads, 8)` instead of hardcoded `4` when no concurrent inference is competing, or document the tradeoff for single-request latency vs. mixed traffic).
3. Re-check `mmproj-qev-0.8b-ffn-q4.gguf` and `mmproj-qev-0.8b-tower-q4.gguf` (already on disk in `benchmarks/qev-vision-08b/`) if cold encoder latency is a priority, keeping quality parity verified against `benchmarks/qev-vision-08b/sidecar-final-matrix.json`.

---

## 4. Exact Offline Build, Test & Benchmark Commands

### Offline CMake Configure (No Network Required)
All FetchContent dependencies are already cached locally:

```sh
# Engine + standard HTTP server (no vision sidecar):
cmake -S . -B benchmarks/phase2/build-std -DCMAKE_BUILD_TYPE=Release \
  -DQWEN35_BUILD_SERVER=ON -DQWEN35_BUILD_SERVER_VISION=OFF \
  -DFETCHCONTENT_SOURCE_DIR_UTF8PROC=/home/sebastian/Development/qwen35-cpu/build-linux/_deps/utf8proc-src \
  -DFETCHCONTENT_SOURCE_DIR_BATCH_SQLITE=/home/sebastian/Development/qwen35-cpu/build-qev-refresh/_deps/batch_sqlite-src \
  -DFETCHCONTENT_SOURCE_DIR_CHAT_JINJA=/home/sebastian/Development/qwen35-cpu/build-qev-refresh/_deps/chat_jinja-src \
  -DFETCHCONTENT_SOURCE_DIR_HTTP_HEADERS=/home/sebastian/Development/qwen35-cpu/build-qev-refresh/_deps/http_headers-src \
  -DFETCHCONTENT_SOURCE_DIR_JSON_HEADERS=/home/sebastian/Development/qwen35-cpu/build-qev-refresh/_deps/json_headers-src
cmake --build benchmarks/phase2/build-std -j16

# Vision HTTP server + probe:
cmake -S . -B benchmarks/phase2/build-vision -DCMAKE_BUILD_TYPE=Release \
  -DQWEN35_BUILD_SERVER=ON -DQWEN35_LLAMA_VISION_EXPAND_Q8=ON -DQWEN35_BUILD_SERVER_VISION=ON \
  -DQWEN35_LLAMA_VISION_SOURCE_DIR=/home/sebastian/Development/qwen35-cpu/benchmarks/qev-vision-08b/llama-sidecar-source \
  -DQWEN35_LLAMA_VISION_LIBRARY_DIR=/home/sebastian/Development/qwen35-cpu/benchmarks/qev-vision-08b/llama-sidecar-build/bin \
  -DFETCHCONTENT_SOURCE_DIR_UTF8PROC=/home/sebastian/Development/qwen35-cpu/build-linux/_deps/utf8proc-src \
  -DFETCHCONTENT_SOURCE_DIR_BATCH_SQLITE=/home/sebastian/Development/qwen35-cpu/build-qev-refresh/_deps/batch_sqlite-src \
  -DFETCHCONTENT_SOURCE_DIR_CHAT_JINJA=/home/sebastian/Development/qwen35-cpu/build-qev-refresh/_deps/chat_jinja-src \
  -DFETCHCONTENT_SOURCE_DIR_HTTP_HEADERS=/home/sebastian/Development/qwen35-cpu/build-qev-refresh/_deps/http_headers-src \
  -DFETCHCONTENT_SOURCE_DIR_JSON_HEADERS=/home/sebastian/Development/qwen35-cpu/build-qev-refresh/_deps/json_headers-src
cmake --build benchmarks/phase2/build-vision --target qwen35_cpu_server qev-vision-probe -j16
```

### Mandatory Verification Suite (Run Before Every Commit)
```sh
# 1. Full model-free CTest suite (26+ tests, including vision_runtime & systemone_protocol):
ctest --test-dir benchmarks/phase2/build-std --output-on-failure

# 2. Model-backed parity & scheduler tests (AVX-512 + AVX2):
benchmarks/phase2/build-std/cpu_batch_model_test models/qwen3.5-0.8b-linux models/qwen3.5-0.8b-linux/model.q35h
benchmarks/phase2/build-std/cpu_batch_model_test models/qwen3.5-0.8b-linux models/qwen3.5-0.8b-linux/model.q35h --avx2
benchmarks/phase2/build-std/cpu_prefill_chunk_model_test models/qwen3.5-0.8b-linux models/qwen3.5-0.8b-linux/model.q35h --pages
benchmarks/phase2/build-std/cpu_prefill_chunk_model_test models/qwen3.5-0.8b-linux models/qwen3.5-0.8b-linux/model.q35h --pages --avx2
benchmarks/phase2/build-std/cpu_prefix_model_test models/qwen3.5-0.8b-linux models/qwen3.5-0.8b-linux/model.q35h
benchmarks/phase2/build-std/cpu_scheduler_model_test models/qwen3.5-0.8b-linux models/qwen3.5-0.8b-linux/model.q35h --pages
benchmarks/phase2/build-std/cpu_draft_model_test models/qwen3.5-0.8b-linux models/qwen3.5-0.8b-linux/model.q35h

# 3. Vision end-to-end tests (whenever server/engine/vision files change):
python3 tests/qev_vision_probe_test.py \
  --probe benchmarks/phase2/build-vision/qev-vision-probe \
  --model-dir dist/qev-h128-public-final \
  --projector benchmarks/qev-vision-08b/mmproj-qev-0.8b-Q8_0.gguf --threads 4 --expand-q8
benchmarks/qev-vision-08b/venv/bin/python tests/qev_vision_server_test.py \
  --server benchmarks/phase2/build-vision/qwen35_cpu_server \
  --probe benchmarks/phase2/build-vision/qev-vision-probe \
  --model-dir dist/qev-h128-public-final \
  --projector benchmarks/qev-vision-08b/mmproj-qev-0.8b-Q8_0.gguf --threads 4
```

### Sequential Benchmarking Protocol

Run the baseline and candidate in the same sequential series on cores 0–7.
Use the same fixtures, ISA and cache settings. Reuse an existing controlled
measurement when it already answers the question.

1. **Screen** with one warmup and one measured pass on two to four cases,
   starting with 0.8B. Two forced outputs usually suffice for prefill.
   Use a short decode such as 32 outputs. Pick the workload that exercises the change and one control
   when it can affect the decision. Target 30–90 seconds.
2. **Confirm** candidates that show a useful gain with one warmup and three
   measured passes on the affected workloads. Add a larger model, AVX2,
   a longer context or batch 16 when it tests a distinct behavior or a
   regression risk. Use full logits for batch-16 comparisons and a registered
   prefix for isolated long-context decode. Target two to four minutes.
3. **Publish** one complete 33-case same-day README series after the runtime
   decisions are finalized. Synchronize README and the model card, regenerate
   the chart, and retain the compact evidence and provenance in `docs/results/`.

```sh
runs=1  # Use 3 for confirmation.
OMP_NUM_THREADS=8 taskset -c 0-7 .cache/powershell/pwsh -NoLogo -NoProfile \
  -File scripts/benchmark-inference-seq.ps1 \
  -Matrix <your-paired-matrix.json> \
  -OutputDir benchmarks/phase2/<experiment-name> \
  -Affinity 255 -WarmupRuns 1 -Runs "$runs"
```

Keep raw results and builds under ignored `benchmarks/`. Commit winning
workstreams locally and push only on explicit request.

---

## 5. Tracking Checklist (Phase 2)

[Local Phase 2 measurements](benchmarks/cpu-performance-phase2-local-2026-12-01.md)

- [x] **A0** Inspect `ik_llama.cpp` AVX-512 VNNI prefill kernel (`benchmarks/readme-all-engines-2026-12-01/ik-source/`) + capture updated stage profile on 0.8B/2B P=512.
- [x] **A1** Screened X16 projection, embedding and head variants. The measured gain was concentrated on 2B prefill and both X16 variants increased load time.
- [x] **A2** Benchmarked AVX-512 tiles with folded broadcasts. The incumbent kernel was faster at 128 tokens on both tested shapes.
- [x] **A3** Measured 128, 256 and 512 tokens and 2D partitioning. Selected 256 for long native 0.8B and 2B VNNI prompts.
- [x] **B** Measured blocked Chunkwise-WY and scored 8,192 WikiText-2 targets. The sequential path remains the default after the speed and parity checks.
- [x] **C1** Fused prefill RMSNorm and residual addition into existing H128 activation-pack workers.
- [x] **C2** Benchmarked the AVX-512 DeltaNet gate packing variant. The existing head-range gate remains the default.
- [x] **C3** Selected zero-copy and parallel full-attention token preparation for contiguous and paged KV.
- [x] **D1** Screened a shared 1D RoPE table. The end-to-end 74-token readout changed by 0.01 ms.
- [x] **D2** Enabled shared prefill for text suffixes after cached image rows. Verified bitwise selected logits with two image grids and text.
- [x] **E1** Selected native 16-wide AVX-512 GQA-4 decode for non-Split-K FP16 contexts from 2,048 tokens. Validated batch-16 throughput through 8,192 tokens.
- [x] **E2** Selected eight-row AVX-512 tiled attention from 1,024 context tokens. Measured independent 16-wide KV packing and six-row alternatives.
- [x] **F1** Screened GCC LTO and checked Linux ISA dispatch. The measured cases showed no useful gain, so the standard Release build remains the default.
- [x] **F2** Tested four, six and eight encoder threads with 180- and 196-token images and replayed the compact Q4 quality fixtures. Four threads remain the shared-host default.
