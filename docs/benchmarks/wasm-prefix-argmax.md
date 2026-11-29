# Browser prefix reuse and greedy decode on 0.8B

On a Ryzen 5 7600, reusing shared question prefixes reduced mean decision time
across eight distinct Snake boards from **1,526 to 947 ms per board**.
Greedy text generation on the base Qwen3.5-0.8B checkpoint increased from
**44.6 to 77.7 decode tokens/s**. The Playground runs qev option scoring.
Free text uses the engine's full-vocabulary greedy path.

## Decision latency

Median worker wall time in milliseconds, four inference threads, three measured
runs. Columns compare the previous public Space runtime, a fresh build of
unmodified `main` at `2c7bd99`, and the candidate. All three ran on the same
local host with the same worker and pinned qev weights. An unrelated ticket
warmed the model. The first board includes tokenization, snapshot construction,
restores, option scoring and worker overhead. Model download and startup are
outside the timer.

| Request | Previous Space, ms | Previous main, ms | New, ms | Speedup vs main |
| --- | ---: | ---: | ---: | ---: |
| One ticket question, no matching prefix | 314 | 331 | 323 | 1.03× |
| First Snake board, three questions | 1,647 | 1,710 | 865 | 1.98× |
| Identical board immediately repeated | 1,674 | 1,641 | 432 | 3.80× |
| Eight distinct boards, mean per board | — | 1,526 | 947 | 1.61× |

The first board contains 387 logical input tokens across three rows. Their
longest common prefix is 104 tokens. With 32-token chunks the engine saves
96 tokens while processing the first row. It evaluates 195 tokens and restores
192 on that request. Repeating the board evaluates 99 and restores 288.
The eight-board trace evaluated 1,734 of 2,886
row tokens, with 1,152 restored. Both builds returned identical
answers and FP32 option logits for every board and selected all eight moves in
the captured sequence. The reported trace statistic
is the median of the three within-run means, excluding the warmup ticket.

The single-ticket control had no reusable prefix. At six threads its median
increased from 230 to 270 ms. This control showed no consistent speedup.

The session retains up to 64 MiB of prefix snapshots. Only exact leading token
IDs can match. A multi-question request can register one shared checkpoint,
and later requests can reuse it until eviction, retuning or unload. Each row
gets its own writable inference state. The observed linear WASM heap for the
first board was 548.8 MiB in both builds.
This metric measures reserved linear memory and excludes other browser memory.

## Free text generation

The text harness links the same production core with a benchmark entry point.
It submits a fixed 64-token prompt to `CpuEngine` at batch size one, temperature
zero and repetition penalty one. Prefill emits the first token. The timed decode
then emits another 32 tokens through the full vocabulary head, using six threads.
Each process warms the same prompt once before the measured request.

| Greedy decode | Run 1, tok/s | Run 2, tok/s | Run 3, tok/s | Median, tok/s |
| --- | ---: | ---: | ---: | ---: |
| Previous main | 44.6 | 32.0 | 45.7 | 44.6 |
| WASM SIMD argmax | 86.9 | 72.8 | 77.7 | 77.7 |

All 33 generated token IDs matched before and after in every measured run.
The new kernel projects eight vocabulary rows with the WASM DOT4 tile and uses
SIMD comparisons to skip tiles that cannot improve the maximum. Competitive
rows retain token-index order and use the existing sign-aware repetition
penalty. The scalar and native dispatch paths are unchanged.

## Validation and reproduction

Chromium 159.0.8154.6, Linux x86-64, Emscripten 6.0.13, optimized
`fma-threads` build. All timed processes were pinned to logical CPUs 0–5
(one thread per physical core). The sequential runner alternated case order
with one process warmup and three measured runs. The [measurements](../results/wasm-prefix-argmax-2026-11-29/measurements.json)
contain per-run times, six-thread decision results, checkpoint and binary
hashes, commands and the generated IDs.

The uncached baseline and updated browser returned bit-identical option logits
on 18 frozen requests (24 questions) and 6
prefix edge cases (11 questions). These cover a full-prompt cache
hit with zero tokens left to evaluate, a changed leading state, a short miss,
joint encoding and the 128-token attention boundary with a configured chunk
of 256. Against the native reference the largest absolute probability
difference on the frozen set was 0.004,
with zero changed choices. All seven WASM variants passed their kernel tests.

1. Build the original and updated `fma-threads` core separately with
   `scripts/build-wasm.sh fma-threads`. Copy the original JS/WASM pair to
   `dist/wasm/main-before/` alongside the updated build. The historical Space
   comparison uses the saved `fma-threads` files from revision `819c279b2aa4e9cc22c01e5827de996e61598fcf`
   under `dist/wasm/published-before/`.
2. Serve the updated playground and the calibrated qev model with
   `python scripts/serve-wasm.py --model-dir models/qev --port 8768`.
   The [decision inputs](../results/wasm-prefix-argmax-2026-11-29/decisions.jsonl)
   start with the unrelated warmup ticket. The [trace](../results/wasm-prefix-argmax-2026-11-29/snake-trace.jsonl)
   then supplies eight consecutive game states from the seeded demo.
3. With the SDK active, run the [text harness build](../results/wasm-prefix-argmax-2026-11-29/build-greedy.sh)
   against each corresponding build directory and give each its own output
   directory. Provide the base text checkpoint in `models/qwen3.5-0.8b`.
4. Use the two runner matrices in the measurements JSON, substituting the local
   Playwright module and Chromium executable. From the checkout root, run each
   matrix with `scripts/benchmark-inference-seq.ps1 -Matrix MATRIX.json -OutputDir
   NEW_DIRECTORY -Runs 3 -WarmupRuns 1 -Affinity 63`.
