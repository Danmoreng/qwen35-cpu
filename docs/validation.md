# Validation

Run checks from the repository root. Test sources and fixtures live in `tests/`;
model weights, generated browser bundles and benchmark outputs are local inputs.

## Native build and unit tests

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

The optional Qev calibration check uses the tokenizer from either Qev runtime
directory, NumPy, `tokenizers==0.23.3` and `decider-ai==1.9.0`. Set
`QEV_MODEL_DIR` to that directory before running `calibration_basis`. The test
verifies all 256 synthetic prompts against the ordered token hashes used to
calibrate Qev Native Q4. It does not need the training datasets or weights.

On Windows, use `scripts/build.ps1` followed by the same CTest command.
CTest registers additional checks when Python and NumPy are available at
configure time. Use `ctest --test-dir build -N` to inspect the actual set.

To compare MSVC with LLVM on Windows, keep separate build directories.
The optional Clang build uses the Visual Studio C++ toolchain and Windows
SDK with `clang-cl.exe` on PATH or an explicit path to that executable.

```powershell
./scripts/build.ps1 -BuildDir build-clang -ClangCl clang-cl.exe
ctest --test-dir build-clang --output-on-failure
```

For a pinned CPU benchmark, pass `--cpu-pin` to `qwen35_cpu_bench` in the
sequential runner matrix. Set the runner's `-Affinity` to one allowed logical
CPU per thread and specify the matching `--cpu-threads` count. Choose the IDs
from the target machine's topology. The benchmark fails if the mask size
differs or any binding fails. Without this option the OS assigns the threads
within the process mask.

Coverage includes Q4/DOT4/H128/Q8 and K-quant kernels, tiled attention,
DeltaNet, artifact/GGUF readers, mixed-precision and head execution, KV pages,
the tokenizer cache, sampling candidate order and the System One protocol.
Q8 and head tests exercise retained runtime and
packer features, including options used by decision calibration; they are not
disposable benchmark output. The GGML-derived K-quant fixtures have their own
[provenance](../tests/fixtures/k-quants/README.md).

### Qev image prefill probe

Build `qev-vision-probe` with the compatible CPU `libmtmd` build described in
the [sidecar report](benchmarks/qev-vision-sidecar.md#run-the-encoder). The test requires
the native H128 Qev directory and one image sidecar. It generates two non-square
PNGs locally, checks the selected labels and probabilities across the default
and 16-token prefill chunks, and checks the projector-only path and rejection
of an invalid image. Add `--expand-q8` with the patched build and a Q8_0 sidecar.

```sh
python tests/qev_vision_probe_test.py --probe build-vision/qev-vision-probe \
  --model-dir models/qev --projector /path/to/mmproj-qev-0.8b-Q8_0.gguf
```

The HTTP test requires Pillow and the patched vision HTTP build. It compares
CLI and HTTP decisions, uploads 4K PNG and JPEG inputs, and checks resized
dimensions, cache reuse, mixed traffic and rejected uploads.

```sh
python tests/qev_vision_server_test.py --server build-vision/qwen35_cpu_server \
  --probe build-vision/qev-vision-probe --model-dir models/qev \
  --projector /path/to/mmproj-qev-0.8b-Q8_0.gguf
```

## Browser contracts without model downloads

```sh
node tests/demo_scenarios_test.mjs
node tests/model_manifest_test.mjs
node tests/workerfs_test.mjs
node tests/wasm_capabilities_test.mjs
node tests/wasm_logit_parity_test.mjs
```

These check demo rules, model manifests, bounded WORKERFS reads, the fused-FMA capability guard and
bitwise-logit comparison logic. They do not replace inference in a real browser.

## Model-backed checks

The normal native build also produces `cpu_scheduler_model_test`,
`cpu_prefix_model_test`, `cpu_batch_model_test`, `cpu_draft_model_test` and
`cpu_prefill_chunk_model_test`.
They require matching model config/tokenizer files and a packed checkpoint.
The prefill chunk test also compares full-vocabulary logits with two and ten
workers to cover uneven convolution partitions. It checks four decode steps
after prefill at one, six and ten threads, comparing every logit across a
convolution ring wrap and uneven Q8 gate and DeltaNet head partitions.
For model-backed checks:

```sh
./build/cpu_scheduler_model_test models/qwen3.5-0.8b models/qwen3.5-0.8b/model.q35h --pages
./build/cpu_prefix_model_test models/qwen3.5-0.8b models/qwen3.5-0.8b/model.q35h
./build/cpu_draft_model_test models/qwen3.5-0.8b models/qwen3.5-0.8b/model.q35h
./build/cpu_batch_model_test models/qwen3.5-0.8b models/qwen3.5-0.8b/model.q35h
./build/cpu_batch_model_test models/qwen3.5-0.8b models/qwen3.5-0.8b/model.q35h --avx2
./build/cpu_prefill_chunk_model_test models/qwen3.5-0.8b models/qwen3.5-0.8b/model.q35h
./build/cpu_prefill_chunk_model_test models/qwen3.5-0.8b models/qwen3.5-0.8b/model.q35h --pages
./build/cpu_prefill_chunk_model_test models/qwen3.5-0.8b models/qwen3.5-0.8b/model.q35h --avx2
python tests/server_smoke.py --help
python tests/systemone_readout_parity.py --help
python tests/server_api_test.py --help
```

The batch model check compares full-vocabulary logits with an unfused MLP
reference for single requests. It covers batches of 4–32 requests, including
incomplete four-token groups. A mixed batch also checks raw logits and seeded
tokens against individual requests with different sampling settings. The
optional `--avx2` run requires an AVX2 backend. The scheduler check exercises
prefill and decode progress under continuous arrivals of short requests.

The prefill-chunk model check requires the same optional model files. It compares
full-vocabulary logits at chunk 128 against chunks 32/64/512/1024, including registered
prefixes ending before and after the initial attention boundary. Run it with and
without shared FP16 KV pages. The qev AVX2 tuning study uses the pinned public
qev model; see [the report](benchmarks/qev-avx2-cloud.md).

`server_smoke.py` covers completion validation, concurrency and prefix behavior.
It also tests keyless chat on the loopback alias `127.0.0.2`, default refusal
without the LAN flag and the precedence of a configured API key. The
`server_lan` CTest checks IPv4 and IPv6 address ranges without a model.
`server_api_test.py` compares chat requests against raw completion using pinned
Qwen template fixtures, including Unicode and multi-turn history. `--sdk` also
checks the official OpenAI and Anthropic Python clients, including streaming,
Messages token counts, stop identity, cache accounting and typed errors; install dependencies with
`python -m pip install -r tests/requirements-server-sdk.txt`. The C++ protocol test compares prompt bytes against golden Jinja outputs for
Unicode whitespace, text parts, reasoning history, thinking overrides and
tool calls. A custom fixture covers per-checkpoint template and special-token
selection. To regenerate the Qwen goldens run
`python tests/generate_chat_fixtures.py models/qwen3.5-0.8b/tokenizer_config.json`
with Jinja2 installed.
Streaming checks cover JSON/SSE output and usage parity, hidden stop sequences,
disconnect recovery and pre-stream validation errors. Host tests cover every
byte split of a Unicode/stop fixture, partial UTF-8, overlapping stops and bounded
event queues with a separate terminal lane. The scheduler model test verifies
that generated-token accounting includes stop tokens withheld from output.
Structured-output tests cover JSON syntax, UTF-8 and surrogate escapes, schema
requirements/bounds, invalid keywords, EOS masking and all-masked failures.
The server API test sends the [Home Assistant llama.cpp setup probe](https://github.com/home-assistant/core/blob/2026.12.2/homeassistant/components/llama_cpp/api.py)
with an empty tool schema over JSON and SSE. It requires no Home Assistant installation.
The `server_structured` CTest uses the 14 device tool schemas from Home Assistant
Core 2026.12.2, with descriptive text removed or shortened, in
`tests/fixtures/ha-device-tools.json`. It checks permitted and rejected argument
values, optional time fields, final argument validation and the 128-tool limit.

For the optional integration check, use a separate Python 3.14 environment
with Home Assistant Core 2026.12.2, its conversation dependencies
(`hassil==3.13.1`, `gazetteer-matcher==1.1.0`, `home-assistant-intents==2026.12.1`),
`probatio==0.13.0`, `openai==3.26.0` and the downloaded Native Q4 model.

```sh
python tests/home_assistant_tools_test.py --server build/qwen35_cpu_server --model-dir models/qwen3.5-0.8b
```

The test starts a loopback server and uses Home Assistant's llama.cpp client,
tool serializer and response adapters with a simulated device inventory. It
checks setup, chat and six or fourteen real tool definitions over JSON and SSE.
A named function and a fixed brightness range isolate the argument and result
round trip from model accuracy. No real device or running HA instance is needed.

Real-model checks exercise greedy and sampled schema output, JSON/SSE parity,
required/named tool choice, SDK argument deltas, tool-result history and truncated
calls through both APIs. The scheduler verifies constraint acceptance on single
and batched greedy paths with independent per-request state.
Automatic-cache checks cover cold/warm response parity, cache-key isolation,
concurrent single-flight reuse and growing chat history. Model scheduler tests
compare full-vocabulary logits while extending a cached prefix, check longest
exact matches and namespace separation, and force LRU eviction under a small
budget. Decision HTTP checks can compare against `--reference-server` to verify
answers and usage against an uncached prior build.
`systemone_readout_parity.py` compares full and selected decision readouts and
chunk sizes over HTTP. `systemone_server_smoke.py` and
`systemone_tokenizer_parity.py` additionally accept prepared protocol/reference
inputs; see their `--help` before running them.

`calibration_packer_model_test.py` requires explicit `--packer`, `--model-dir`
and `--calibration` inputs. It verifies malformed offline calibration data is
rejected without leaving output artifacts.

For WASM kernel, quantizer, UI and full-model parity checks, follow the
[browser build guide](browser/build.md). Native browser-reference and
selected-logit model targets are enabled with `-DQWEN35_BUILD_WASM=ON`.
Browser integration scripts require a local served bundle, model and Playwright;
they are deliberately separate from the dependency-free Node contract tests.
The UI suite exercises cold, repeated and changed Snake requests with the
published qev checkpoint. All seven WASM kernel builds check greedy argmax
against scalar results, including repetition penalties, offsets, ties and
partial tiles. The [0.8B comparison](benchmarks/wasm-prefix-argmax.md) includes
the opt-in browser text-generation harness and prompt for full-model replay.

The WASM quantization test also compares the decode full-attention outputs and
score scratch bit for bit with the scalar backend. Cases cover disjoint head
pairs, unaligned output, padded score rows and context lengths on either side
of the SIMD tile boundary, up to 513 tokens.

## CI and release checks

The [workflow](../.github/workflows/build-release.yml) builds on Windows/MSVC
and Ubuntu/GCC, runs CTest and Node contracts, and verifies decision HTTP
readout parity with the pinned public qev model. Base-model scheduler and
extracted-package HTTP checks run when the pinned model variables are configured;
release tags require those variables. See [publication](publishing.md).

Passing correctness checks does not establish a new speed or quality score.
Run timed comparisons separately through `scripts/benchmark-inference-seq.ps1`.

## JevBench decision comparison

`scripts/evaluate-jevbench.py` requires the pinned JevBench checkout
`1bcc55eb6c8cffde2306b3db03ede39b61c6152a` and the checksum-verified public
qev checkpoint. Its default backend uses the native server. The optional
`--backend llama` path requires a CPU `llama-server` build with `/v1/systemone`
support, its source checkout, and the pinned publisher Q8_0 or BF16 GGUF named
by the driver. These inputs are optional and are not downloaded by CTest.
The harness, adapters and scorer remain unmodified; no Python model runtime
is required. The full serial measurement uses the sequential PowerShell runner
with one warmup and three measured passes.

`scripts/summarize-jevbench.py` verifies complete task coverage, raw response
hashes, strict schema validity, repeated predictions/probabilities, token usage
and server shutdown before exporting the comparison. Rendering the English
shareable PNG/SVG with `scripts/plot-jevbench.py` additionally requires
Matplotlib. See [the frozen protocol and results](benchmarks/jevbench-v1.md).

`scripts/audit-jevbench.py` recomputes paired disagreements from those saved
results. Its `--prepare` mode additionally requires `systemone_protocol_test`
and the pinned native qev tokenizer/config to export exact native input tokens.
The quality-only control uses the existing CPU `qev-llama-study` target with
the pinned BF16/Q8 GGUFs; it has no Python inference dependencies and does not
produce latency measurements. Keep one control process at a time and use a
bounded runtime that ends before the daily work cutoff.

Historical extraction and release reports remain in [Git history](history.md).

## NVIDIA When2Call decision comparison

`scripts/when2call.py` uses only the Python standard library. Preparation needs
the exact NVIDIA MCQ test file and the native `systemone_protocol_test` with
the pinned qev tokenizer/config. Evaluation needs the native qev server, the
publisher Q8/BF16 GGUFs and CPU llama.cpp described in the JevBench section.
Optional `--backend vulkan` uses a separate stock build of that same revision
at `.cache/llama-qev-vulkan/bin/llama-server`, with the B70 as `Vulkan0`.
The native engine does not gain a GPU backend. Compare the complete GPU runs
against CPU decisions on the frozen 128-item panel.
Every request must fit its context window; actual token counts, zero generated
tokens and disabled prefix caching are checked. Run performance cases through
`benchmark-inference-seq.ps1` with affinity 63. The driver checks the daily
deadline and terminates its own server on completion or interruption.

`python tests/when2call_test.py` checks answer-key/metadata isolation, preservation
of shuffled candidate texts and category mapping, and scoring of invalid and
unsupported-class predictions, rejection of changed prediction records, and
explicit handling of interrupted prefixes without requiring models. CTest includes it as
`when2call_scripts` whenever Python is available.
`scripts/summarize-when2call.py` independently verifies raw response hashes,
recomputes every prediction and Brier score, checks complete-test and CPU-panel
coverage, records backend agreement, and checks CPU affinity and server shutdown.
See the [When2Call protocol](benchmarks/when2call.md).

The external comparison adds `python tests/when2call_comparison_test.py`
(CTest `when2call_comparison`). It checks that AA exclusions remove only the
ask-information variant at each source ID, rejects unmatched exclusions, keeps
accuracy separate from other AA metrics, and retains explicit API choice when
rounded-probability argmax differs. The analysis needs the pinned NVIDIA file,
saved local predictions and frozen public-source snapshots; it runs no models.
Plotting needs matplotlib and only the compact chart data. See the
[comparison report](benchmarks/when2call-comparison.md) for sources and commands.

The optional native draft regression needs the standard H128/Q4-G32-DOT4 text checkpoint and an AVX2-capable x86 CPU:

```sh
./build/cpu_draft_model_test models/qwen3.5-0.8b models/qwen3.5-0.8b/model.q35h
```

It checks accepted blocks, deliberate rejections at all three positions, stop sequences, serving backpressure, fixed-seed sampling with a repetition penalty, and contiguous and paged KV. The token-lookup and protocol tests run without model weights.

## Responses SDK

Run the server with the native text model and the default 8192-token context. Install the official Python OpenAI SDK in the test environment. The integration run used SDK 3.55.0. Set `QWEN35_API_KEY` in the test environment when the server requires authentication.

```sh
python tests/responses_sdk_test.py --base-url http://127.0.0.1:8080/v1
```

Checks cover greedy chat parity, constrained sampling, typed SSE, function calls and results, input counting, history pagination, stored item references, deletion, background cancellation, replay, context truncation and rejection of unsupported capabilities.

## Server tuning

The server build registers model-free CTest coverage for topology, memory
limits, cache handling and tuning policy. The optional HTTP check requires
Python 3, a local Qwen3.5-0.8B Native Q4 directory and loopback access. Supply
the optional Qev Native Q4 directory to also check shared decision prefill.

```sh
python tests/server_tuning_smoke.py --server build/qwen35_cpu_server --model-dir models/qwen3.5-0.8b --qev-model-dir models/qev-native
```

The test uses a temporary tuning cache and checks profile changes, cache reuse,
uncached greedy decode scoring, manual overrides, seeded output parity and
concurrent decisions. The topology tests cover separate and adjacent SMT
numbering on six-core single-cache systems as well as multiple L3 domains.

## Batches SDK

```sh
python tests/batches_sdk_test.py --server build/qwen35_cpu_server --model-dir models/qwen3.5-0.8b
```

This real-model test uses the OpenAI SDK, a temporary authenticated server and an isolated SQLite database. It checks tuning and manual overrides, JSONL output parity, per-request errors, validation, pagination, cancellation and recovery after killing the server mid-batch. Pass `--qev-model-dir models/qev` to compare three batched decision outputs against the direct System One endpoint using the qev checkpoint.

### Fine-tune serving

Run `tests/classifier_smoke.py --server PATH --model-dir PRISM_DIR --panel tests/data/finetunes/prism.json` with the imported Prism package. The test compares full and selected heads and checks prefix reuse. The model-backed `cpu_scheduler_model_test` checks unrounded, request-private logits for ragged shared prefill. See [fine-tune import](finetunes.md) for reference dependencies and labeled quality panels.

For 2B model-backed validation, supply the 2B tokenizer, configuration and
matching packed checkpoint to the same batch parity test used for 0.8B.

```sh
build/cpu_batch_model_test models/qwen3.5-2b models/qwen3.5-2b/model-mse16.q35h
```

For 4B, pack the [native text-only artifact](quantization.md#qwen35-4b) and
use the optional real-model tests to exercise grouped DeltaNet heads in
prefill and decode.

```sh
model=models/qwen3.5-4b
weights="$model/model-mse16.q35h"
build/cpu_batch_model_test "$model" "$weights"
build/cpu_prefill_chunk_model_test "$model" "$weights"
build/cpu_prefill_chunk_model_test "$model" "$weights" --pages
build/cpu_draft_model_test "$model" "$weights"
```

Pass a fourth argument to validate an optional 4B MTP sidecar. This exercises
target output parity with greedy and seeded sampling, rejections, stop
sequences, scheduler backpressure, both target KV layouts and cache
retirement. It checks a shared forward with four proposed tokens, full and
partial prefix reuse, mixed draft modes, and cache-budget fallback. The
[coding and tool-call benchmark](benchmarks/qwen35-4b-mtp-coding.md)
exercises private proposal grammar, target grammar and multi-turn outputs.
The numerical probe separately compares the BF16 MTP forward
with a PyTorch calculation over the source tensors.

```sh
model=models/qwen3.5-4b
for precision in bf16 q8 h128; do
  build/cpu_draft_model_test "$model" "$model/model-mse16.q35h" "$model/mtp-$precision.q35h"
done
cmake --build build --target qwen35_mtp_probe
python tests/qwen35_mtp_reference.py --probe build/qwen35_mtp_probe \
  --model-dir "$model" --output-dir benchmarks/mtp-reference
```

The Python reference requires PyTorch, NumPy, Safetensors and the official 4B
source shards.

The real-model HTTP regression verifies a long tool reply through the SSE
endpoint, confirms that drafting continues beyond the output buffer capacity,
and checks streamed byte-stop and output parity against ordinary decoding.
Use the native 4B H128 weights and sidecar. Pass `--mtp-depth 4` to exercise
the five-row verifier. The default depth is three.

```sh
model=models/qwen3.5-4b
python tests/server_mtp_http_test.py --server build/qwen35_cpu_server \
  --model-dir "$model" --weights "$model/model-mse16.q35h" \
  --mtp-weights "$model/mtp-h128.q35h"
```

The optional [Pi Coding Agent comparison](benchmarks/qwen35-4b-pi-agent.md)
requires Linux with Bubblewrap, PowerShell 7, Pi Coding Agent 1.5.0, Node.js
and the native and ik_llama.cpp 4B files. Browser scoring additionally uses
Playwright Core and a Chromium headless-shell executable. Matplotlib renders
the phase-rate chart from the measured request CSV.
