# Qev image decisions on CPU

December 1, 2026. Labqoat Qev-0.8B processed images through a CPU F16 vision projector and the native H128/Q4-G32-DOT4 text runtime. The image probe ran outside the HTTP server. On a paired VisualDecisionBench pilot, native Qev scored **54/84** on questions with hard labels. The publisher's Q8_0 and F16-projector reference scored **53/84** with images and **35/84** with the attachments removed. Both image paths got both images right in all six authored counterfactual pairs.

## Public benchmarks

**VisualDecisionBench Image** is the closest fit for System One. It contains 2,000 image questions over 1,402 states, including 1,200 `choice`, 400 `noul` and 400 `score` questions. It covers photos, screenshots, charts, documents, counting and visual ratings. The official image accuracy denominator uses 1,700 hard labels. The 300 soft aesthetic ratings also contribute to probability metrics. This study uses the dataset's original question and option order in a smaller pilot. [VisualDecisionBench Image and scoring protocol](https://huggingface.co/datasets/Valen-Team/VisualDecisionBench)

**Jev Decision Index Vision** provides a broader public suite of 12,210 multiple-choice questions across 11 benchmarks. Its CV-Bench, CharXiv and Mind2Web slices cover spatial perception, charts and screenshots. Some benchmark questions use multiple images and the full leaderboard also includes private data. The Vision board's `QEV-0.8B` row links to `ken-jo/QEV-0.8B`, a separate project. [Public Vision suite](https://github.com/apolinario/decision-index/blob/main/docs/vision.md) · [Vision leaderboard](https://huggingface.co/datasets/multimodalart/decision-index-vision-leaderboard)

**JevVision v0** is Labqoat's internal 1,306-item benchmark. Its published scores describe Labqoat's tested configuration and are useful context for the CPU experiment. This study uses the publicly released VisualDecisionBench data. [Labqoat image results](https://huggingface.co/labqoat/qev-0.8b-GGUF#image-results)

## Quality pilot

| Path | VisualDecisionBench hard labels | Brier over 96 questions ↓ | Authored images correct | Both images correct |
| --- | ---: | ---: | ---: | ---: |
| Native H128/Q4-G32-DOT4 with F16 projector | **54/84 (64.3%)** | **0.419** | 12/12 | 6/6 |
| llama.cpp Q8_0 with the same F16 projector | 53/84 (63.1%) | 0.423 | 12/12 | 6/6 |
| llama.cpp Q8_0 with text input only | 35/84 (41.7%) | 0.616 | 6/12 | 0/6 |

The public image subset is pinned at `0c9e97031ca1dbc3e4f87640c03fc6c56dc8d685`. Before inference the pilot fixed 48 choices, 24 binary questions, 12 hard ordinal questions and 12 soft ordinal questions. Selection rotates across sources within each question type and sorts candidate IDs by SHA-256. Accuracy uses the 84 hard labels. Brier is the mean sum of squared probability errors against all 96 target distributions. The images were resized with bicubic filtering to multiples of 32 with a 448-pixel long-side cap, then shared byte for byte between runners. The authored pairs cover color, shape, left/right, a `noul` question and an ordinal count. Only the image changes within each pair.

The two image paths picked the same label on 92 of 96 public questions and on all 12 authored questions. Both returned valid distributions throughout. Native used 25–196 image tokens and matched the reference's input token count on 106 of 108 requests. The two remaining cases each have 12 choices and the native path uses the training-style split around each option label. The pilot supports feasibility at the tested image sizes. The one-answer accuracy difference is a descriptive result for this sample. [Per-question predictions](../results/qev-vision-cpu-2026-12-01/predictions.csv) · [Setup, metrics and hashes](../results/qev-vision-cpu-2026-12-01/summary.json) · [Publisher tokenization note](https://huggingface.co/labqoat/qev-0.8b-GGUF#evaluation)

## Native probe

The optional `qev-vision-probe` target uses the publisher's CPU F16 `mmproj` through `libmtmd`. It loads the GGUF text model's metadata with zero llama.cpp text tensor allocation. The native engine owns the Q4 text weights. It replaces the image placeholders with the projected rows and uses Qwen3.5's interleaved time, height and width rotary phases. Its KV and DeltaNet cursors still advance by row count. The existing Qev option-logit projection and decision formatting return `choice`, `noul` and `score` answers.

The prototype accepts one local image per JSONL request and answers each question in a separate prefill with fresh state. Image Decisions through the native HTTP server and shared image-prefix caching are future work. The native and reference pilots used eight physical cores on the Ryzen 9 9955HX3D's 96 MiB L3 CCD. These runs measured quality. A latency comparison needs its own repeated CPU setup.

Build the optional target with a matching CPU-only shared llama.cpp build and source tree. The pilot used llama.cpp `7170cad4d02f7907517613931840cbb2367399a3` and Labqoat GGUF revision `9550cc0d3f0e8f651cced8469ddfb89acc58c26d`.

```sh
cmake -S . -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DQWEN35_LLAMA_VISION_SOURCE_DIR=/path/to/llama.cpp \
  -DQWEN35_LLAMA_VISION_LIBRARY_DIR=/path/to/llama-build/bin
cmake --build build-vision --target qev-vision-probe
```

Use the [optional model-backed test](../validation.md#qev-image-prefill-probe) to generate and evaluate an image pair. A JSONL row for the probe has an `id`, an `image` path relative to `IMAGE_ROOT`, and a `request` with the usual `state` and `questions`. Place one `<image:bench>` marker in the state. Pass the native Qev model directory, the vision-tagged Q8_0 GGUF and its F16 projector as separate paths.

```sh
build-vision/qev-vision-probe models/qev \
  /path/to/qev-0.8b-Q8_0.gguf /path/to/mmproj-qev-0.8b-f16.gguf \
  requests.jsonl /path/to/image-root 8
```

The local run retains assets, preparation and scoring scripts, requests, responses and logs under ignored `benchmarks/qev-vision-08b/`. The retained results contain no image assets. [Native image prefill](../../src/runtime/cpu_engine_vision.inl) · [Probe CLI](../../tools/qev-vision-probe.cpp)
