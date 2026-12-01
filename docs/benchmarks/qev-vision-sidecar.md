# Qev 0.8B image sidecar on CPU

December 1, 2026. The native H128/Q4-G32-DOT4 Qev checkpoint can use a separate
image encoder and merger. The image sidecar contains the model's frozen
Qwen3.5-0.8B-Base vision tower and merger. The encoder reads the GGUF sidecar
directly through the CPU vision backend. The native tokenizer and text runtime
handle prompt construction, multimodal RoPE and decision logits. This removes
the original probe's 811,846,944-byte text GGUF dependency. [Original feasibility pilot](qev-vision-cpu.md) · [Labqoat's vision model description](https://huggingface.co/labqoat/qev-0.8b-MLX#image-input)

Use the 115.9 MB Q8_0 file with CPU expansion to F16 and a 196-token
image cap for the quality and latency setting. Use the same Q8_0 file
in its stored precision when resident memory takes priority.

## Checkpoint size

| Image sidecar | File bytes | MiB |
| --- | ---: | ---: |
| Labqoat BF16 SafeTensors for MLX | 201,200,500 | 191.88 |
| Labqoat F16 GGUF | 204,986,560 | 195.49 |
| Labqoat Q8_0 GGUF | 115,923,136 | 110.55 |
| Mixed Q4_0 FFN / Q8_0 attention and merger | 87,611,616 | 83.55 |
| Mixed Q4_0 tower / Q8_0 merger | 73,455,840 | 70.05 |

Both mixed files start with the published Q8_0 GGUF. The converter replaces
only the selected 24 or 48 tower linear matrices with Q4_0 quantized directly
from the publisher's F16 tensors. The patch stem, positional embeddings,
biases, normalization and final merger retain their Q8_0-file representations.
The GGUF and SafeTensors references differ in packaging and the precision
assigned to small tensors. [Labqoat BF16 file](https://huggingface.co/labqoat/qev-0.8b-MLX/blob/fcd607a265bd6b34a2e4e9b92564d21d05212f9a/vision.safetensors) · [Labqoat GGUF files](https://huggingface.co/labqoat/qev-0.8b-GGUF/tree/9550cc0d3f0e8f651cced8469ddfb89acc58c26d) · [Repacker](../../scripts/quantize-qev-vision.py)

```sh
PYTHONPATH=/path/to/llama.cpp/gguf-py python scripts/quantize-qev-vision.py \
  --f16 /path/to/mmproj-qev-0.8b-f16.gguf --q8 /path/to/mmproj-qev-0.8b-Q8_0.gguf \
  --mix ffn-q4 /path/to/mmproj-qev-0.8b-ffn-q4.gguf
```

## Encoder latency

Every case ran sequentially through `scripts/benchmark-inference-seq.ps1`
with one process warmup and three measured runs. One projector stayed loaded
for 24 local PNGs per run, six images in each original grid band of 24–64,
65–119, 120–142 and 143–196 image tokens. Inputs had already been resized
to multiples of 32 with a 448-pixel long-side cap, as in the original pilot.
The first image was encoded once
before collecting the 24 samples. The encoder timer covers image decoding,
resizing, normalization, tower and merger. File reading, model startup and
native text prefill are outside that timer. The machine was a Ryzen 9 9955HX3D
with affinity to physical cores 0–7 on the 96 MiB L3 CCD. The eight-worker case
used one core per worker. Latency percentiles pool 72 images per case. Load
time and process peak RSS are medians over three runs. Weight files were
already in the filesystem cache.

| Sidecar mode | Workers | Token cap | Encode p50 ms | Encode p95 ms | Load ms | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F16 | 8 | 196 | 70.6 | 110.6 | 18.0 | 237.9 |
| Q8_0 | 8 | 196 | 84.6 | 138.4 | 12.6 | 150.6 |
| Q8_0 expanded to F16 | 8 | 196 | 67.0 | 110.5 | 140.9 | 244.6 |
| Mixed Q4_0 FFN | 8 | 196 | 93.1 | 152.1 | 8.5 | 123.4 |
| Mixed Q4_0 tower | 8 | 196 | 97.2 | 158.3 | 7.1 | 109.9 |
| Q8_0 | 4 | 196 | 157.8 | 255.1 | 12.5 | 151.7 |
| Q8_0 expanded to F16 | 4 | 196 | 122.6 | 199.5 | 141.2 | 244.6 |
| Q8_0 | 8 | 128 | 79.4 | 89.5 | 12.3 | 142.8 |
| Q8_0 expanded to F16 | 8 | 128 | 63.7 | 72.1 | 148.6 | 239.7 |

With eight workers and 196 tokens, Q8_0 expansion moved encode latency
close to F16 and kept Q8_0's 43% disk saving. Expansion added about 128 ms
of one-time startup work and 94 MiB of peak memory relative to stored
Q8_0. Both Q4_0 mixes used less peak memory and took longer to encode on
this CPU backend. [Per-image encode times](../results/qev-vision-sidecar-2026-12-01/encoder-samples.csv) · [Runs, commands and hashes](../results/qev-vision-sidecar-2026-12-01/summary.json)

## Decision quality

All variants used the same native Qev text checkpoint, original question
options and output temperatures. The comparison includes 480
VisualDecisionBench questions and 12 authored counterfactual images. The 96
public pilot questions are reported separately from the 384 additional
questions. The additional selection uses distinct source image hashes absent
from the pilot and rotates sources by question type, with candidates ordered
by the SHA-256 of their IDs. It includes 192 hard choices, 110 hard binary
questions, 10 hard ordinal questions and 72 soft ratings. The native score
protocol accepts 2–10 ordered levels. Larger ordinal legends were filtered
before choosing the additional sample. Accuracy uses hard labels. Brier is
the mean sum of squared probability errors against the full distribution.
The sample is a paired format comparison at the tested resolutions. [VisualDecisionBench data](https://huggingface.co/datasets/Valen-Team/VisualDecisionBench/tree/0c9e97031ca1dbc3e4f87640c03fc6c56dc8d685)

| Sidecar and image token cap | Additional hard accuracy | Additional Brier ↓ | Top answer matched F16 | Authored pairs correct |
| --- | ---: | ---: | ---: | ---: |
| F16, 196 | 213/312 | 0.3731 | 384/384 | 6/6 |
| Q8_0, 196 | 214/312 | 0.3714 | 376/384 | 6/6 |
| Q8_0 expanded to F16, 196 | 215/312 | 0.3717 | 378/384 | 6/6 |
| Mixed Q4_0 FFN, 196 | 211/312 | 0.3868 | 343/384 | 6/6 |
| Mixed Q4_0 tower, 196 | 207/312 | 0.3936 | 337/384 | 6/6 |
| Q8_0, 128 | 217/312 | 0.3726 | 354/384 | 6/6 |
| Q8_0 expanded to F16, 128 | 218/312 | 0.3715 | 353/384 | 6/6 |

F16 decisions and probability outputs were identical to the earlier probe
on all 108 pilot and authored images. The expanded Q8_0 path matched the
F16 top answer on 378 of the additional 384 questions and reproduced all six
counterfactual pairs. The two Q4 mixes changed more top answers and increased
Brier error. Small accuracy differences among the F16 and Q8 modes are
descriptive sample results. The 128-token modes maintained aggregate accuracy
here and changed more individual decisions. Keep 196 as the quality setting
and evaluate 128 on the target workload before using its latency profile.
[Per-question results](../results/qev-vision-sidecar-2026-12-01/decision-samples.csv)

## Run the encoder

Build against matching CPU-only shared llama.cpp source and libraries pinned to
`7170cad4d02f7907517613931840cbb2367399a3`. The current integration uses
libmtmd's internal image-only interface and is verified on Linux. For the
optional in-memory expansion, apply the patch to that llama.cpp checkout
before building. A stock build can run each projector in its stored precision.

```sh
git -C /path/to/llama.cpp apply "$PWD/cmake/patches/llama-qev-vision-expand-q8.patch"
cmake -S /path/to/llama.cpp -B /path/to/llama-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_MTMD=ON
cmake --build /path/to/llama-build --target mtmd
cmake -S . -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DQWEN35_LLAMA_VISION_SOURCE_DIR=/path/to/llama.cpp \
  -DQWEN35_LLAMA_VISION_LIBRARY_DIR=/path/to/llama-build/bin \
  -DQWEN35_LLAMA_VISION_EXPAND_Q8=ON
cmake --build build-vision --target qev-vision-probe
```

For the stock library, omit the patch and set
`QWEN35_LLAMA_VISION_EXPAND_Q8=OFF`. On the patched build,
`--expand-q8` expands Q8_0 matrices directly into F16 compute weights during
the initial CPU load. One tensor and one float row are enough for conversion
scratch space. The disk file stays Q8_0. The optional encoder library
loads once, receives encoded image bytes, and returns owned F32 embedding
rows and the 2D grid. Calls on one encoder instance are serialized by its
caller. The encoder enforces a 16 MiB encoded size and 20 megapixel decoded
size limit and checks the resized grid before allocating it.

A probe JSONL row has an `id`, a relative `image` path and a `request` with
the usual System One `state` and `questions`. Put one `<image:bench>` marker
in the state. The final optional arguments select the prefill chunk size
and maximum image token count. The current quality setting is 196 tokens.

```sh
build-vision/qev-vision-probe models/qev /path/to/mmproj-qev-0.8b-Q8_0.gguf \
  requests.jsonl /path/to/image-root 8 0 196 --expand-q8
```

The [model-backed regression test](../validation.md#qev-image-prefill-probe)
generates a PNG pair and exercises the encoder and decision path. An encoder
benchmark matrix can use probe arguments
`--projector-only MMPROJ REQUESTS.jsonl IMAGE_ROOT THREADS IMAGE_MAX_TOKENS [--expand-q8]`.
The runner appends `--profile-json`.

## Native HTTP integration

Use the same encoder component in the native server behind an explicit startup
option such as `--vision-sidecar PATH`. Verify the Qev profile and bind the
sidecar and preprocessing settings to the configured native model identity.
Load one projector per server instance. Accept a single inline PNG or JPEG
through `POST /v1/systemone` and resolve its marker using the same projected
grid as the probe. Have a bounded encoder worker own the projector and submit
the resulting grid to the native inference queue. Give the worker its own
CPU budget, measured against the server's mixed text and image workload.

For repeated frames, cache the projected grid by the image bytes, projector
identity, precision mode and preprocessing settings. A 196-token F32 grid is
at most 802,816 bytes for embeddings. A 32-entry cache would require at most
24.5 MiB for those rows. Share a single owned grid across the questions of
one request. Extend native text prefix reuse only after image-aware request
state and keys include the grid identity. Measure mixed text/image load,
startup, memory, uncached latency and cache hits when the endpoint lands.
The current implementation exercises local decisions and encoder benchmarks.
