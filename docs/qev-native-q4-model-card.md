---
license: apache-2.0
base_model: labqoat/qev-0.8b
base_model_relation: quantized
tags:
- cpu
- quantized
- qwen3.5
- decision-model
- custom-format
---
# Qev 0.8B Native Q4

A **466 MB** text-only checkpoint for ranking options, answering yes/no
questions and assigning scores with [Qev](https://huggingface.co/labqoat/qev-0.8b).
It runs on the [qwen35-cpu server](@ENGINE_URL@/tree/@ENGINE_REVISION@)
through `POST /v1/systemone`. The server reads the option logits on CPU
without generating text. Use this model for choosing among supplied options.
Your application handles any actions and permissions.

## Download and serve

Build the tested engine revision on Linux and download all runtime files
into the same directory. The server requires the native `.q35h` format,
the tokenizer and `qev_config.json`. Python is only needed for the download
if you use the Hugging Face CLI.

```sh
git clone @ENGINE_URL@.git
cd qwen35-cpu
git checkout @ENGINE_REVISION@
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target qwen35_cpu_server -j 8
hf download danmoreng/qev-0.8b-Native-Q4 --local-dir models/qev-native
build/qwen35_cpu_server --model-dir models/qev-native --threads 8 --decision-encoding per_question
```

In another terminal, try a support ticket.

```sh
curl http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "My card was charged twice. Please refund the duplicate.",
  "encoding": "per_question",
  "questions": {
    "department": {
      "type": "choice",
      "instructions": "Which team should handle this ticket?",
      "criteria": {"billing": "payments and refunds", "tech": "bugs", "sales": "upgrades"}
    }
  }
}'
```

Read `answers.department.choice` and `answers.department.probabilities`.
The API uses the same model ID as the
[425 MB checkpoint](https://huggingface.co/danmoreng/qev-0.8b-H128-Q4-G32-DOT4).
Identify the exact model by its repository and weight hash.
[API guide](@ENGINE_URL@/blob/main/docs/server.md#qev-decision-api).

## Quantization and calibration

The source is [labqoat/qev-0.8b at 6334efd](https://huggingface.co/labqoat/qev-0.8b/tree/6334efd2d556cad22a3040049efb2887a60e7fb2),
a decision fine-tune of Qwen3.5-0.8B-Base. The quantization uses the original
BF16 text weights. Vision weights are omitted.

- **H128/Q4-G32-DOT4** with IQ4_NL and groups of 32 for 67 matrices,
  including the shared embedding and output head. Scale refinement uses
  block-128 error compensation with damping 0.03 in the body and 0.003 in the head.
- **48 Q8 matrices** comprise 18 fused B/A gates, 18 linear attention
  outputs, six fused QKV projections and six attention outputs.
  The remaining 133 auxiliary tensors use FP32.
- Qev-specific activation statistics cover 1,280 requests with 283,406 input
  tokens. The original 1,024 training and generated cases were extended with
  192 German and 64 English prompts, including 128 tool-routing decisions.
  The body uses up to 256 sampled positions per request. The tied head
  uses the final answer position only.
- The 255 option IDs and upstream temperatures are unchanged. Choice uses 1.7,
  noul uses 0.9 and score uses 1.25. Weight calibration does not establish that
  any given confidence threshold is reliable in your application.

The weight file contains 466,124,032 tensor bytes and occupies 466,156,736 bytes.
The tokenizer and configuration are separate. See `quantization.json` for
source revisions, data attribution, checksums and packing details.
`model.q35h` SHA-256 is `@SHA256@`.

## CPU performance

The Windows Ryzen 9 9955HX3D test sent 130 distinct decisions serially to
each model on the same server with eight threads, a 128-token prefill chunk
and prefix caching off. Each value is the median of three measured runs
following one warmup. These are HTTP decisions, including prompt processing.

| Native CPU checkpoint | Decisions/s | Median latency | P95 latency |
| --- | ---: | ---: | ---: |
| Qev Native Q4 (466 MB) | 3.01 | 334 ms | 423 ms |
| Qev Q4 (425 MB) | 2.35 | 448 ms | 525 ms |

## Decision quality

The 130-request sample covers 50 German tickets, 16 English tickets and
64 German tool-routing decisions. Native Q4 got 40, 14 and 30 correct
respectively. The 425 MB checkpoint got 32, 15 and 30. On tool routing, five
errors were corrected and five previously correct decisions became errors.
Validate routing and confidence thresholds on representative inputs before
changing deployment defaults.

**Abstention needs particular care.** The interrupted
[When2Call](https://huggingface.co/datasets/nvidia/When2Call/tree/0582f7749df63a96fdc3070932e83e72396ace53)
check only covered 246 cases where the correct action was `cannot_answer`.
Native Q4 identified 37 of these cases. The archived 425 MB native model
identified 51 on the same inputs. This single-category subset cannot
estimate overall tool-routing quality. Full Jev Skills and When2Call scores
are unavailable for this checkpoint.
[Methods and evidence](@ENGINE_URL@/blob/main/docs/benchmarks/qev-native-q4-2026-12-12.md).
