---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- cpu
- quantized
- qwen3.5
- custom-format
---
# Qwen3.5-0.8B Native Q4

CPU-ready **text-only** quantization for the
[Qwen3.5 CPU engine](@ENGINE_URL@). Native Q4 uses the custom
**H128/Q4-G32-DOT4** `.q35h` format with nonlinear four-bit codes,
calibrated H128 projections and a rotated tied embedding/output head.

## Download and run

Download the [v0.4.0 engine release](@ENGINE_URL@/releases/tag/v0.4.0) or build
a newer engine, then download this repository's files into one model directory.

```sh
./qwen35_cpu_server --model-dir /path/to/downloaded-model --threads 8
```

Use `qwen35_cpu_server.exe` on Windows. The native engine reads `.q35h`
directly and serves OpenAI-compatible Chat Completions and Anthropic Messages.
It runs with the packed weights and tokenizer. The
[engine README](@ENGINE_URL@/blob/main/README.md) provides pinned download
commands and checksum verification.

## Format and calibration

The Q4 tensors use the IQ4_NL codebook, FP16 scales over groups of 32 and
signed Hadamard transforms over 128 channels. This includes the tied
embedding/output head. The recurrent gates and selected attention projections
use packed Q8 in their identity basis. Small tensors use FP32. Runtime state
uses FP16 KV and FP32 recurrent state. The artifact contains text-only weights.

Offline fitting uses BF16 projection activations from 256 documents of 512
tokens each (131,072 tokens). The sample contains 96 prose, 80 dialog, 48 code
and 32 documentation documents. Source dataset revisions were unavailable
for this calibration snapshot. The fitting recipe uses normalized 128-channel
second moments, blockwise error compensation and a joint refit of the stored
scales. Covariance damping is 0.03 in the body and 0.003 in the rotated head.

The tensor payload is **466,124,032 bytes** and the complete artifact is
**466,156,736 bytes**. The weight SHA-256 is `@SHA256@`. See
[quantization.json](quantization.json) for provenance and
[SHA256SUMS](SHA256SUMS) for file verification. The earlier calibrated
checkpoint remains available at its
[original revision](https://huggingface.co/danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4/tree/f6cb5cf04a9094670f9041578a3f4e44b94a1395).

<a id="qwen35-08b-performance"></a>

## CPU performance

On Windows 11 with an AMD Ryzen 9 9955HX3D, Native Q4 decoded **126.4 tokens/s**
for one request and **673.4 tokens/s** in total for 16 concurrent requests.
All engines used the same eight physical cores, four per chiplet.

The table reports median tokens/s over three runs after one warmup on December 14, 2026.
Decode used 512 prompt tokens and 128 fixed output tokens per request. Each engine
computed full logits with no prompt reuse. Both prefill columns measure one request.
File and tensor sizes use decimal MB. The chart compares the three checkpoints
with exactly 466,124,032 tensor bytes.

![Equal-size Qwen3.5-0.8B checkpoints on Windows, comparing single and batched decode and prefill at two prompt lengths.](https://raw.githubusercontent.com/Danmoreng/qwen35-cpu/@ENGINE_REVISION@/docs/results/windows-cpu-2026-12-14/cpu-performance.png)

| Engine / checkpoint | File MB | Tensor MB | Decode B=1 | Decode B=16 | Prefill 512 | Prefill 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Native Q4** | 466.16 | 466.12 | 126.4 | 673.4 | 3,568.1 | 3,350.0 |
| ik_llama.cpp IQ4_K_R4 + IQ5_K head | 467.68 | 456.72 | 122.5 | 363.9 | 3,203.1 | 3,096.0 |
| ik_llama.cpp IQ4_K_R4 + Q8 map | 477.09 | 466.12 | 119.8 | 363.2 | 3,044.2 | 3,041.3 |
| ik_llama.cpp IQ4_NL + Q8 map | 477.09 | 466.12 | 119.3 | 351.8 | 2,938.5 | 2,858.2 |
| ik_llama.cpp IQ4_NL + Q5_0 head | 467.68 | 456.72 | 115.7 | 357.5 | 2,926.3 | 2,842.3 |
| llama.cpp IQ4_NL + Q5_0 head | 467.68 | 456.72 | 104.7 | 301.3 | 1,264.0 | 1,227.3 |
| llama.cpp IQ4_NL + Q8 map | 477.09 | 466.12 | 100.3 | 343.4 | 1,223.7 | 1,141.9 |
| llama.cpp Unsloth Q4_K_M | 532.52 | 521.56 | 94.6 | 326.4 | 1,401.3 | 1,432.9 |

The Q8 map uses the same projection roles as Native Q4. For B=16 only,
ik_llama.cpp required a larger computation graph to handle independent sequences.
[Build revisions, run ranges and reproduction steps](@ENGINE_URL@/blob/@ENGINE_REVISION@/docs/benchmarks/windows-cpu-2026-12-14.md)

<a id="quantization-quality"></a>

### 0.8B quantization quality

The mixed screen covers 1,024 scored tokens in six documents. WikiText-2 covers
8,192 in 16 test windows. PPL measures prediction of the reference tokens.
KL is the mean divergence from the BF16 teacher to the candidate over the
full next-token distribution, in nats. Lower values are better for both.

| Scoring engine / checkpoint | Tensor MB | Mixed PPL ↓ | Mixed KL ↓ | WikiText PPL ↓ | WikiText KL ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| llama.cpp BF16 teacher | 1,505.78 | 5.89177 | 0 | 14.38172 | 0 |
| llama.cpp Unsloth Q4_K_M | 521.56 | 6.09343 | 0.028372 | 14.77110 | 0.034797 |
| **Native Q4** | 466.12 | 6.10110 | 0.034777 | 14.79604 | 0.035437 |
| ik_llama.cpp IQ4_NL + Q8 map | 466.12 | 6.10792 | 0.044746 | 15.61847 | 0.056042 |
| llama.cpp IQ4_NL + Q8 map | 466.12 | 6.11563 | 0.044926 | 15.61781 | 0.056218 |
| ik_llama.cpp IQ4_K_R4 + Q8 map | 466.12 | 6.16028 | 0.034001 | 15.18064 | 0.042392 |
| ik_llama.cpp IQ4_NL + Q5_0 head | 456.72 | 6.14503 | 0.062428 | 15.65740 | 0.074287 |
| llama.cpp IQ4_NL + Q5_0 head | 456.72 | 6.14959 | 0.062553 | 15.67050 | 0.074584 |
| ik_llama.cpp IQ4_K_R4 + IQ5_K head | 456.72 | 6.16276 | 0.051095 | 15.69364 | 0.061438 |

Unsloth Q4_K_M had the lowest mixed PPL and KL among these quantizations.
Native Q4 had the lowest mixed PPL among the three equal-payload checkpoints.
The four custom GGUF exports used BF16 source weights
and no importance matrix. The mixed screen was also used for checkpoint
selection. [Quality measurements and scoring method](@ENGINE_URL@/blob/@ENGINE_REVISION@/docs/benchmarks/windows-cpu-2026-12-14.md#quality)

## License

Derived from Qwen/Qwen3.5-0.8B under Apache-2.0. The model license is included
as [LICENSE](LICENSE), with modification attribution in [NOTICE](NOTICE).
The CPU engine is separately MIT-licensed.
