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

The chart compares three checkpoints with exactly 466,124,032 tensor bytes on an
AMD Ryzen 9 9955HX3D. Native Q4 uses the optimized source build at `5a103fa`.
All runs used eight threads pinned to cores 0–7. Decode uses a 512-token prompt
and 128 output tokens per request. B=16 reports total throughput across 16 requests.
Both prefill columns measure a single request.

Rates are median tokens/s. Native Q4 and ik_llama.cpp IQ4_K_R4 + Q8 map were
measured together in seven B=1 runs and five B=16 runs. The other six rows use
the three-run comparison from earlier on December 2, 2026. Each series ran
sequentially with one warmup per case. Sizes are decimal MB for the weight file.

![Throughput on the Ryzen 9 9955HX3D at equal tensor size for Native Q4, ik_llama.cpp IQ4_K_R4 and llama.cpp IQ4_NL, in B=1 decode, B=16 decode, 512-token prefill and 4,096-token prefill.](https://raw.githubusercontent.com/Danmoreng/qwen35-cpu/@ENGINE_REVISION@/docs/results/native-q4-prefill-2026-12-02/cpu-performance.png)

| Engine / checkpoint | File MB | Tensor MB | Decode B=1 | Decode B=16 | Prefill 512 | Prefill 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ik_llama.cpp IQ4_K_R4 + IQ5_K head | 467.68 | 456.72 | 116.2 | 408.9 | 4,140.0 | 3,350.4 |
| **Native Q4** | 466.16 | 466.12 | 116.2 | 634.4 | 3,839.0 | 3,388.7 |
| ik_llama.cpp IQ4_K_R4 + Q8 map | 477.09 | 466.12 | 115.8 | 408.0 | 4,041.0 | 3,261.9 |
| ik_llama.cpp IQ4_NL + Q5_0 head | 467.68 | 456.72 | 113.7 | 411.7 | 3,546.9 | 2,931.4 |
| ik_llama.cpp IQ4_NL + Q8 map | 477.09 | 466.12 | 111.6 | 407.9 | 3,531.6 | 2,949.1 |
| llama.cpp IQ4_NL + Q5_0 head | 467.68 | 456.72 | 109.9 | 463.0 | 1,714.9 | 1,436.9 |
| llama.cpp IQ4_NL + Q8 map | 477.09 | 466.12 | 108.6 | 531.2 | 1,546.5 | 1,338.2 |
| llama.cpp Unsloth Q4_K_M | 532.52 | 521.56 | 95.2 | 462.4 | 1,736.1 | 1,523.4 |

Compared with v0.4.0, Native Q4 improved prefill throughput by **12.1% at
512 tokens** and **10.3% at 4,096 tokens**. At equal tensor size, ik_llama.cpp
led by 202 tokens/s at 512, and Native Q4 led by 127 tokens/s at 4,096.
Native Q4 also had the highest B=16 decode rate. The Q8 map promotes the same
projection roles as Native Q4. [Paired benchmark and logit checks](@ENGINE_URL@/blob/@ENGINE_REVISION@/docs/benchmarks/native-q4-prefill-2026-12-02.md)

<a id="quantization-quality"></a>

### 0.8B quantization quality

The mixed screen covers 1,024 scored tokens in six documents. WikiText-2 covers
8,192 in 16 test windows. PPL measures prediction of the reference tokens.
KL is the mean divergence from the BF16 teacher to the candidate over the
full next-token distribution, in nats. Lower values are better for both.

| Scoring engine / checkpoint | Tensor MB | Mixed PPL ↓ | Mixed KL ↓ | WikiText PPL ↓ | WikiText KL ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| llama.cpp BF16 teacher | 1,505.78 | 5.89177 | 0 | 14.38172 | 0 |
| llama.cpp Unsloth Q4_K_M | 521.56 | 6.10838 | 0.028363 | 14.77262 | 0.034771 |
| **Native Q4** | 466.12 | 6.08669 | 0.034897 | 14.79734 | 0.035432 |
| llama.cpp IQ4_NL + Q8 map | 466.12 | 6.10998 | 0.044971 | 15.61687 | 0.055936 |
| ik_llama.cpp IQ4_NL + Q8 map | 466.12 | 6.11301 | 0.044655 | 15.62530 | 0.056218 |
| ik_llama.cpp IQ4_K_R4 + Q8 map | 466.12 | 6.17915 | 0.034593 | 15.15603 | 0.042369 |
| ik_llama.cpp IQ4_NL + Q5_0 head | 456.72 | 6.14955 | 0.062789 | 15.66098 | 0.074538 |
| llama.cpp IQ4_NL + Q5_0 head | 456.72 | 6.14993 | 0.062690 | 15.66872 | 0.074537 |
| ik_llama.cpp IQ4_K_R4 + IQ5_K head | 456.72 | 6.18186 | 0.051497 | 15.69717 | 0.061386 |

Native Q4 had the lowest mixed PPL among these quantizations. Unsloth Q4_K_M
had the lowest mixed KL. The four custom GGUF exports used BF16 source weights
and no importance matrix. The mixed screen was also used for checkpoint
selection. [Methods, run ranges and evidence](@ENGINE_URL@/blob/@ENGINE_REVISION@/docs/benchmarks/native-q4-2026-12-02.md)

## License

Derived from Qwen/Qwen3.5-0.8B under Apache-2.0. The model license is included
as [LICENSE](LICENSE), with modification attribution in [NOTICE](NOTICE).
The CPU engine is separately MIT-licensed.
