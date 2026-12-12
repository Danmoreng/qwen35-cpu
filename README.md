# Qwen3.5 CPU

Run Qwen3.5 text models locally on an x86 CPU. The engine ships as a native
HTTP server and a raw text-completion CLI, and can be embedded in a C++20
application. The ready-to-run **0.8B Native Q4** checkpoint uses **466 MB of weights**.
Source builds also run **2B** and **4B** text models. The engine selects AVX2
or AVX-512 kernels at runtime on supported CPUs.

[Quick start](#download-and-run) · [CPU benchmarks](#cpu-performance) · [Documentation](docs/README.md)

## What you can run

- **Local chat and tools.** Connect a chat client through OpenAI-compatible Chat Completions or Anthropic Messages for streaming text, constrained JSON and tool calls. Current source also supports OpenAI Responses and offline JSONL batches. [API and supported fields](docs/server.md)
- **Concurrent requests.** The C++ engine batches decode across active requests. Exact-prefix caching reuses work when requests share a system prompt or conversation history. [Embedding and scheduling](docs/cpu-engine-api.md)
- **Larger models and fine-tunes.** Pack 2B or 4B text weights in H128/Q4-G32-DOT4 format. The 4B profile supports optional multi-token prediction (MTP) for speculative decoding. Fine-tunes can expose classification or decision endpoints. [Packing guide](docs/quantization.md) · [4B agent benchmarks](docs/benchmarks/qwen35-4b-pi-agent.md) · [Fine-tune guide](docs/finetunes.md)
- **Decisions.** Rank options, route tickets or assign scores with the [466 MB Qev Native Q4 model](https://huggingface.co/danmoreng/qev-0.8b-Native-Q4) and the [System One API](docs/server.md#qev-decision-api). [Compare both Qev checkpoints](docs/benchmarks/qev-native-q4-2026-12-12.md) or try the separate [WebAssembly playground](https://huggingface.co/spaces/danmoreng/qev-0.8b-cpu-playground).

## Download and run

Download and extract the [latest Windows x64 or Linux x64 release](https://github.com/Danmoreng/qwen35-cpu/releases/latest).
From the extracted directory, fetch the pinned [0.8B Native Q4 model](https://huggingface.co/danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4)
and start the server. The downloader verifies each file. Linux binaries require
glibc 2.35 or newer.

Starting with v0.5.0, the server [tunes CPU placement and concurrency](docs/server.md#automatic-cpu-selection)
on first launch and saves the result locally. Use `--retune` to repeat calibration
or `--threads N` to set the thread count manually.

**Linux**

```sh
bash ./download-model.sh danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4 cf942cf357deac8ae012b5936edf9c25e007c0ee
./qwen35_cpu_server --model-dir models/qwen3.5-0.8b
```

Send a chat request from a second terminal.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Name three planets."}],"max_tokens":32,"temperature":0}'
```

<details>
<summary>Windows PowerShell commands</summary>

```powershell
./download-model.ps1 -Repo danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4 -Revision cf942cf357deac8ae012b5936edf9c25e007c0ee
./qwen35_cpu_server.exe --model-dir models/qwen3.5-0.8b
```

Send a chat request from a second PowerShell window.

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType application/json -Body '{"messages":[{"role":"user","content":"Name three planets."}],"max_tokens":32,"temperature":0}'
```

</details>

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

![Throughput on the Ryzen 9 9955HX3D at equal tensor size for Native Q4, ik_llama.cpp IQ4_K_R4 and llama.cpp IQ4_NL, in B=1 decode, B=16 decode, 512-token prefill and 4,096-token prefill.](docs/results/native-q4-prefill-2026-12-02/cpu-performance.png)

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
projection roles as Native Q4. [Paired benchmark and logit checks](docs/benchmarks/native-q4-prefill-2026-12-02.md)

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
selection. [Methods, run ranges and evidence](docs/benchmarks/native-q4-2026-12-02.md) · [2B and 4B CPU benchmarks](docs/benchmarks/readme-all-engines-2026-12-01-phase2.md) · [qev decision latency](docs/benchmarks/readme-refresh-2026-12-01.md#qev-08b-decision-latency)

## Build from source

Use a C++20 compiler, CMake 3.24+ and Ninja. On Linux, run the following from
the repository root.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

On Windows, run `./scripts/build.ps1` with Visual Studio 2022 C++ Build Tools
and PowerShell 7. For an engine and CLI build, set `-DQWEN35_BUILD_SERVER=OFF`
when configuring CMake. The engine is MIT-licensed. Model weights are distributed
separately under their own licenses.

[Documentation](docs/README.md) · [Model formats and calibration](docs/quantization.md) ·
[0.8B GGUF support](docs/q4km-native.md) · [Validation](docs/validation.md) · [Provenance](PROVENANCE.md)
