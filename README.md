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
- **Browser decisions.** Try the separate qev-0.8b fine-tune running on your own CPU via WebAssembly. [Live playground](https://huggingface.co/spaces/danmoreng/qev-0.8b-cpu-playground)

## Download and run

Download and extract the [v0.4.0 Windows x64 or Linux x64 release](https://github.com/Danmoreng/qwen35-cpu/releases/tag/v0.4.0).
From the extracted directory, fetch the pinned [0.8B Native Q4 model](https://huggingface.co/danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4)
and start the server. The downloader verifies each file. Linux binaries require
glibc 2.35 or newer.

**Linux**

```sh
bash ./download-model.sh danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4 cf942cf357deac8ae012b5936edf9c25e007c0ee
./qwen35_cpu_server --model-dir models/qwen3.5-0.8b --threads 8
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
./qwen35_cpu_server.exe --model-dir models/qwen3.5-0.8b --threads 8
```

Send a chat request from a second PowerShell window.

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType application/json -Body '{"messages":[{"role":"user","content":"Name three planets."}],"max_tokens":32,"temperature":0}'
```

</details>

<a id="qwen35-08b-performance"></a>

## CPU performance

On December 2, 2026, the AMD Ryzen 9 9955HX3D ran all three engines sequentially
with eight threads pinned to cores 0–7. Rates are median tokens/s from three runs
after one warmup. Decode uses 512 input and 128 output tokens per request.
B=16 measures aggregate throughput across 16 requests. Prefill uses one request.
File and tensor sizes are decimal MB and describe the weight file alone.

| Engine / checkpoint | File MB | Tensor MB | Decode B=1 | Decode B=16 | Prefill 512 | Prefill 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ik_llama.cpp IQ4_NL + Q5_0 head | 467.68 | 456.72 | 103.2 | 369.6 | 3,371.8 | 2,906.6 |
| ik_llama.cpp IQ4_K_R4 + Q8 map | 477.09 | 466.12 | 102.8 | 377.4 | 3,731.2 | 3,187.6 |
| **Native Q4** | 466.16 | 466.12 | 102.2 | 568.8 | 3,232.8 | 3,022.9 |
| ik_llama.cpp IQ4_K_R4 + IQ5_K head | 467.68 | 456.72 | 101.4 | 378.6 | 3,722.2 | 3,314.8 |
| ik_llama.cpp IQ4_NL + Q8 map | 477.09 | 466.12 | 99.8 | 374.6 | 3,371.6 | 2,886.6 |
| llama.cpp IQ4_NL + Q5_0 head | 467.68 | 456.72 | 97.6 | 424.0 | 1,438.2 | 1,446.3 |
| llama.cpp IQ4_NL + Q8 map | 477.09 | 466.12 | 96.0 | 480.3 | 1,474.3 | 1,329.7 |
| llama.cpp Unsloth Q4_K_M | 532.52 | 521.56 | 87.0 | 416.7 | 1,642.9 | 1,491.9 |

Native Q4 recorded the highest B=16 throughput. At B=1 its median was within
1.1 tokens/s of the fastest GGUF result, and their measured ranges overlapped.
The Q8 map promotes the same projection roles as Native Q4. The IQ4_NL
GGUFs appear twice because both engines ran the identical files.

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
