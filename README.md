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

For a client such as Home Assistant on a trusted LAN, see [LAN access](docs/server.md#lan-access).
Starting with v0.6.0, you can explicitly allow keyless access with
`--host 192.168.1.50 --allow-unauthenticated-lan`. Substitute the server's private
IP address. A configured `QWEN35_API_KEY` still takes precedence.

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

![Equal-size Qwen3.5-0.8B checkpoints on Windows, comparing single and batched decode and prefill at two prompt lengths.](docs/results/windows-cpu-2026-12-14/cpu-performance.png)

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
[Build revisions, run ranges and reproduction steps](docs/benchmarks/windows-cpu-2026-12-14.md)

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
selection. [Quality measurements and scoring method](docs/benchmarks/windows-cpu-2026-12-14.md#quality) · [2B and 4B CPU benchmarks](docs/benchmarks/readme-all-engines-2026-12-01-phase2.md) · [qev decision latency](docs/benchmarks/readme-refresh-2026-12-01.md#qev-08b-decision-latency)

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
