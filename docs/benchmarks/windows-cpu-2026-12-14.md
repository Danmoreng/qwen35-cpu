# Windows CPU comparison for Qwen3.5-0.8B

December 14, 2026 · AMD Ryzen 9 9955HX3D · Windows 11 build 26300 · AC power

The [README](../../README.md#cpu-performance) reports medians from one Windows
session. The [December 2 Linux results](native-q4-prefill-2026-12-02.md)
used different revisions and CPU placement. Changes between those studies
cannot be attributed to the operating system alone.

## What was measured

Each engine had eight threads and the same process affinity mask `0x550055`.
Windows could schedule workers on logical CPUs 0, 2, 4, 6, 16, 18, 20 and 22,
one thread per physical core and four cores per L3 domain. This is the placement
selected by the native sustained decode profile on this laptop. We kept it
fixed across engines and workloads. Individual engines may perform better
with other thread counts or placements.

All eight rows used an FP16 KV cache, a 16,384-token context per request
and the [same inputs](../results/windows-cpu-2026-12-14/performance.json).
For each of three workloads the [sequential runner](../../scripts/benchmark-inference-seq.ps1)
alternated case order across one warmup and three measured rounds. Each case
started in a fresh process. Throughput excludes model loading. All prompts
were processed from scratch.

* **Single request.** We tested 512 and 4,096 prompt tokens, with 128 fixed
  output IDs. The model computes full vocabulary logits at each output position.
  The first output belongs to prefill. Decode measures the remaining 127 forward
  steps. The fixed IDs keep the token history identical across quantizations.
  A greedy-only kernel that returns a token directly cannot be used for this test.
* **16 requests.** Each sequence processed 512 prompt tokens. Sequence index
  was added to the final prompt token modulo the vocabulary size. Decode counts
  2,032 total token steps across the batch. The README shows aggregate decode
  throughput and uses only the single-request runs for prefill.

## Run ranges

The following ranges cover all three timed observations in tokens/s.
The [samples](../results/windows-cpu-2026-12-14/performance-samples.csv)
also include warmups, long-context decode, batch prompt throughput and profile hashes.

| Engine / checkpoint | Decode B=1 | Decode B=16 | Prefill 512 | Prefill 4,096 |
| --- | ---: | ---: | ---: | ---: |
| **Native Q4** | 126.1–128.6 | 673.0–676.2 | 3,517.3–3,613.9 | 3,259.6–3,413.3 |
| ik_llama.cpp IQ4_K_R4 + IQ5_K head | 120.9–123.3 | 352.4–375.8 | 3,200.7–3,262.8 | 3,087.3–3,098.1 |
| ik_llama.cpp IQ4_K_R4 + Q8 map | 118.8–120.9 | 358.7–363.4 | 3,040.0–3,126.5 | 3,034.6–3,045.2 |
| ik_llama.cpp IQ4_NL + Q8 map | 119.2–120.5 | 349.1–356.9 | 2,936.3–2,963.3 | 2,816.4–2,870.2 |
| ik_llama.cpp IQ4_NL + Q5_0 head | 115.0–122.2 | 350.2–360.9 | 2,918.3–2,937.5 | 2,689.6–2,843.2 |
| llama.cpp IQ4_NL + Q5_0 head | 97.6–108.0 | 291.6–318.1 | 1,245.6–1,284.2 | 1,210.4–1,231.5 |
| llama.cpp IQ4_NL + Q8 map | 97.0–108.5 | 333.0–350.5 | 1,219.8–1,234.5 | 1,131.1–1,142.7 |
| llama.cpp Unsloth Q4_K_M | 92.7–95.1 | 316.6–344.3 | 1,364.4–1,406.3 | 1,422.1–1,437.7 |

## Builds and reproduction

| Engine | Source | Configuration |
| --- | --- | --- |
| Native Q4 | [42918d0](https://github.com/Danmoreng/qwen35-cpu/commit/42918d0b4c5deb114da8ff1d306143ecfd290ec7) | Release, runtime ISA dispatch, AVX-512 VNNI, 128-token prefill chunks |
| llama.cpp | [6492c7f](https://github.com/ggml-org/llama.cpp/commit/6492c7f4d8c3a465faee78f862c4398dbcb89d68) | CPU only, OpenMP, flash attention, default repacking |
| ik_llama.cpp | [cbccaf3](https://github.com/ikawrakow/ik_llama.cpp/commit/cbccaf356e139553a06ad11f0ff22e77378ab524) | CPU only, OpenMP, IQK flash attention, runtime repacking enabled |

The comparator revisions came from their upstream default branches on the day
of the run. All three builds used clang-cl 22.1.6 and Ninja in Release mode.
The comparator harnesses linked static GGML and llama libraries and used the
LLVM OpenMP runtime. Both reported AVX-512 VNNI. The native engine uses its own
worker pool. Set `OMP_NUM_THREADS=8` and `OMP_DYNAMIC=FALSE` for the comparison.

The unmodified ik_llama.cpp build aborted at `cgraph->n_nodes < cgraph->size`
when processing 16 sequences. We applied the existing
[graph-capacity patch](../results/readme-all-engines-2026-12-01-phase2/ik-b16-capacity.patch)
only to that build. The patch increases the graph allocation for multiple
Qwen3.5 sequences. Single-request and quality runs used the original binary.

For each of the seven GGUF configurations, a separate check compared the
last full-vocabulary logits of batch rows 0, 7 and 15 with their respective
single-request runs. It used the first 64 prompt IDs and 16 output IDs with a
1,024-token context per sequence. Across the [21 checks](../results/windows-cpu-2026-12-14/batch-checks.json),
all 21 top tokens matched. The largest per-row RMSE was 0.180497 and the
largest absolute difference was 0.988736. These checks cover one forced
continuation and do not establish identical free-running outputs.

For all four ik_llama.cpp cases the stock and patched builds produced
bitwise identical final logits at batch 8 on the same short test. The patched
batch-16 runs produced 16 distinct, finite rows per case. The first eight
rows agreed with stock batch 8 on all 32 top tokens across the four cases.

To reproduce, build `qwen35_cpu_bench` and `qwen35_cpu` from the native revision.
Configure [llama.cpp](../../tools/llama-comparison/CMakeLists.txt) with
`LLAMA_SOURCE_DIR` and [ik_llama.cpp](../../tools/ik-llama-comparison/CMakeLists.txt)
with `IK_LLAMA_SOURCE_DIR` pointing to the pinned checkouts. Use
`-DBUILD_SHARED_LIBS=OFF`, `-DCMAKE_C_FLAGS=-march=native` and
`"-DCMAKE_CXX_FLAGS=/EHsc -march=native"` for those two host-specific builds.
Build targets `llama-fixed-cpu-bench` and `ik-fixed-cpu-bench`, retaining a
separate patched IK executable for batch 16.

The [performance manifest](../results/windows-cpu-2026-12-14/performance.json)
records the benchmark matrices, CPU mask, source and binary hashes, and
checkpoint identities. Paths are relative to the repository. Remap local
binary and model paths, replace `${target_ids}` with the recorded ID string
and omit the final `--profile-json` pair supplied by the runner. Run each matrix
separately with `-Affinity 5570645 -WarmupRuns 1 -Runs 3` and a fresh output
directory. Use `python scripts/plot-native-q4-performance.py` with Matplotlib
to regenerate the equal-payload chart.

## Quality

All scoring runs used the same weight files as the speed runs. Their SHA-256
hashes match the [December 2 checkpoints](../results/native-q4-2026-12-02/performance.json).
The GGUF files include tokenizer metadata. The native weight file has separate
tokenizer assets. See the [original quantization recipes](native-q4-2026-12-02.md#quality-and-comparator-construction)
for the Q8 projection choices, tied heads and calibration details.

We checked the SHA-256 of every prompt, target sequence and frozen BF16
logit dump against the [original fixture manifest](../results/native-q4-2026-12-02/quality.json).
The teacher used llama.cpp [7170cad](https://github.com/ggml-org/llama.cpp/commit/7170cad4d02f7907517613931840cbb2367399a3).
Each candidate was scored again in a separate single-request run on Windows.
The native CLI and both comparison harnesses wrote full FP32 logits using
`--logits-out`. These captures were excluded from the speed measurements.

The mixed screen contains 1,024 scored tokens in six documents covering
German and English prose, code, arithmetic, rendered chat and long-context
code. It was also used for checkpoint selection. The WikiText-2 test subset
uses 16 English article windows with 256 prompt and 512 scored tokens each.
Context limits were 4,608 for the mixed screen and 1,024 for WikiText.
Each position used its reference target and the same preceding tokens.

We used the [logit comparison routines](../../scripts/compare-logit-dumps.py)
to validate the vocabulary and target IDs and compute log probabilities in
FP64. PPL is the exponential of the mean negative log probability of the target.
KL is the mean divergence from the teacher to the candidate over the entire
vocabulary in nats. Every scored token has equal weight.
[Suite results](../results/windows-cpu-2026-12-14/quality.json) and
[per-window scores](../results/windows-cpu-2026-12-14/quality-windows.csv)
include top-1 agreement and hashes for verification.
