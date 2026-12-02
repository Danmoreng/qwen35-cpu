# Standard quantization recipe

**Native Q4** is the standard Qwen3.5-0.8B checkpoint for the CPU engine.
It stores 466,124,032 tensor bytes in a 466,156,736-byte `model.q35h` file.
The download commands and matched CPU/quality measurements are in the
[README](../README.md). [Model on Hugging Face](https://huggingface.co/danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4)

## Format and calibration

Native Q4 uses the **H128/Q4-G32-DOT4** representation. Each Q4 index selects
one of sixteen nonuniform IQ4_NL reconstruction levels. An FP16 scale applies
to each group of 32 values. A seeded signed Hadamard transform mixes each
128-channel block before packing, including the tied embedding/output matrix.
The engine uses the matching basis for output projection and the inverse
transform on embedding lookup.

| Tensor group in the packed file | Encoding | Tensor count |
| --- | --- | ---: |
| Tied embedding/output matrix and large projections | H128 IQ4_NL, G32 | 67 |
| Recurrent B/A gates and linear-attention output projections | Identity Q8_0, G32 | 36 |
| Full-attention QKV and output projections | Identity Q8_0, G32 | 12 |
| Small tensors | FP32 | 133 |

BF16 teacher activations from 256 documents of 512 tokens each supply the
diagonal importance and 128-channel second moments for fitting. The 131,072
tokens come from 96 prose, 80 dialog, 48 code and 32 documentation samples.
The retained calibration snapshot identifies its token files by content.
Upstream dataset revisions were unavailable for this snapshot.

Body projections use blockwise error compensation with damping 0.03. For the
tied head, the packer inputs use the full block second moments rotated into the
seeded H128 basis. The head uses damping 0.003. The packer jointly refits the four
stored G32 scales in each Q4 block using the undamped reconstruction objective.
The selected artifact's SHA-256 is
`6553a4855f7344070e2a835cd30ff04212304e081c89658fe71b78e77164955a`.
[Calibration provenance](results/native-q4-2026-12-02/calibration.json)

## Reproduce the 0.8B checkpoint

Start with the BF16 source directory and the original Q35CAL1 and Q35COV1
fitting inputs identified in the provenance file. The release includes the
weights and checksums. Repacking requires a separate copy of the fitting
inputs. Use an unused output path for the prepared statistics and
the model. The Linux commands below require NumPy for preparation.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/prepare-native-q4-calibration.py \
  --importance cal-256/importance --covariance cal-256/covariance --output native-q4-stats

build/qwen35_cpu_pack --hf-model-dir models/qwen3.5-0.8b-bf16 --output model.q35h \
  --quantizer iq4nl --covariance-refinement scales --head-basis h128 \
  --q8-gates --q8-match linear_attn.out_proj,self_attn.o_proj,self_attn.qkv_proj \
  --importance-dir native-q4-stats/importance --covariance-dir native-q4-stats/covariance
sha256sum model.q35h
```

With only a source model and output path the converter builds unweighted
MSE16. The earlier calibrated 425 MB MSE16 checkpoint and its measurements
remain available in the
[original model revision](https://huggingface.co/danmoreng/Qwen3.5-0.8B-H128-Q4-G32-DOT4/tree/f6cb5cf04a9094670f9041578a3f4e44b94a1395)
and [calibration study](benchmarks/calibration.md).

## Other packing options

`--q8-gates` promotes the small recurrent B/A projections to Q8_0.
`--q8-head` uses identity-basis Q8_0 for the tied embedding/output matrix.
`--q8-match` selects extra packed tensor names by substring. Promoted Q8
tensors bypass Q4 fitting. The [qev decision study](benchmarks/decision-quality.md)
reports a separate fine-tune's measurements.

With covariance inputs, `--covariance-refinement scales-and-codes` adds a
coordinate sweep over the 4-bit codes following the scale refit. Both modes
support MSE16 and IQ4_NL. The default is `none`. The chosen mode appears in
the packer's `.quantization.json` sidecar.

`--head-g16` stores an FP16 scale per sixteen weights in the tied head and
requires MSE16. `--head-basis h128` rotates the tied matrix. Fitting files
for a rotated head must carry the matching basis and sign seed. Historical
head comparisons are available in the
[head experiment report](https://github.com/Danmoreng/qwen35-cpu/blob/3680efb33bf6975ce6722d64d20c641cb7490b06/docs/head-experiments-2026-09-06.md).

## Qwen3.5-2B

Qwen3.5-2B is the second native H128/Q4-G32-DOT4 model option. Use the
official 2B tokenizer and the model-specific calibrated MSE16 fit. The
validated `model.q35h` is 1,060,442,880 bytes with SHA-256
`1084c3a2751d3813a2aa686337f717e56291e6a1a79ff8be1b6d1665d22892a3`.
The following command serves the calibrated file once it has been placed in
the model directory alongside the tokenizer assets.

```sh
build/qwen35_cpu_server --model-dir models/qwen3.5-2b \
  --weights models/qwen3.5-2b/model.q35h --threads 6
```

The [Ryzen text panel](benchmarks/qwen35-text-panel.md) compares the two native
models on fixed German correction, Python edit and JSON extraction tasks.

The following Linux commands build an unweighted MSE16 baseline.

```sh
hf download Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --local-dir models/qwen3.5-2b
build/qwen35_cpu_pack --hf-model-dir models/qwen3.5-2b --output models/qwen3.5-2b/model-mse16.q35h
build/qwen35_cpu --model-dir models/qwen3.5-2b --weights models/qwen3.5-2b/model-mse16.q35h --prompt "Once upon a time" --max-new-tokens 32
```

Calibration uses a text-only BF16 GGUF converted from the same checkpoint.
Pass its path via `--teacher` to `scripts/collect-resident-calibration.py` and use
the 2B tokenizer when preparing the corpus. Fit importance and block covariance
from these captures and supply both directories to the packer. The optional
CUDA collector runs offline. The native inference executable uses the CPU.

For a Pascal GPU with compute capability 6.1, the following example uses
CUDA 12.4, GCC 13 and the pinned llama.cpp checkout under `.cache/llama.cpp`.
Set the cuBLAS compute type to FP32 so that the collector can multiply the
original BF16 weights on this device. Use a Python environment with the
llama.cpp converter dependencies, Transformers, PyArrow, fsspec HTTP support,
NumPy and threadpoolctl. The capture cleanup script requires PowerShell 7.

```sh
cmake -S tools/llama-calibration-cuda -B build-llama-calibration-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_C_COMPILER=gcc-13 \
  -DGGML_CUDA_FA=OFF -DGGML_CUDA_NCCL=OFF -DLLAMA_SOURCE_DIR="$PWD/.cache/llama.cpp"
cmake --build build-llama-calibration-cuda --target llama-calibration-resident-cuda
teacher=models/llama-comparison/Qwen3.5-2B-BF16.gguf
mkdir -p models/llama-comparison
python .cache/llama.cpp/convert_hf_to_gguf.py models/qwen3.5-2b --outtype bf16 --outfile "$teacher"
work=benchmarks/2b-onboarding
python scripts/prepare-diverse-calibration.py --large --model-dir models/qwen3.5-2b --out "$work/corpus"
python scripts/audit-calibration-corpus.py "$work/corpus"
GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 python scripts/collect-resident-calibration.py \
  --teacher "$teacher" --backend cuda --threads 6 --corpus "$work/corpus" --out "$work/collection" --block-covariance
python scripts/fit-dot4-quant.py "$work/collection/full" --out "$work/importance"
python scripts/fit-block-covariance.py "$work/collection/covariance-full" --out "$work/covariance"
build/qwen35_cpu_pack --hf-model-dir models/qwen3.5-2b --output models/qwen3.5-2b/model.q35h \
  --importance-dir "$work/importance" --covariance-dir "$work/covariance"
```

The 2B pilot, final held-out quality and native CPU timings are in the
[2B measurement report](benchmarks/qwen35-2b-i7.md).

The CPU reference collector builds from `tools/llama-comparison` as target
`llama-calibration-resident-cpu` and accepts the same jobs file. The collection
wrapper selects it with `--backend cpu`. Use separate output directories for
each run.

## Qwen3.5-4B

The official 4B checkpoint has 32 text layers. Its 24 DeltaNet layers each
have 16 query/key heads and 32 value heads, with two independently gated value
states sharing each query/key head. Its eight full-attention layers each have
16 query heads and four key/value heads.

Pack the official Hugging Face snapshot with the native CPU packer. The
validated 4B recipe uses unweighted MSE16. The artifact contains the text model
with tied embeddings. Vision tensors and the optional MTP head are excluded.

```sh
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir models/qwen3.5-4b
build/qwen35_cpu_pack --hf-model-dir models/qwen3.5-4b --output models/qwen3.5-4b/model-mse16.q35h
build/qwen35_cpu_server --model-dir models/qwen3.5-4b \
  --weights models/qwen3.5-4b/model-mse16.q35h --threads 6
```

Keep the matching configuration and tokenizer assets alongside the packed
checkpoint. The server exposes it as `Qwen3.5-4B-H128-Q4-G32-DOT4`.
The validated artifact is 2,369,080,576 bytes with SHA-256
`7db1dd7be2e74444465f833d6b639d895ff09e0b8226fb06eb925a5729a85eae`.
See the [Ryzen 4B report](benchmarks/qwen35-4b-ryzen.md) for memory,
throughput and BF16 fidelity.

### Optional 4B MTP weights

The packer can export the 15 trained MTP tensors into a separate native
sidecar. Use the same official 4B snapshot and select `bf16`, `q8` or
`h128`. The three variants use BF16 matrices, identity-basis Q8_0 matrices,
or unweighted MSE16 H128/Q4-G32-DOT4 matrices, respectively. Normalization
weights use F32 storage and all variants share the base checkpoint's tied
embedding and vocabulary projection.

```sh
model=models/qwen3.5-4b
for precision in bf16 q8 h128; do
  build/qwen35_cpu_pack --hf-model-dir "$model" --mtp-only "$precision" \
    --output "$model/mtp-$precision.q35h"
done

build/qwen35_cpu --model-dir "$model" --weights "$model/model-mse16.q35h" \
  --mtp-weights "$model/mtp-h128.q35h" --draft mtp --mtp-depth 1 \
  --prompt "Once upon a time" --threads 6 --max-new-tokens 128
```

See the [4B MTP study](benchmarks/qwen35-4b-mtp.md) for measured throughput,
acceptance and the precision comparison.
