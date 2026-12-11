# Qev 0.8B Native Q4 on CPU

[466 MB Qev Native Q4](https://huggingface.co/danmoreng/qev-0.8b-Native-Q4)
and [425 MB Qev Q4](https://huggingface.co/danmoreng/qev-0.8b-H128-Q4-G32-DOT4)
share the same API, tokenizer, 255 option IDs and answer temperatures.
[Download either version](../server.md#qev-decision-api) into its own model directory.
The new checkpoint adds 41,191,872 bytes (9.7%) to the weights.

On this machine Native Q4 served 28% more decisions per second and routed
eight additional German tickets correctly. English tickets and the
probability scores on German tool routing slightly favored the smaller model.
Retain the smaller model as a baseline for applications that must decline
unsupported calls.

## Decision quality

### Paired local checks

Both checkpoints ran through the same HTTP server on the same inputs.
The accuracy columns count correct choices. Wins and losses count changes
from wrong to correct and from correct to wrong respectively.

| Task | Qev Native Q4 | Qev Q4 | Wins | Losses | Native Q4 Brier | Q4 Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| German tickets | 40/50 | 32/50 | 8 | 0 | 0.3435 | 0.4080 |
| English tickets | 14/16 | 15/16 | 0 | 1 | 0.1536 | 0.1455 |
| German tool routing | 30/64 | 30/64 | 5 | 5 | 0.6887 | 0.6807 |

The German tool-routing models disagree on 14 of 64 decisions, including
four cases where both choices were wrong. These small, previously inspected
panels are diagnostics. Recheck routing and confidence thresholds on your
own distribution.

### Incomplete When2Call diagnostic

The long evaluation was stopped early. All 246 completed
[NVIDIA When2Call MCQ](https://huggingface.co/datasets/nvidia/When2Call/tree/0582f7749df63a96fdc3070932e83e72396ace53)
cases had the same target, `cannot_answer`. Native Q4 identified 37/246
and selected a tool in 167 cases. The
[archived native Q4 results](../results/when2call-2026-11-10/predictions.csv)
for these IDs identified 51/246 and selected a tool in 148 cases.
The [Qev adaptation](when2call.md) uses the original option-order seed,
four-decimal probabilities and a lexical tie break. These inputs were
determined by completion order across five workers, with no sampling across
classes. This is a warning about abstention. It cannot estimate overall
When2Call performance. There is no full Jev Skills or When2Call result for
this checkpoint.

## Serial HTTP performance

The local checks used 130 distinct decisions (22,287 prompt tokens),
one request at a time, no prefix cache and no text generation. Both models
used the same [native server revision](https://github.com/Danmoreng/qwen35-cpu/commit/8f60486a67f988772275ca6433f3f67a47c34adc)
on Windows, Ryzen 9 9955HX3D, eight threads, affinity mask `0x5555`,
selected logits and a 128-token prefill chunk. The sequential benchmark
harness alternated case order. Each model had one warmup and three measured
runs. Latencies are medians of the three per-run percentiles.

| Checkpoint | Decisions/s | Measured range | Median request | P95 request |
| --- | ---: | ---: | ---: | ---: |
| Qev Native Q4 | 3.01 | 2.99–3.21 | 334 ms | 423 ms |
| Qev Q4 | 2.35 | 2.10–2.56 | 448 ms | 525 ms |

The median serial rate rose by 28.0% on this machine. The change combines a
different codebook, a rotated head, different calibration and selective Q8.
This comparison does not isolate a cause or measure multi-client capacity.

## Calibration and artifact checks

The [calibration record](../results/qev-native-q4-2026-12-12/calibration.json)
pins the original Qev BF16 safetensors, training sources, license annotations,
runtime assets, flags and sidecars. The input mix starts with the
[original 1,024 requests](decision-quality.md) and appends 256 synthetic
decisions. They include 64 German hotel questions, 32 capacity checks,
32 course-count scores and 64 tool-routing requests in each of German
and English. No evaluation labels entered the fit. There were no exact
prompt matches, normalized state matches or shared 16-word state sequences
with the local panel or the prepared Jev Skills and When2Call inputs. This
check cannot establish what the upstream model saw during training.

The offline PyTorch teacher used Qev's BF16 text weights expanded to FP32,
TF32 disabled, FP64 second moments, right padding and independent causal
sequences. The first two inputs were cross-checked against Transformers
on CPU. Both winners agreed. The maximum absolute difference across 510
option logits was below 0.000013. The 283,406 input tokens provided
192,508 sampled body positions (up to 256 per request) and 1,280 final
answer positions for the tied head. H128 uses signed blocks of 128 channels.
The fitting step rotates the full head moments and refines group scales
with damping 0.03 in the body and 0.003 in the head.

The packer verified all 248 tensor checksums. The resulting 466,156,736-byte
file contains 466,124,032 tensor bytes. It stores 67 IQ4_NL matrices in
H128/Q4-G32-DOT4, 48 Q8 matrices and 133 FP32 auxiliary tensors. The Q8
set comprises 18 fused B/A gates, 18 linear attention output projections,
six fused QKV projections and six attention output projections. All 67
IQ4_NL tensors differ from a control packed with Qwen activation statistics.
The Q8 and FP32 tensors match that control byte for byte.

## Reproduction and evidence

To reproduce the input mix, use the [original preparation steps](decision-quality.md)
with `--native-q4` added to `scripts/prepare-qev-calibration.py`.
The original Linux reference collector can consume these requests with
`--snapshots 1280`. It uses a different teacher implementation. Numerical
differences can change the packed bytes. Given the Qev importance tables
and block moments with an identity head, run

```sh
python scripts/prepare-native-q4-calibration.py --importance "$MOMENTS/importance" \
  --covariance "$MOMENTS/covariance" --output "$FIT"
build/qwen35_cpu_pack --hf-model-dir "$QEV_BF16" --output "$ARTIFACT" \
  --quantizer iq4nl --covariance-refinement scales --head-basis h128 --q8-gates \
  --q8-match linear_attn.out_proj,self_attn.o_proj,self_attn.qkv_proj \
  --importance-dir "$FIT/importance" --covariance-dir "$FIT/covariance"
```

The [HTTP evidence](../results/qev-native-q4-2026-12-12/http.json) includes
per-run measurements, commands and hashes. The
[quality evidence](../results/qev-native-q4-2026-12-12/quality.json) records
the paired scores, input hashes and incomplete diagnostic. Native quality runs use a fresh
state per question and the 255 selected logits. The direct evaluator and the
eight-thread HTTP server agreed on all 130 choices and rounded probability
vectors. Selected and full-vocabulary HTTP readouts also agreed on the
38 server fixtures and 16 concurrent checks. No quality-run timing enters
the performance table.
