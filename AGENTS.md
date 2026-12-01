# Contributor instructions

- Develop and validate locally in focused commits. Wait until the agreed scope
  is complete and the user asks for the combined push, then push directly to
  `main`. Open pull requests only on explicit request. After pushing, let CI
  run and require successful checks before publishing a release.
- Keep code, documentation and commit messages in English.
- Keep README benchmarks focused on the current product: one performance table
  comparing the native engine, llama.cpp and ik_llama.cpp, followed by quantization
  quality. Put historical measurements and optimization narratives in docs.
  Use readable quant names rather than CLI flags in table labels (for example,
  `Q4_0` instead of `Q4_0 --pure`; distinguish the vendor variant as `Unsloth Q4_0`).
- Keep the Hugging Face model card focused on the current format, calibration,
  usage, performance and quality; synchronize its benchmark tables with README.
- Sort the combined speed/size/quality table by B1 decode descending; sort the
  quality table by tensor size descending, then PPL and KL ascending. Identify
  the scoring backend when a quality value comes from a different engine.
- Name the standard quantization `H128/Q4-G32-DOT4` in product documentation;
  describe calibration separately rather than using experiment IDs such as `B+C 256`.
- Scope: CPU text inference for Qwen3.5-0.8B, Qwen3.5-2B and Qwen3.5-4B with H128/Q4-G32-DOT4 artifacts. Native pure Q4_0 and experimental Q4_K_M GGUF execution target 0.8B.
- Do not add GPU backends, generic model support, weights or build outputs.
- Keep ISA-specific instructions in isolated translation units with runtime dispatch.
- Run performance measurements sequentially through `scripts/benchmark-inference-seq.ps1`.
- Use three measured runs and one warmup by default. Preserve raw profiles, command lines,
  binary/checkpoint hashes, CPU affinity and upstream revisions for published comparisons.
- Do not equate quantization labels with quality, or compare batched throughput with
  a single-request baseline. Report quality and speed separately.
- Keep `docs/README.md` as the documentation entry point. Put current usage in
  guides and retained measurement reports in `docs/benchmarks/`. Superseded
  studies belong in Git history with immutable links from `docs/history.md`.
- Keep raw runs, logs and source snapshots under ignored `benchmarks/`; retain
  compact evidence for published claims in `docs/results/`. Do not bundle that
  evidence in runtime releases. Update links and packaging paths when moving docs.
- Keep regression tests for supported code paths, even when the feature began as
  an experiment. Document optional model/browser prerequisites in `docs/validation.md`.
