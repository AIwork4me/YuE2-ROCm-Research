# RC7.5 Evaluator Contract (frozen, ROCm scope)

1. Bundle: official WildSongBench evaluator release 2026.09.09.2
   (tarball SHA-256 `bd550b36…d1fc4fd`), pristine release.json `8efe900a…`,
   audited ROCm patch set (0006/0007/0009, 0010, 0011) with recorded hashes.
2. Dataset: m-a-p/WildSongBench @ `e361b85a8d7365d3079fa9647641a87ce3c8c5b5`.
3. Five metric identities are pinned in `RC75_EVALUATOR_FROZEN.json`.
4. Production PER engine: vLLM 0.19.1+rocm724 native Qwen3-ASR-1.7B,
   greedy, 4 repeats, official chunking/parse/scorer. Transformers batch1/8 is
   an explicitly labelled comparison arm only.
5. Selection: best-of-2 per prompt: minimum (PER, edits,
   |hypothesis−reference phonemes|, candidate_index). PER aggregation is
   micro over reference phonemes; other metrics are means over selected songs.
6. If the PER backend or scorer changes, the entire candidate set must be
   re-scored, the selected set recomputed, and every affected metric
   recomputed. Results from different evaluator identities or selected sets
   must never be mixed.
7. Capped/empty transcripts are retained and counted. No sample exclusion,
   prompt injection, audio splitting outside official chunking, or manual
   correction is permitted.
8. Declared limitations: vLLM 0.19.1 ≠ official 0.14.0; no CUDA reference;
   Q3O ROCm judge is an adapted engine; Q3O corrected full-192 not executed.
