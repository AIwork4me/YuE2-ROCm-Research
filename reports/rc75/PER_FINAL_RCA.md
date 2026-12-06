# RC7.5 — PER Final RCA

1. **The RC7.4-Y "batch-8 32/32 truncation" is a receipt bug.** The wrapper
   used the padded batch tensor width and labelled every row as capped. On the
   same eight audio files, true non-EOS rows are 1/8 in both batch-1 and
   batch-8. Selected PER changes by only +0.46 pp; all-candidate micro is
   49.88% vs 49.62%, not a batch-specific collapse.
2. **Two real transformer-engine modes exist.** `wsb_101_r1` loops
   (`Hey yeah oh…`) to 4096; `wsb_120_r1` emits `language None<asr_text>` and
   stops at token 3 (empty). The loop is escaped by vLLM (full 2118-char
   transcript); the empty is genuine under both engines and matches RC5.1's
   2/384 both-engine residual.
3. **PER gap decomposition (pilot, same audio):** official same-prompt 14.32%
   → transformers 22.67% (engine +7.75 pp vs vLLM) → vLLM ROCm 14.92%
   (+0.60 pp vs official same-prompt). Prompt composition adds +5.88 pp before
   any model comparison.
4. **Full population:** transformers 17.7699% → vLLM 8.4488% on 384 identical
   audios; official 8.44%. Engine-family attribution is confirmed; the exact
   kernel arithmetic flipping the step-8 near-tie remains open.
5. **Selection impact:** the vLLM pilot changes prompt 022's winner; therefore
   the production contract must recompute PER and the selected set whenever
   the PER backend changes. No metric mixing was performed.
