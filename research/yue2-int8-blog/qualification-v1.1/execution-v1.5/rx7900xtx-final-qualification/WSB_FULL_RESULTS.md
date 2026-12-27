# WSB_FULL_RESULTS — WildSongBench v1.5 snapshot (native-vLLM PER; 4 of 5 metrics; Q3O CANCELLED_BY_USER)

**Campaign:** YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION · **Snapshot:** 2026-12-27T03:00Z · **Evidence root:** E (`execution-v1.5/rx7900xtx-final-qualification/`).
**Final v1.5 PER backend:** native ROCm vLLM 0.36.0+rocm101 (`native-vllm-rocm101-0.36.0`) on the RX 7900 XTX — 1536/1536 native ASR repeats, 0 errors. The inherited v1.4 `transformers-rocm-fallback` dataset (all-384 micro PER 37.616932%, selected-192 17.406889%) is preserved at `v14_fallback_inherited/` and is **reference only**, not the v1.5 final dataset.
**Data source:** native PER built from `asr_repeats_native_B.jsonl`; non-PER metrics inherited from v1.4; selection recomputed with native PER. Independent CPU recompute: `INDEPENDENT_RECOMPUTE.json` → `PASS_4_OF_5_NO_Q3O`, n_errors 0. This is descriptive; no BF16 arm, no significance/non-inferiority test.

## 0. Snapshot in one block (do not mix old/fallback numbers into the final tables)

| count | value | gate |
|---|---:|---|
| candidates generated (B) | 384 / 384 | PASS (inherited v1.4 B0 ledger) |
| ASR repeats | **1536 / 1536 native** (`native-vllm-rocm101-0.36.0`) | NATIVE_PER_PASS = **PASS** (vLLM 0.36.0, version deviation) |
| candidate metric values | **1536 / 1920** | `WSB_1920_PASS` = **FAIL** |
| selected prompts | 192 / 192 | complete — recomputed with native PER (four-metric selection) |
| selected metric values | **768 / 960** | `SELECTED_960_PASS` = **FAIL** |
| Q3O values | **0 / 384 — CANCELLED_BY_USER** | `Q3O_FULL_PASS` = **CANCELLED_BY_USER** (user decision, insufficient VRAM; evidence archived; no zero-fill; no further Q3O work) |

The missing 384 values are exactly the Q3O column (null, not zero; no zero fill, no substitute model, no W7900D Q3O). On 2026-12-27 the user cancelled all Q3O-related work because of insufficient VRAM (CANCELLED_BY_USER; evidence archived; no further Q3O work). `WSB_1920_PASS` and `SELECTED_960_PASS` remain **FAIL**. Selection is a four-metric selection because Q3O is missing.

**Non-WSB gate note (F03 VAE, 2026-12-27T03:00Z):** numeric thresholds PASS but `VAE_NUMERICS_PASS` = **FAIL** (strict: supplementary fixed-evaluator paired validation executed; no-winner-flip clause not cleanly satisfied — 1/7 prompts winner flip p105 c1→c0); `VAE_PERFORMANCE_MEASURED` = **PASS** (14.83× steady-state). See `VAE_QUALIFICATION.md` §2.1 and `BLOG_CLAIMS.md` V15-VAE-01..05. This WSB coverage table is unaffected.

**Protocol change vs v1.4:** the PER metric is now produced by the native ROCm vLLM path (vLLM 0.36.0+rocm101, not the specified 0.19.1; sequential max_num_seqs=1; `kv_cache_memory_bytes=2.5e9`; sdk prompt; greedy; max_tokens 4096). Native transcripts are **not** transcript-identical to the v1.4 fallback transcripts (text exact 4/384, per exact 7/384; native better 360, worse 17, equal 7). Treat this as a new independent PER protocol, not an apples-to-apples quality gain.

## 1. All-384 candidate results (n = 384: 192 prompts × 2 candidates) — native vLLM PER

| metric | value / aggregate | n | note |
|---|---:|---:|---|
| PER (micro) | **17.755349%** | 384 | 100 × Σ edits / Σ reference phonemes = 55,081 / 310,222 |
| SongBench (mean) | **6.709830** | 384 | arithmetic mean (unchanged from v1.4) |
| MuQ-MuLan (mean) | **0.501164** | 384 | arithmetic mean (unchanged) |
| AllMusicCaps (mean) | **0.405755** | 384 | arithmetic mean (unchanged) |
| Q3O | **CANCELLED_BY_USER** | 0 / 384 | missing, not zero; user decision, insufficient VRAM |

All-384 micro PER includes retained ASR truncation loops (native: 8 all-4-truncated slots, max B_p135_c0 1339.6%); it is a completeness number, **not** a quality estimate. [V15-NATIVE-02]

## 2. Selected-192 results (native-PER selection; four metrics; Q3O missing)

Selection (unchanged rule): per candidate `min(PER, edits, |hyp−ref|, repeat_index)`; per prompt `min(PER, edits, |hyp−ref|, candidate_index)`; the winner carries all five metrics. Selection was **recomputed with native PER**; 55/192 prompts change winner relative to the v1.4 fallback selection (79/192 relative to v1.3). With Q3O absent this remains a **four-metric selection**.

| metric | value / aggregate | n | note |
|---|---:|---:|---|
| PER (micro) | **8.410751%** | 192 | 13,046 / 155,111 |
| SongBench (mean) | **6.720979** | 192 | arithmetic mean |
| MuQ-MuLan (mean) | **0.503760** | 192 | arithmetic mean |
| AllMusicCaps (mean) | **0.409897** | 192 | arithmetic mean |
| Q3O | **CANCELLED_BY_USER** | 0 / 192 | missing, not zero; user decision, insufficient VRAM |

These are descriptive aggregates for this 192-prompt test set; not a population estimate, not a non-inferiority claim, not a five-metric selection, and not a BF16 comparison. [V15-WSB-04]

**Retained reference (v1.4 fallback PER, not final):** all-384 micro PER 37.616932% (116,696 / 310,222); selected-192 micro PER 17.406889% (27,000 / 155,111), SongBench 6.716364, MuQ-MuLan 0.504464, AllMusicCaps 0.410076. Files: `v14_fallback_inherited/`.

## 3. Language strata (native PER; descriptive)

| scope | language | n | micro PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---|---:|---:|---:|---:|---:|---:|
| all 384 | zh | 188 | 13.079751% | 6.772019 | 0.515401 | 0.396300 | CANCELLED_BY_USER |
| all 384 | en | 196 | 21.873484% | 6.650179 | 0.487507 | 0.414823 | CANCELLED_BY_USER |
| selected 192 | zh | 94 | 9.079145% | 6.774778 | 0.517401 | 0.399742 | CANCELLED_BY_USER |
| selected 192 | en | 98 | 7.822049% | 6.669376 | 0.490677 | 0.419638 | CANCELLED_BY_USER |

Counts (sum edits / sum ref phonemes): all-384 zh 19,002 / 145,278; en 36,079 / 164,944. selected zh 6,595 / 72,639; en 6,451 / 82,472. Non-PER means are unchanged from the v1.4 ledger; only the PER column changed. [V15-WSB-05]

## 4. Bootstrap 95% CI (prompt unit, language-stratified, 20,000 resamples, seed 74074) — native PER

Method: resample prompts with replacement within language strata (zh/en), recompute the statistic, two-sided 95% percentile interval; `n_boot=20000`, `seed=74074`; unit = prompt (both candidates move together); all-384 and selected-192 separately. Script: `scripts/v15_independent_recompute.py` → `WSB_BOOTSTRAP_CI.csv` / `bootstrap_rows.json`. Descriptive only.

| scope | statistic | estimate | CI low | CI high |
|---|---|---:|---:|---:|
| all_384 | micro_PER_pct | 17.755349 | 11.550348 | 26.787221 |
| all_384 | mean_SongBench | 6.709830 | 6.663082 | 6.753326 |
| all_384 | mean_MuQ-MuLan | 0.501164 | 0.487813 | 0.514299 |
| all_384 | mean_AllMusicCaps | 0.405755 | 0.385694 | 0.426166 |
| selected_192 | micro_PER_pct | 8.410751 | 6.906316 | 10.120847 |
| selected_192 | mean_SongBench | 6.720979 | 6.669672 | 6.769483 |
| selected_192 | mean_MuQ-MuLan | 0.503760 | 0.490327 | 0.517345 |
| selected_192 | mean_AllMusicCaps | 0.409897 | 0.388748 | 0.431144 |

[V15-WSB-06] `WSB_BOOTSTRAP_CI.csv` is the machine-readable source; fallback CI is in `v14_fallback_inherited/WSB_BOOTSTRAP_CI.csv`.

## 5. Truncation, empty and outlier diagnostics (native vLLM PER; retained unfiltered)

| diagnostic | native vLLM | v1.4 fallback (reference) |
|---|---:|---:|
| ASR repeats | 1536 | 1536 |
| finish=stop | 1504 | 1456 |
| finish=length (4096-token cap) | **32** | 80 |
| empty repeats | **16** | 36 |
| candidates all-4-truncated | **8** | 20 |
| candidates with any empty repeat | **4** | 9 |
| candidates with PER > 100% | **3** | 5 |
| selected candidates all-4-truncated | **2** | 5 |

**Native all-4-truncated (8):** B_p012_c0, B_p053_c0, B_p090_c0, B_p101_c0, B_p103_c0, B_p105_c1, B_p135_c0, B_p139_c1.

**Native empty slots (4):** B_p120_c0, B_p120_c1, B_p125_c1, B_p188_c1.

**Native selected all-4-truncated (2):** B_p103_c0, B_p139_c1.

Highest native retained PER values: B_p135_c0 1339.6% (truncated), B_p090_c0 1069.2% (truncated), B_p171_c0 148.9%, then B_p054_c0, B_p120_c0, B_p120_c1, B_p125_c1, B_p188_c1 at 100% (empty), B_p105_c1 98.8%, B_p101_c0 63.1%. Lowest: B_p131_c0 0%, B_p136_c1 0%, B_p129_c1 0.11%, B_p079_c0/c1 0.19%. See `WSB_STATISTICS.json::diagnostics` for the top/bottom 10. These are observations, not technical bad rows; nothing was deleted.

**Fallback retained diagnostics (reference only):** 20 all-4-truncated (80 repeats), 9 empty (36 repeats), 5 PER>100%; selected all-4-truncated: B_p012_c0, B_p090_c1, B_p103_c1, B_p105_c1, B_p173_c0.

**Generation-side caps are unchanged from v1.4** (they come from the shared generation ledger): 376/384 ABC EOS, 378/384 semantic EOS; 10 candidates hit at least one generation cap (8 ABC, 6 semantic, 4 both), 2 of them selected after the native-PER re-selection (B_p113_c1, B_p164_c1; 3 under the old fallback selection). "All 384 EOS/EOS" is false. [V15-GEN-02]

## 6. Winner changes

`winner_changes.csv` columns: `prompt_index, winner_v13_w7900d, winner_v14_fallback, winner_v15_native, flip_fallback_to_native, flip_v13_to_native, native_c0_per, native_c1_per, fallback_c0_per, fallback_c1_per`.

| comparison | count |
|---|---:|
| prompts whose winner changed fallback → native | **55 / 192** |
| prompts whose winner changed v1.3 → native | **79 / 192** |
| old v1.3 → v1.4 fallback winner changes | 56 / 192 (2 among the 57 both-candidate-audio-identical prompts) |
| both-candidate-audio-identical prompts (from the ASR cross-platform audit) | 57 |
| of those 57, winner changes fallback → native | 17 |

These are **PER-protocol** changes caused by the new native-vLLM PER (not audio changes); the audio ledger is unchanged (same 384). Do not present the 55 flips or the lower native PER as a quality gain. [V15-NATIVE-05, V15-WSB-08]

## 7. Native vLLM PER vs v1.4 transformers fallback — the comparison (not a quality claim)

| item | native vLLM 0.36.0+rocm101 | v1.4 fallback |
|---|---:|---:|
| all-384 micro PER | **17.755349%** (55,081 / 310,222) | 37.616932% (116,696 / 310,222) |
| all-384 macro mean PER | 18.909% | 38.068% |
| all-384 median PER | 6.378% | 16.498% |
| selected-192 micro PER | **8.410751%** | 17.406889% |
| native better / worse / equal (best repeat) | 360 / 17 / 7 | — |
| best transcript text exact | 4 / 384 | — |
| best hyp phoneme count equal | 27 / 384 | — |
| best PER exact | 7 / 384 | — |
| non-truncated 360 slots, micro PER | 10.94% | 19.61% |

**Not transcript-identical**; this is a backend/protocol change (native vLLM 0.36.0 vs transformers fallback, plus sdk prompt template, sequential max_num_seqs=1, kv cap, repeat-call audio preprocessing cache). The native PER is much better on these data, but it is a **new independent PER protocol**, not an evaluator-equivalence result. Biggest native-worse cases: B_p135_c0 (native truncated at 4096 → PER 13.396 vs fallback 0.0348), B_p090_c0 (10.692 vs 7.424, truncated); B_p054_c0 1.000 vs 0.577; B_p006_c1 0.512 vs 0.242; B_p101_c0 0.631 vs 0.473 (truncated). [V15-NATIVE-03]

## 8. Identity, integrity and recompute checks (after the 00:57Z metric-row fix)

- `INDEPENDENT_RECOMPUTE.json` verdict `PASS_4_OF_5_NO_Q3O`, n_errors 0. Checks: 384 unique candidate slots; 192 prompt pairs; 384 PER + 384 SongBench + 384 MuQ-MuLan + 384 AllMusicCaps rows; 0 Q3O rows; 1536 ASR repeats on 384 slots, all backend `native-vllm-rocm101-0.36.0`; 192 selected rows; candidate/slot counts match.
- Input hashes: candidate_scores_B `58b7a00c…`; selected_192_B `4a45a029…`; asr_repeats_B `51c00f91…`; metric_results_B `f466504b…`; generation_runs_B `5d2bfb54…` (unchanged).
- **Repair note:** an intermediate root `metric_results_B.jsonl` had 4 copies of each PER row (2688 rows, 1536 PER), making the independent recompute fail with 1153 duplicate-row errors. The lead fixed it: root is now 1536 rows (384 PER) with sha `f466504b…` (same as clean `native_v15/metric_results_B.jsonl`); recompute is `PASS_4_OF_5_NO_Q3O`, n_errors 0. My clean rerun is `analysis/f11/native_recompute_clean/`; its WSB_STATISTICS and CI are byte-identical to root. If you see `metric_rows=2688` or a FAIL recompute, you are looking at the pre-fix copy.
- ASR repeats: 384 slots × 4; all-4-identical 384/384; 1536 reference token checks 384/384 match; sum reference phonemes 310,222; 0 errors.
- Full per-slot comparison to fallback: `asr_native_per_candidates.csv` (384 rows) plus `NATIVE_PER_QUALIFICATION.json::equivalence` and `per_summary`.
- Recompute script: `scripts/v15_independent_recompute.py --root <native_v15> --outdir <out> --languages ../../execution-v1.4/.../targets_languages.json --slots ../../execution-v1.4/.../wsb_slots_B_384.csv --allow-partial --boot 20000 --seed 74074 --tag v15` (see `REPRODUCE.md`).

## 9. What is not in this table and must not be inferred

- No Q3O score (0/384; Q3O work CANCELLED_BY_USER for insufficient VRAM), no five-metric selection, 1536/1920 and 768/960 gates FAIL.
- No statistical significance, superiority or non-inferiority claim; no BF16 comparison; no human listening.
- No claim that the native-vs-fallback PER difference is a model-quality improvement (transcripts are not identical; new protocol).
- No claim that these numbers generalize to other prompts, GPUs, vLLM versions or sampling settings.
- No claim that all-384 micro PER is a quality measure.

*For claim IDs and status, see `BLOG_CLAIMS.md`. For gate verdicts, see `FINAL_ACCEPTANCE.json`. Fallback reference: `v14_fallback_inherited/`.*
