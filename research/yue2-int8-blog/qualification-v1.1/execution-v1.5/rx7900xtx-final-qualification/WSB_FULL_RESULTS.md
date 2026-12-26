# WSB_FULL_RESULTS — WildSongBench v1.5 snapshot (4 of 5 metrics; Q3O missing)

**Campaign:** YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION · **Snapshot:** 2026-12-26T23:25Z (F02 addendum; quality unchanged) · **Evidence root:** E (`execution-v1.5/rx7900xtx-final-qualification/`).
**Data source:** inherited v1.4 B0 ledger, independently recomputed in v1.5 (`INDEPENDENT_RECOMPUTE.json`). This is a **descriptive** single-campaign result; no BF16 arm, no significance/non-inferiority test.

## 0. Snapshot in one block (do not mix with old v1.4-v1.3 snapshots)

| count | value | gate |
|---|---:|---|
| candidates generated (B) | 384 / 384 | PASS (inherited v1.4 ledger) |
| ASR repeats | 1536 / 1536 | complete (all `transformers-rocm-fallback`) |
| candidate metric values | **1536 / 1920** | `WSB_1920_PASS` = **FAIL** |
| selected prompts | 192 / 192 | complete (four-metric selection) |
| selected metric values | **768 / 960** | `SELECTED_960_PASS` = **FAIL** |
| Q3O values | **0 / 384 — PENDING** | `Q3O_FULL_PASS` = **BLOCKED** |

The missing 384 values are exactly the Q3O column. They are **null, not zero**; no zero fill, no substitute model, no W7900D score borrowed. See `Q3O_COVERAGE.json` and `Q3O_CAPACITY_RCA.md`.

## 1. All-384 candidate results (n = 384: 192 prompts × 2 candidates)

| metric | value / aggregate | n | note |
|---|---:|---:|---|
| PER (micro) | **37.616932%** | 384 | 100 × Σ edits / Σ reference phonemes = 116,696 / 310,222 |
| SongBench (mean) | **6.709830** | 384 | arithmetic mean |
| MuQ-MuLan (mean) | **0.501164** | 384 | arithmetic mean |
| AllMusicCaps (mean) | **0.405755** | 384 | arithmetic mean |
| Q3O | **PENDING** | 0 / 384 | missing, not zero |

All-384 micro PER is inflated by retained ASR truncation loops (max B_p088_c1 2838.1%). It is a completeness number, **not** a quality estimate. [V15-WSB-03, V15-WSB-10]

## 2. Selected-192 results (four-metric selection; Q3O missing)

Selection: per candidate `min(PER, edits, |hyp−ref|, repeat_index)`; per prompt `min(PER, edits, |hyp−ref|, candidate_index)`; the winner carries all five metrics. With Q3O absent this is a **four-metric selection only** and the selected-192 set is not a five-metric WSB selection. [V15-WSB-07]

| metric | value / aggregate | n | note |
|---|---:|---:|---|
| PER (micro) | **17.406889%** | 192 | 27,000 / 155,111 |
| SongBench (mean) | **6.716364** | 192 | arithmetic mean |
| MuQ-MuLan (mean) | **0.504464** | 192 | arithmetic mean |
| AllMusicCaps (mean) | **0.410076** | 192 | arithmetic mean |
| Q3O | **PENDING** | 0 / 192 | missing, not zero |

These are descriptive aggregates for this 192-prompt test set. They are **not** a population estimate, not a claim of non-inferiority to BF16, and not a five-metric selection. No significance test was run.

## 3. Language strata (descriptive; not an equivalence claim)

| scope | language | n | micro PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---|---:|---:|---:|---:|---:|---:|
| all 384 | zh | 188 | 22.4934% | 6.772019 | 0.515401 | 0.396300 | PENDING |
| all 384 | en | 196 | 50.9373% | 6.650179 | 0.487507 | 0.414823 | PENDING |
| selected 192 | zh | 94 | 17.0707% | 6.765433 | 0.518182 | 0.401280 | PENDING |
| selected 192 | en | 98 | 17.7030% | 6.669298 | 0.491305 | 0.418512 | PENDING |

Counts: all-384 sum edits/ref — zh 32,678 / 145,278; en 84,018 / 164,944. selected — zh 12,400 / 72,639; en 14,600 / 82,472. [V15-WSB-05]

## 4. Bootstrap 95% CI (prompt unit, language-stratified, 20,000 resamples, seed 74074)

Method: resample prompts with replacement **within language strata** (zh/en); recompute the statistic; two-sided 95% percentile interval; `n_boot=20000`, `seed=74074`. For micro PER the resampled statistic is Σ edits / Σ reference phonemes over the resampled prompts; for the other metrics it is the mean. Unit = prompt (both candidates of a prompt move together); all-384 and selected-192 are computed separately. These intervals describe this dataset; they are not a significance test or a population claim. Script: `scripts/v15_independent_recompute.py` → `WSB_BOOTSTRAP_CI.csv` / `bootstrap_rows.json`.

| scope | statistic | estimate | CI low | CI high |
|---|---|---:|---:|---:|
| all_384 | micro_PER_pct | 37.616932 | 23.666126 | 56.184803 |
| all_384 | mean_SongBench | 6.709830 | 6.663082 | 6.753326 |
| all_384 | mean_MuQ-MuLan | 0.501164 | 0.487813 | 0.514299 |
| all_384 | mean_AllMusicCaps | 0.405755 | 0.385694 | 0.426166 |
| selected_192 | micro_PER_pct | 17.406889 | 15.071965 | 20.030327 |
| selected_192 | mean_SongBench | 6.716364 | 6.665590 | 6.764781 |
| selected_192 | mean_MuQ-MuLan | 0.504464 | 0.489988 | 0.518847 |
| selected_192 | mean_AllMusicCaps | 0.410076 | 0.388918 | 0.431169 |

[V15-WSB-06] `WSB_BOOTSTRAP_CI.csv` is the machine-readable source; `bootstrap_rows.json` has the same rows.

## 5. Truncation, empty and outlier diagnostics (v1.4 D ledger, retained unfiltered)

### 5.1 ASR truncation and empty transcripts

| diagnostic | count |
|---|---:|
| ASR repeats total | 1536 |
| repeats finish=stop | 1456 |
| repeats finish=length (4096-token cap, truncated) | **80** |
| repeats empty (hyp_phonemes=0) | **36** |
| candidates with 4/4 truncated repeats | **20** |
| candidates with any empty repeat | **9** |
| candidates with PER > 100% | 5 |
| selected candidates with 4/4 truncated repeats | **5** |
| selected all-4-truncated slots | B_p012_c0, B_p090_c1, B_p103_c1, B_p105_c1, B_p173_c0 |
| truncated repeats by detected language | zh 32, en 48 |

**All-4-truncated (20):** B_p012_c0, B_p012_c1, B_p021_c1, B_p042_c0, B_p045_c0, B_p053_c0, B_p056_c1, B_p066_c0, B_p088_c1, B_p090_c0, B_p090_c1, B_p101_c1, B_p103_c1, B_p105_c0, B_p105_c1, B_p124_c0, B_p151_c1, B_p164_c0, B_p173_c0, B_p187_c1.

**Empty-transcript slots (9):** B_p085_c1, B_p103_c0, B_p118_c0, B_p118_c1, B_p120_c0, B_p120_c1, B_p125_c1, B_p133_c1, B_p188_c1.

These are observations, not technical bad rows; they were not deleted. The 4096-token cap is a model/audio loop anomaly; truncation is not the explanation for the 31 cross-platform PER differences (only 1 of those 31 slots is truncated, and it is 4/4-truncated in both runs). [V15-WSB-09; `ASR_DIFFERENCE_RCA.md` §5]

Highest retained PER values (PER > 100%): B_p088_c1 2838.1% (hyp 13,046), B_p124_c0 1983.9% (20,460), B_p090_c0 742.4% (7,425), B_p105_c0 635.5% (9,477), B_p171_c0 154.2%. Lowest: B_p186_c1 0.209%, B_p060_c0 0.566%, B_p159_c1 0.833%. See `WSB_STATISTICS.json::diagnostics` for top/bottom 10.

### 5.2 Generation-side caps (audit finding; not in the old WSB summary)

| diagnostic | count |
|---|---:|
| candidates with ABC stop_reason=cap | 8 / 384 |
| candidates with semantic stop_reason=cap | 6 / 384 |
| candidates with at least one cap | **10 / 384** |
| candidates with both ABC and semantic cap | 4 |
| ABC natural EOS | 376 / 384 |
| semantic natural EOS | 378 / 384 |
| generation-capped candidates | B_p090_c0, B_p110_c1, B_p112_c1, B_p113_c0, B_p113_c1, B_p118_c0, B_p139_c0, B_p164_c0, B_p164_c1, B_p171_c0 |
| generation-capped candidates that were selected | 3: B_p118_c0, B_p113_c0, B_p164_c1 |

Correction: the v1.4 statement that all 384 ended EOS/EOS is not correct. Ten candidates hit at least one generation cap and remain in the ledger; 3 are selected. [V15-GEN-02]

## 6. Winner changes

| comparison | count |
|---|---:|
| prompts whose winner changed between v1.3 (H) and v1.4 (D) | **56 / 192** |
| prompts whose two candidates have all-three audio hashes identical | 57 |
| winner flips among those 57 | **2** |

The two same-audio flips: p075 — D winner c1 → H winner c0 (c1 PER 30.406 → 36.435; c0 35.911 both); p114 — D winner c0 → H winner c1 (c0 11.777 → 20.799; c1 19.559 both). The other 54 flips involve prompts with 161 audio-different slots. Source: `winner_changes.csv`, `analysis/f06/winner_flips.csv`; the cause is the evaluator-config difference described in `ASR_DIFFERENCE_RCA.md` §4, not audio. [V15-WSB-08]

## 7. Identity, integrity and recompute checks

- `INDEPENDENT_RECOMPUTE.json` verdict: `PASS_4_OF_5_NO_Q3O`, errors = 0. It checks: 384 unique slots, 192 prompt pairs, 192 c0 / 192 c1, 384 unique generation rows, 384 PER + 384 SongBench + 384 MuQ-MuLan + 384 AllMusicCaps rows, 0 Q3O rows, 1536 ASR repeats on 384 slots, 192 selected rows; hashes in `inputs`; no raw-ledger mismatch.
- Input file hashes (v1.4 D): candidate_scores_B `70aa3788…`, selected_192_B `aa38276f…`, asr_repeats_B `6464c6fb…`, metric_results_B `e1e5f3b3…`, generation_runs_B `5d2bfb54…`.
- Selection recomputed from raw 4-ASR repeats and 2 candidates per prompt; the selected table is byte-identical to v1.4 (`selected_192_B.csv`).
- Recompute script: `scripts/v15_independent_recompute.py --root <v1.4 dir> --outdir <out> --allow-partial --boot 20000 --seed 74074 --tag v15` (see `REPRODUCE.md`).

## 8. What is not in this table and must not be inferred

- No Q3O score (0/384) and no five-metric selection (960/960 not achieved).
- No statistical significance, superiority or non-inferiority claim; no BF16 comparison (no new BF16 arm).
- No human listening result; no new audio in v1.5.
- No claim that these numbers generalize to other prompts, GPUs or sampling settings.
- No claim that the all-384 micro PER is a quality measure.

*For claim IDs and status, see `BLOG_CLAIMS.md`. For gate verdicts, see `FINAL_ACCEPTANCE.json`.*
