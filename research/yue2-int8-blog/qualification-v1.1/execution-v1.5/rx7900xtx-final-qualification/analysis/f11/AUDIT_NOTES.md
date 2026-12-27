# F11 audit notes — numbers, claim-ID coverage and corrections (native-PER snapshot)

Snapshot: 2026-12-27T02:05Z (F10 complete; native-PER switch). Working notes for F11 (not a public claim page).
Scripts: `analysis/f11/recount_claims.py` → `analysis/f11/recount_claims.json` (reads only E ledgers).
Clean native recompute: `analysis/f11/native_recompute_clean/` (PASS_4_OF_5_NO_Q3O, n_errors 0).

## 1. Checks run after the native-PER switch

1. Validated all v1.5 JSON files used by the docs: parse OK.
2. Root dataset now native: `candidate_scores_B.csv 58b7a00c…`, `selected_192_B.csv 4a45a029…`,
   `asr_repeats_B.jsonl 51c00f91…`, `metric_results_B.jsonl f466504b…`, `generation_runs_B.jsonl 5d2bfb54…`
   (same generation ledger as v1.4). `asr_repeats_native_B.jsonl` == root `asr_repeats_B.jsonl` (sha 51c00f91…).
3. `INDEPENDENT_RECOMPUTE.json`: **PASS_4_OF_5_NO_Q3O, n_errors 0**, counts 384 / 1536 / 1536 / 192 / 0,
   metric_counts PER 384, SongBench 384, MuQ-MuLan 384, AllMusicCaps 384; asr_backends [native-vllm-rocm101-0.36.0].
   My clean rerun on native_v15 equals root WSB_STATISTICS.json and WSB_BOOTSTRAP_CI.csv byte-for-byte.
4. Duplicate-row incident: an intermediate root `metric_results_B.jsonl` had 4 copies of every PER row
   (2688 rows, PER 1536) → INDEPENDENT_RECOMPUTE FAIL n_errors 1153 ("duplicate metric row"). Lead fixed it:
   root now 1536 rows (384 PER), sha f466504b… == native_v15 clean file. Recompute PASS.
5. Checked every `V15-…` ID used in BLOG_EN/BLOG_ZH/TECHNICAL_BRIEF_EN/FINAL_REPORT_ZH exists in BLOG_CLAIMS.md.
6. Recomputed from raw rows: generation EOS/caps, peak memory, native ASR truncation/empty, winner flips.
7. 18 gate IDs match MISSION.md §14; FINAL_ACCEPTANCE gate_counts = 9 PASS / 4 FAIL / 1 BLOCKED / 3 PENDING / 1 PASS_WITH_SCOPE (sum 18).

## 2. Native-PER numbers (authoritative; supersede fallback for final v1.5)

- 1536/1536 native rows, 0 errors, all-4-identical 384/384.
- all-384: micro PER **17.755349%** (55,081/310,222); SB 6.709830; MuLan 0.501164; AMC 0.405755.
- selected-192 (native-PER four-metric selection): micro PER **8.410751%** (13,046/155,111);
  SB 6.720979; MuLan 0.503760; AMC 0.409897.
- strata: all zh 13.079751 (188), en 21.873484 (196); selected zh 9.079145 (94), en 7.822049 (98).
- CI: all PER [11.550348, 26.787221]; selected PER [6.906316, 10.120847]; equals WSB_BOOTSTRAP_CI.csv.
- native vs fallback: text exact 4/384; per exact 7/384; hyp phoneme counts equal 27/384;
  native better 360, worse 17, equal 7; 360 both-non-truncated → native 10.94% vs fallback 19.61%.
- native truncation: 8 all-4-truncated slots (32 repeats; B_p012_c0, B_p053_c0, B_p090_c0, B_p101_c0,
  B_p103_c0, B_p105_c1, B_p135_c0, B_p139_c1), 4 empty slots (16 repeats; B_p120_c0, B_p120_c1,
  B_p125_c1, B_p188_c1), 3 PER>100% (max B_p135_c0 1339.6%), selected all-4-truncated 2
  (B_p103_c0, B_p139_c1).
- fallback reference (v14_fallback_inherited/): all-384 37.616932%, selected-192 17.406889% / 6.716364 /
  0.504464 / 0.410076; 20 all-4-truncated, 9 empty, 5 PER>100%, 5 selected all-4-truncated.
- winner changes: 55/192 fallback→native; 79/192 v1.3→native; 17 of 57 both-audio-identical prompts
  fallback→native. Old v1.3→v1.4 fallback: 56/192, 2 same-audio (p075 c1→c0, p114 c0→c1).

## 3. Corrections to inherited text (still valid)

### 3.1 "All 384 ended EOS/EOS" is false
- ABC 376 EOS / 8 cap; semantic 378 EOS / 6 cap; union 10 capped (B_p090_c0, B_p110_c1, B_p112_c1,
  B_p113_c0, B_p113_c1, B_p118_c0, B_p139_c0, B_p164_c0, B_p164_c1, B_p171_c0); both: B_p090_c0,
  B_p112_c1, B_p113_c0, B_p164_c1.
- **Native re-selection: 2 capped candidates selected (B_p113_c1, B_p164_c1); under the old fallback
  selection it was 3 (B_p113_c0, B_p118_c0, B_p164_c1).** Docs updated (BLOG_CLAIMS V15-GEN-02 etc.).

### 3.2 Peak memory (all 384, torch max reserved)
- min 18958, median 23919, P95 (nearest-rank) 25686, max 26406 MiB; 157/384 > 24576 MiB;
  89/384 > 25000 MiB. Windows shared counters only for v1.4 sampled pairs; B_p187 c1 5.88 GiB shared;
  no pure-24GB claim. (V15-GEN-07)

### 3.3 Winner flips
- `winner_changes.csv` is new-schema: prompt_index, winner_v13_w7900d, winner_v14_fallback,
  winner_v15_native, flip_fallback_to_native, flip_v13_to_native, native/fallback per.
- counts: total 192; flip_fallback_to_native 55; flip_v13_to_native 79.
- old fallback file: `v14_fallback_inherited/winner_changes.csv` (56 records; 2 both-audio identical).

### 3.4 Definitions
- P95 nearest-rank = index ceil(.95*384)-1 = 25686; median = average of two central values = 23919.

## 3.5 F10 R/B ablation — PASS (with caveats)
- 23 pairs / 46 members / 15 sessions / 0 failed; 46/46 dispatch proof. 1024: 1.186345 [1.184537,1.188321] clear;
  2048: 1.149103 [0.999499,1.286072] includes 1.0 -> no clear speedup; natural: 1.095524 [1.015176,1.187881]
  but length-confounded (B 50,932 -> 52,757 tokens, mean audio 179.78 -> 186.98 s); overall stratified:
  1.113391 [1.049659,1.185843], paired median 1.184632, 21/23>1.
- Token counts equal only at 1024 (semantic seq differs 10/10); 2048 R 9,360 vs B 9,462; no pair output-identical.
- Forced replay 9435 steps: R_legacy/B 1.1912x; R_exact/B 1.4111x (supporting only); R_exact extra arm not measured.
- Gate reading = design executed + dispatch proof + deliverables; not significance at every group. F10 PASS;
  do NOT write "whole-song universally faster", "2048 clear speedup", "natural length-matched speedup" or quality gain.

## 4. Still open (do not mark complete)

- F03 VAE: V1 start1 (23:35:27Z) and start2 (00:56:02Z) done; V0 start1 running since 01:58:02Z; VAE_* deliverables pending.
- F10: PASS with caveats (see §3.5).
- F12 last remote verification 072621e1 is PRE-NATIVE/PRE-F10 and superseded; final native commit/re-manifest/re-verify pending lead.
