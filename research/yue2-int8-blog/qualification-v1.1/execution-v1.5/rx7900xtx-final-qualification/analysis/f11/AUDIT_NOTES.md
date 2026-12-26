# F11 audit notes — numbers, claim-ID coverage and corrections

Snapshot: 2026-12-26T23:05Z. Working notes for F11 (not a public claim page).
Scripts: `analysis/f11/recount_claims.py` → `analysis/f11/recount_claims.json` (reads only E ledgers).

## 1. Checks run

1. Validated all v1.5 JSON files used by the docs (`FINAL_ACCEPTANCE.json`, `MISSION_STATUS.json`, `RECOVERY_CHECKPOINT.json`, `WSB_STATISTICS.json`): parse OK.
2. Verified v1.5 root ledger copies are byte-copies of v1.4 anchor files:
   `generation_runs_B.jsonl 5d2bfb54…`, `asr_repeats_B.jsonl 6464c6fb…`, `metric_results_B.jsonl e1e5f3b3…`,
   `candidate_scores_B.csv 70aa3788…`, `selected_192_B.csv aa38276f…` — hashes equal.
3. Checked every `V15-…` ID used in BLOG_EN/BLOG_ZH/TECHNICAL_BRIEF_EN/FINAL_REPORT_ZH exists in `BLOG_CLAIMS.md`
   (0 undefined IDs).
4. Recomputed from raw rows: generation EOS/caps, peak memory stats, ASR truncation/empty, winner flips.
5. Cross-checked the WSB numbers against `WSB_STATISTICS.json` and `INDEPENDENT_RECOMPUTE.json`:
   all-384 PER 37.616932%, SB 6.709830, MuLan 0.501164, AMC 0.405755;
   selected-192 PER 17.406889%, SB 6.716364, MuLan 0.504464, AMC 0.410076; CI table matches WSB_BOOTSTRAP_CI.csv.
6. Checked the 18 gate IDs in FINAL_ACCEPTANCE.json are exactly the 18 from MISSION.md §14; gate_counts sum 18.

## 2. New audit findings / corrections to inherited text

### 2.1 "All 384 ended EOS/EOS" is false
- ABC: 376 EOS / 8 cap (4096-token cap) → capped: B_p090_c0, B_p112_c1, B_p113_c0, B_p113_c1, B_p118_c0, B_p139_c0, B_p164_c0, B_p164_c1.
- semantic: 378 EOS / 6 cap (9000 tokens) → capped: B_p090_c0, B_p110_c1, B_p112_c1, B_p113_c0, B_p164_c1, B_p171_c0.
- union: 10 (B_p090_c0, B_p110_c1, B_p112_c1, B_p113_c0, B_p113_c1, B_p118_c0, B_p139_c0, B_p164_c0, B_p164_c1, B_p171_c0).
- both: B_p090_c0, B_p112_c1, B_p113_c0, B_p164_c1.
- selected: B_p113_c0, B_p118_c0, B_p164_c1.
All retained. Wording fixed in BLOG_CLAIMS V15-GEN-02 and WSB_FULL_RESULTS §5.2.

### 2.2 Peak memory over all 384 (torch max reserved, `peak_memory_mb`)
- min 18958, median 23919, P95 (nearest-rank) 25686, max 26406 MiB.
- 157/384 > 24576 MiB; 89/384 > 25000 MiB.
- This is torch reserved; Windows dedicated/shared counters exist only for v1.4 sampled pairs (B_p187 etc.):
  c0 23170 MiB reserved, 23.42 GiB dedicated, 2.54 GiB shared; c1 25790 MiB, 28.66 GiB committed, 5.88 GiB shared.
- No pure-24GB claim. (V15-GEN-07)

### 2.3 ASR truncation / empty (from raw `asr_repeats_B.jsonl`)
- 1536 repeats: finish stop 1456 / length 80; truncated 80 (20 slots); empty 36 (9 slots);
  truncated by ASR language field: zh 32 / en 48. All backends = transformers-rocm-fallback.
- Selected all-4-truncated: B_p012_c0, B_p090_c1, B_p103_c1, B_p105_c1, B_p173_c0.

### 2.4 Winner flips (vs v1.3 W7900D)
- winner_changes.csv: 56 records; both_candidates_audio_identical=True: 2 (p075, p114).
- Direction clarified in text: v1.4 D winner → v1.3 H winner: p075 c1→c0; p114 c0→c1.
  (v1.3 H → v1.4 D is the opposite arrow.)

### 2.5 Definition consistency
- An early quick recount used lower-median 23914 and index-364 P95 25686. Standardised to
  median = average of the two central values = 23919 and P95 = nearest-rank = 25686 (index 364 of 0..383)
  across BLOG_CLAIMS / TECHNICAL_BRIEF_EN / LIMITATIONS / FINAL_REPORT_ZH.
- All other quoted summary numbers agreed with WSB_STATISTICS.json.

## 3. Gate and judgement consistency
- `FINAL_ACCEPTANCE.json` gate_status (23:31Z) has 8 PASS, 4 FAIL, 1 BLOCKED, 4 PENDING, 1 PASS_WITH_SCOPE (after F02/F05/F12).
- `MISSION_STATUS.json` / `SCOREBOARD.md` / `LIVE_PROGRESS.md` / `RECOVERY_CHECKPOINT.json` match.
- `BLOG_CLAIMS.md` hard blocklist aligns with the gate guidance (same failure/blocked list).

## 4. Still open at snapshot (will need a later update if it closes)
- F02 closed **PASS (hook-level)** at 23:25Z after the 23:00Z draft: 19 requests, AR 43,701/43,701, NAR 1,216/1,216, topk 51/51, 15/15 hook sites, 0 eager fallback; gates HIP_GRAPH_PASS/DEEPSELECT_PASS updated to PASS in FINAL_ACCEPTANCE and claim rows V15-GRAPH-01/V15-DS-01 rewritten. Limits retained: source-level hook (not hardware counter), torch.profiler CPU-only (no kernel-level topk count).
- F03 VAE matrix (in flight; only smoke V1 boundary1024).
- F10 R/B ablation (queued; only RTF recompute done).
- F05 updated 23:22Z: NATIVE_PER_PASS=PENDING (single-audio native proof after kv_cache_memory_bytes=2.5e9; formal 1536 pending).
- F12 interim PASS: remote-verified commit 072621e1bbd0e9052c74d68fc9cdf415906d9da2 (401 entries, 0 mismatch, recompute equal, doc links 0 broken); interim only, to be superseded after F05/VAE/F10 updates.
- F10 partial 23:32Z: 1024 budget group 10 pairs, ratio-of-sums 1.186345, CI [1.184537,1.188321], 10/10>1; 2048/natural missing; semantic tokens differ 10/10; gate PENDING.
