# PR #55 Δ audit — REF c6a5d2a6 → current head 4dd93498 (rolling)

- Task: shared task-3, *Audit PR #55 delta since REF and H acceleration claims* (owner: `pr55-auditor`).
- Audit window: **2026-12-25 08:10–08:35 Asia/Shanghai = 2026-12-25T00:10–00:35Z**. All GitHub observations below are from that window; content is pinned by commit SHA.
- Scope: read-only comparison of PR #55 head against REF `c6a5d2a6f0815c8437dbb927f2b30a95a318ed89`. No PR #55 or H data was adopted, copied into a v1.4 ledger, or re-labelled as a v1.4 result.
- Companion document: `B4_SAFE_REVIEW.md` (same D directory).

## 0. Headline

1. **PR #55 moved while being audited.** At 00:10:53Z the PR head was `4a2d90df271e06a6414e3db1cc82f829e567d72d` (the SHA named by the lead). At 00:27Z the API returned head **`4dd9349869a058392e4d509bebb9f9ea59a6acc3`** (updated `2026-12-25T00:19:19Z`); it was unchanged on recheck at 00:31:36Z. This report covers both snapshots: `4a2d90df` (1 commit from REF) and `4dd93498` (3 commits from REF).
2. **The whole delta since REF is v1.3/H data, state and reports — no code, patch, protocol, environment or test change.** REF→`4dd93498`: 27 changed files (26 modified + 1 added), +638/−393, 3 commits, all under `…/execution-v1.3/rocm101-int8-only/` (H). All 917 REF files outside H are byte-identical (independent SHA-256 scan); all 3 commits are `research(int8-blog): publish qualification-v1.1 update`.
3. **Nothing from the delta is a fix to adopt.** There are no post-REF source repairs. Useful *observations* for v1.4 are limited to process/queues: generation adds PENDING rows; a later scoring round fills ASR/metrics and can add winners. H's own state also contains a `candidate_scores_B.csv.selected=False` anomaly (below) that v1.4 scripts must not copy.
4. **Implications for v1.4: stay on REF.** Do not check out, merge or cite `4dd93498` as a newer source baseline; it is only more v1.3 data from the W7900D. v1.4 must not reuse its 8 new generation rows, its 32 ASR repeats, its 40 metric values, its 4 new winners, or its RTF/VRAM numbers. If PR #55 rolls again, re-run the comparison and record the new SHA rather than adopting it.

## 1. Snapshot and provenance

| Quantity | 00:10Z snapshot (S0) | 00:27Z snapshot (S1, current at audit close) |
|---|---|---|
| PR #55 head SHA | `4a2d90df271e06a6414e3db1cc82f829e567d72d` | `4dd9349869a058392e4d509bebb9f9ea59a6acc3` |
| head branch | `validation/yue2-int8-blog-w7900` | same |
| PR state | open, draft=true, mergeable=true/clean | same |
| PR updated_at | 2026-12-24T23:59:40Z | 2026-12-25T00:19:19Z |
| commits ahead of REF | 1 (`4a2d90df`, 23:59:29Z) | 3 (`4a2d90df`; `82226259b74d`, 00:18:41Z; `4dd93498`, 00:19:08Z) |
| compare files | 16 (15 M + 1 A), +152/−79 | 27 (26 M + 1 A), +638/−393 |
| codeload archive sha256 | `f55e1db9399fe33043d919349159ef0d95e89e0d809fea5ccf0172e26da06768` | `5a82380c99312e107e27ff8206c52de9e362224ad48c02b2f493ae6ac8a753be` |
| archive bytes | 40,617,125 | 40,634,786 |

REF: commit `c6a5d2a6f0815c8437dbb927f2b30a95a318ed89`, author date 2026-12-24T23:26:55Z, message `research(int8-blog): publish qualification-v1.1 update`; codeload sha256 `7bc98252ca6b44484acecb1880db766477df7b025bea6179d1792f03e911f7e3`. PR #55 base is `main` @ `97f8bbebc169fbfaf431636ff5ebe6495930e2a9`; compare `base_commit` and `merge_base_commit` are both REF (`status: ahead`, behind 0).

Sources fetched during the audit (all under `/home/rocm/yue2-int8-blog-1.4/audit/`):

- `pr55_meta_20261225.json` — PR metadata at 00:10Z; `pr55_meta_recheck.json` → showed the new head; `pr55_meta_recheck2.json`, `pr55_meta_20261225_0027.json` — later reads.
- `pr55_compare.json` (REF→4a2d90df), `pr55_compare_4dd9.json` (REF→4dd93498), `pr55_compare_since_4a2d.json` (4a2d90df→4dd93498), `pr55_commits.json`, `pr55_compare.diff`.
- `pr55_head/pr55_head_4a2d90df.tar.gz` → `pr55_head/tree/YuE2-ROCm-Research-4a2d90df…`; `pr55_head/pr55_head_4dd93498.tar.gz` → `pr55_head/tree_4dd9/YuE2-ROCm-Research-4dd93498…`; `ref_head/ref_c6a5d2a6.tar.gz` → `ref_head/tree/YuE2-ROCm-Research-c6a5d2a6…`.
- compare API: `https://api.github.com/repos/AIwork4me/YuE2-ROCm-Research/compare/c6a5d2a6…[4a2d90df|4dd93498]`; archives: `https://codeload.github.com/AIwork4me/YuE2-ROCm-Research/tar.gz/<sha>`.

**Independent verification of the file set.** I extracted REF and both PR-head tarballs and hashed every file. S0: 917→918 files, 15 modified + 1 added, exactly the 16 paths in the compare API. S1: 917→918 files, 26 modified + 1 added, exactly the 27 paths in the compare API. Zero files outside H changed. (Script: `/mnt/c/Users/Rocm/Desktop/YuE2/scratch/compare_trees.py`, `compare_trees_4dd9.py`.)

## 2. REF → 4dd93498 changed paths (27)

All relative to `research/yue2-int8-blog/qualification-v1.1/execution-v1.3/rocm101-int8-only/` (H). `A` = added, `M` = modified.

| path | status | + | − |
|---|---|---:|---:|
| CAMPAIGN_STATE.json | M | 26 | 26 |
| FINAL_REPORT_ZH.md | M | 13 | 13 |
| LIVE_PROGRESS.md | M | 10 | 10 |
| READBACK_RECEIPTS.jsonl | M | 3 | 0 |
| RECOVERY_LOG.md | M | 5 | 0 |
| RUNTIME_STATE.json | M | 22 | 22 |
| SCOREBOARD.csv | M | 6 | 6 |
| SCOREBOARD.md | M | 20 | 20 |
| STATUS.json | M | 23 | 23 |
| SUMMARY_B.json | M | 102 | 102 |
| TECHNICAL_BRIEF_EN.md | M | 3 | 3 |
| asr_repeats_B.jsonl | M | 32 | 0 |
| candidate_scores_B.csv | M | 46 | 46 |
| candidate_scores_B_raw.csv | M | 46 | 38 |
| evidence/generation/runs.jsonl | M | 8 | 0 |
| evidence/generation/slots.csv | M | 8 | 0 |
| evidence/scoring/asr_repeats.jsonl | M | 32 | 0 |
| evidence/scoring/candidate_scores.csv | M | 46 | 38 |
| evidence/scoring/coverage.csv | M | 5 | 5 |
| evidence/scoring/coverage_summary.json | M | 4 | 4 |
| evidence/scoring/metric_results.jsonl | M | 40 | 0 |
| evidence/scoring/selected_192_B.csv | M | 41 | 37 |
| evidence/shards/shard_index.json | M | 37 | 0 |
| evidence/shards/wsb_generation_013_20261224T235906Z.jsonl | A | 8 | 0 |
| generation_runs_B.jsonl | M | 8 | 0 |
| metric_results_B.jsonl | M | 40 | 0 |
| selected_192_B.csv | M | 4 | 0 |

Categories: 11 state/report files, 11 scoring tables, 5 generation/shard files. **0** under `scripts/`, `patches/`, `environment/`, `protocol/`, `tests/`, `analysis/`, or any other Q directory. No execution script, patch, protocol, environment or test file was changed; the SGLang/Flash Float forks are external pins and are not part of this PR delta.

### 2.1 What the first increment added (REF → 4a2d90df, 1 commit)

Data only: `+8` B generation rows, covering prompt 2, 18, 26, 30, 117 (candidate pairs plus one half-pair):

| slot | seed | client_wall_s | audio_s | wall/audio | peak_vram_bytes GiB |
|---|---:|---:|---:|---:|---:|
| B_p117_c1 | 831136 | 290.418 | 237.399 | 1.2233 | 40.96 |
| B_p030_c0 | 831031 | 108.155 | 121.199 | 0.8924 | 46.08 |
| B_p030_c1 | 831049 | 138.409 | 149.599 | 0.9252 | 40.11 |
| B_p018_c0 | 831019 | 213.222 | 220.799 | 0.9657 | 41.85 |
| B_p018_c1 | 831037 | 223.173 | 217.399 | 1.0266 | 42.90 |
| B_p026_c0 | 831027 | 189.457 | 186.439 | 1.0162 | 46.65 |
| B_p026_c1 | 831045 | 292.001 | 253.879 | 1.1502 | 42.73 |
| B_p002_c0 | 831003 | 321.566 | 246.999 | 1.3019 | 41.45 |

- 8-row aggregate: 1,776.401 s wall / 1,633.709 s audio → 1.08734; n=84 after the increment: 21,188.620 s / 19,003.248 s → 1.11500 (H only; do **not** cite in v1.4).
- All 8: status `success`, ABC and semantic EOS (`stop_reason=eos`, `truncated=false`), seeds equal the `wsb_slots_B_384.csv` roster, runtime fingerprint `efe96c396605831c5c555abedf1e58117f71838bb93904e2390095ebad77a21b`, canonical config fingerprint `dcf123…23bd`, 84 unique slot_ids.
- New shard `evidence/shards/wsb_generation_013_20261224T235906Z.jsonl`: 8 rows, 36,578 bytes, sha256 `6c62ed69183dfc32848064af114c65743677f19cbb0b14cf3c4f1df3a62bc16a` (matches `shard_index.json`).
- `candidate_scores_B.csv` gained 8 `PENDING_SCORING` rows (metrics `PENDING`); `pending_metric_jobs` went 0→40; ASR repeats stayed 304/1536. State: generation 76→84, remaining 308→300, ETA 21.85→21.02 h, mean client wall 255.42→252.25 s, throughput 14.09→14.27 songs/h. `FINAL_REPORT_ZH`, `TECHNICAL_BRIEF_EN`, `SCOREBOARD`, `STATUS`, `SUMMARY_B`, `RUNTIME_STATE`, `CAMPAIGN_STATE` all moved consistently to 84.

### 2.2 What the next two commits added (4a2d90df → 4dd93498, 2 commits at 00:18:41Z / 00:19:08Z)

The second commit (`82226259b74d…`) is the **scoring round for exactly the 8 candidates generated in the first increment**; the last commit (`4dd93498…`) is another state/report/readback touch-up (10 files, +20/−18). Adding it changed coverage from 76/84 to 84/84 complete:

- `asr_repeats_B.jsonl` 304→336 (+32 = 8 candidates × 4 repeats, all `asr_backend=transformers-rocm-fallback`, all `status=complete`; every candidate now has repeats 0..3).
- `metric_results_B.jsonl` 380→420 (+40 = 8 candidates × 5 metrics: PER, SongBench, MuQ-MuLan, AllMusicCaps, Q3O; all complete).
- `coverage_summary.json`: candidates 84, asr_repeats 336, metric_results 420, failures 0, selected `{A:0, B:41}` (was 37). `STATUS.json`: ASR 336/1536, metric values 420/1920 (84 each), selected 41/192, five-metric complete 41/192, selected values 205/960; gates unchanged: ACCELERATION_AUDIT PASS, NUMERICS FAIL, NATIVE_PER FAIL, ASR_FULL/EXTENDED_EVAL/STANDARD_EVAL PARTIAL, GEN_FULL PARTIAL, BLOG_READY BLOCKED, REMOTE_VERIFIED PENDING.
- Newly scored slots: `B_p002_c0`, `B_p018_c0`, `B_p018_c1`, `B_p026_c0`, `B_p026_c1`, `B_p030_c0`, `B_p030_c1`, `B_p117_c1` (the same 8 from §2.1; set difference is exact — no other slot gained or lost rows).
- `selected_192_B.csv` 37→41 rows; added winners: `B_p018_c0`, `B_p026_c0`, `B_p030_c0`, `B_p117_c0`; none removed. (`B_p117_c0` was already generated/scored; its pair only became selectable when `B_p117_c1` was scored.)
- Reported selected-41 snapshot: PER micro 16.714428%, SongBench 6.712824, MuQ-MuLan 0.506960, AllMusicCaps 0.430271, Q3O 4.816656 (H v1.3 only; **not** v1.4 values).
- Consistency spot checks passed: every `selected_192_B.csv` PER equals the best-of-4 repeat (41/41); each of 84 candidates has exactly 4 ASR repeats and 5 metric rows (`n=84`, all 5 metrics).

### 2.3 Two data/state anomalies worth not copying into v1.4

1. **`candidate_scores_B.csv.selected` is `False` for all 84 complete rows (0 `True`), including the 41 winners.** Winner identification is still unambiguous through `selection_id` (exactly 41 non-empty values) and `selected_192_B.csv` (41 rows). The likely source is `Q/scripts/b_only_report.py:261` (`row["selected"] = "False"`, never flipped after the winner loop at 267–296); the same state was present at 4a2d90df (76 complete, 0 True). Treat `selected` as unreliable; use `selected_192_B.csv`/`selection_id`. Any v1.4 report generator adapted from this must add a regression test that the winner is flagged.
2. **Publication bookkeeping is mid-cycle after the rolling commits.** At `4dd93498`: `STATUS.json.latest_verified_commit` is still `89853b3…`; `CAMPAIGN_STATE.publishing.last_verified_commit` is `82226259…`; `READBACK_RECEIPTS.jsonl` has 36 rows with the last commit `82226259…` (not `4dd93498`). The state is snapshot-consistent for coverage but not a finished readback. A rolling PR cannot be used as a frozen verification receipt.

### 2.4 Useful fixes to record separately

**None.** No source, script, patch, protocol or test file changed in REF→4dd93498. The only useful operational facts are (a) a generation batch leaves newly generated candidates at `PENDING_SCORING` (40 pending metric jobs for 8 candidates) until a later scoring round; (b) scoring round output can create new winners and changes selected aggregates, so v1.4 must not publish partial coverage as final; (c) the `selected` flag defect above is a real defect to fix locally in D, not something PR #55 fixed. Do not cite any PR #55 delta artifact as a v1.4 result.

## 3. Implications for v1.4 WSL2 (what must be re-verified / what cannot be inherited)

**Must be re-verified in v1.4 (new platform, new campaign):**

- Source anchor stays REF `c6a5d2a6…` (the local branch `validation/yue2-int8-blog-rx7900xtx-wsl2` is that snapshot). Do not rebase onto `4dd93498`; no code there to rebase to.
- If the PR advances again: fetch the new head, repeat the REF→head hash diff, record head SHA + timestamp + file list and whether it is code or only H data; do not merge it. Refuse to use any new H numbers.
- Fresh v1.4 denominators: 384 new B slots only; the 84/336/420/41 numbers in this delta are v1.3 (W7900D) and enter no v1.4 table. H is read-only calibration only.
- Any v1.4 change to low-level source must be an explicit D patch (e.g. a WSL2 adaptation) applied to the pinned 5a105f03 tree and independently validated; it cannot be attributed to PR #55.
- v1.4 report generator: fix/avoid the `selected` flag issue; recompute best-of-4 PER and winner from raw rows; selected winners should be flagged and cross-checked with `selected_192_B.csv`.

**Cannot be inherited from this delta:** the 8 new generation records; their 32 ASR repeats, 40 metric values, 4 new winners and any aggregate derived from them; the updated 84/336/420/41 coverage or RTF/VRAM figures; the readback state. Also cannot inherit the PR's v1.3 gate states (NUMERICS FAIL, ACCELERATION_AUDIT PASS, etc.) — v1.4 must obtain its own.

## 4. Reproduce this audit

```bash
# Metadata + compare (any date; head may have advanced again)
curl -sS https://api.github.com/repos/AIwork4me/YuE2-ROCm-Research/pulls/55 -o pr55_meta.json
curl -sS 'https://api.github.com/repos/AIwork4me/YuE2-ROCm-Research/compare/c6a5d2a6f0815c8437dbb927f2b30a95a318ed89...4dd9349869a058392e4d509bebb9f9ea59a6acc3' -o pr55_compare_4dd9.json
# Tree-level independent check (uses the extracted archives):
python3 /mnt/c/Users/Rocm/Desktop/YuE2/scratch/compare_trees.py       # REF vs 4a2d90df
python3 /mnt/c/Users/Rocm/Desktop/YuE2/scratch/compare_trees_4dd9.py # REF vs 4dd93498
```

To re-fetch archives: `https://codeload.github.com/AIwork4me/YuE2-ROCm-Research/tar.gz/<sha>`. Local extracted roots: `audit/ref_head/tree/YuE2-ROCm-Research-c6a5d2a6…/`, `audit/pr55_head/tree/YuE2-ROCm-Research-4a2d90df…/`, `audit/pr55_head/tree_4dd9/YuE2-ROCm-Research-4dd93498…/`.

## 5. Citation anchors

- PR #55: https://github.com/AIwork4me/YuE2-ROCm-Research/pull/55 (open, draft, head `4dd93498…` at 2026-12-25T00:27Z).
- REF tree: https://github.com/AIwork4me/YuE2-ROCm-Research/tree/c6a5d2a6f0815c8437dbb927f2b30a95a318ed89
- Head tree: https://github.com/AIwork4me/YuE2-ROCm-Research/tree/4dd9349869a058392e4d509bebb9f9ea59a6acc3
- Compare: https://github.com/AIwork4me/YuE2-ROCm-Research/compare/c6a5d2a6…4dd93498
- H state quoted: `…/execution-v1.3/rocm101-int8-only/{STATUS.json, coverage_summary.json, candidate_scores_B.csv, selected_192_B.csv, generation_runs_B.jsonl, asr_repeats_B.jsonl, metric_results_B.jsonl}` at `4dd93498`.
