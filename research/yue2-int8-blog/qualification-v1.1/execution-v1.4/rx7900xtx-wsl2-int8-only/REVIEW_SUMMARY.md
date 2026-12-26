# YuE2 INT8 1.4 — RX 7900 XTX 24 GB / WSL2 — B-only review summary

**Date:** 2026-12-27 (UTC) · **Campaign:** `YUE2-INT8-1.4-RX7900XTX-WSL2-B` · **Status:** `PASS_CORE_PARTIAL` (not full acceptance).

This PR is stacked on `validation/yue2-int8-blog-w7900` (PR #55, v1.3 W7900). The diff adds the `execution-v1.4/rx7900xtx-wsl2-int8-only/` directory only.

## Headline

| Item | Result |
|---|---:|
| Formal B-only generation | **384 / 384** (unique slots; 192 complete prompt pairs) |
| ASR repeats | **1,536 / 1,536** (4 per candidate) |
| Candidate metric values | **1,536 / 1,920** — PER, SongBench, MuQ-MuLan, AllMusicCaps done; Q3O 0/384 PENDING |
| Selected prompts | **192 / 192** (four-metric selection only; 768/960 selected metric values) |
| Q3O | **0 / 384 — PENDING / blocked by measured 24 GB capacity** |
| 24 GB receipts | 384 |
| Manifest | **594 files**, SHA-256 verified |
| CPU acceptance | `PASS_CORE_PARTIAL`, `failures=[]`, pending: five-metric 1920 / selected 192/960 / Q3O placement |

Selected-192 descriptive aggregates (n=192, no CI, no extrapolation):

| Metric | Value |
|---|---:|
| micro PER | **17.4069%** |
| mean SongBench | **6.716364** |
| mean MuQ-MuLan | **0.504464** |
| mean AllMusicCaps | **0.410076** |

All 384 candidates: micro PER 37.6169% (skewed by retained ASR anomalies; not a quality claim).

## What is in this directory

- `SCORING_RESULTS_LATEST.md` — all-candidate table, 192 winners, anomalies.
- `FINAL_REPORT_ZH.md`, `TECHNICAL_BRIEF_EN.md` — full report (top addendum is the latest 384 snapshot).
- `BLOG_ZH.md`, `BLOG_EN.md`, `BLOG_CLAIMS.md`, `AUTHOR_REVIEW.md` — review drafts and claims ledger.
- `EVIDENCE_INDEX.md`, `MANIFEST_SHA256.txt` — evidence map and per-file hashes.
- `VRAM_24GB.md`, `NUMERICS.md`, `ACCELERATION_AUDIT.md`, `B4_SAFE_REVIEW.md`, `PR55_DIFF_AUDIT.md` — audits.
- `analysis/Q3O_24GB_CAPACITY_PROBE.md` + `analysis/q3o_capacity_probe_24gb.json` — measured blocker receipt.
- `INCIDENTS.md`, `RECOVERY_LOG.md` — incidents, retries and cleanup record.
- `evidence/scoring/` — official scoring outputs; `asr_repeats_B.jsonl`, `metric_results_B.jsonl`, `candidate_scores_B.csv`, `selected_192_B.csv` at the root.

## Q3O 24 GB capacity blocker (exact)

Measured with no worker running: free VRAM **23.26 / 23.96 GiB** (`torch.cuda.mem_get_info`), torch 2.14.0+rocm10.1.0, cuda_available True.
The frozen planner chooses **13 resident / 35 streamed layers** in both `layered` and `hybrid` modes at reserve 4.0/4.5 GiB.
The 35 streamed layers require **39.38 GiB** (42,278,584,320 B) of expert weights; host MemTotal is **23.47 GiB**, MemAvailable 22.4 GiB, memlock 64 MiB.
The implemented hybrid path uses pinned host buffers; this cannot fit. Verdict: `Q3O_24GB_PLACEMENT_NOT_FEASIBLE_WITH_FROZEN_ENGINE`.
Q3O remains 0; no truncation, substitute model or zero-fill was used.

## Known limitations (retain in review)

- 384/384 candidates, sequentially encountered; not representative; no full-WSB quality conclusion.
- Q3O pending; 1536/1920 candidate metric values and 768/960 selected values; 192 selection uses four metrics only.
- No same-machine BF16 baseline → no speed-up / non-inferiority claim. NUMERICS gate FAIL: dequant rel L2 0.00151846 > 1e-4 (not lossless).
- 24 GB capacity relies on WDDM shared spill; never claim pure 24 GB residency.
- 20 candidates have 4/4 ASR repeats truncated at 4096 tokens (retained, disclosed): B_p012_c0, B_p012_c1, B_p021_c1, B_p042_c0, B_p045_c0, B_p053_c0, B_p056_c1, B_p066_c0, B_p088_c1, B_p090_c0, B_p090_c1, B_p101_c1, B_p103_c1, B_p105_c0, B_p105_c1, B_p124_c0, B_p151_c1, B_p164_c0, B_p173_c0, B_p187_c1.
- No accepted listening audio (probe stalled; INC-001). No remote readback before this PR; no merge or upload of results to other services.
- B_p021_c0/c1 and B_p185_c0 stalled in before_vae and were blocked, then completed on a clean retry; blocked_slots is now empty (INC-003/004).

## Verify

From this directory:

```bash
cd research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
sha256sum -c MANIFEST_SHA256.txt
python3 scripts/validate_v14_cpu.py --out analysis/cpu_acceptance.json
```

Expected: all hashes OK; `generation_coverage: FULL`; `manifest_ok: true`; `verdict: PASS_CORE_PARTIAL`; pending = five-metric 1920 / selected 192/960 / Q3O placement.

## Suggested review focus

1. 384-slot coverage and scoring identities.
2. Selected-192 selection rule and the anomalies (ASR truncation, p090/p088 outliers).
3. Q3O capacity probe arithmetic and the decision to leave Q3O PENDING (mission fallback) rather than substitute.
4. Manifest/validator reproduction and incident ledger.