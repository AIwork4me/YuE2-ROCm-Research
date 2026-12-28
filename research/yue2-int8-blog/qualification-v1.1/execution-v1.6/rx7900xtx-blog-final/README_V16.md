# README — YuE2 INT8 v1.6 blog-final evidence

> **联合评测更新**　[RX 7900 XTX 生成与 8060S 评分的五项结果](../blog-review/README.md)已覆盖 384 个候选和 192 个选优。下文的四项范围与 Q3O 取消状态仅指 RX 单机任务。
> The [joint review](../blog-review/README.md) adds Windows-native R3 Q3O scores. The original RX-only acceptance decisions below remain unchanged.

> [公开复核说明](PUBLIC_REVIEW_ZH.md) · [中文工程稿](BLOG_DRAFT_ZH.md) · [当前验收](FINAL_ACCEPTANCE.json) · [复验回执](REMOTE_VERIFICATION.json)
> The 2026-12-27 freeze describes the GPU experiment. Public file hashes and CPU verification are versioned separately. Use the linked review for scope and read-only commands.

**Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL`
**Branch:** `validation/yue2-int8-v16-blog-final` · **PR:** #58 (stacked on PR #57, base `452b5c3ce5d098576ff98f460c84f54272be03f5`).
**Hardware:** one RX 7900 XTX 24GB (gfx1100) · ROCm 10.1.0 · PyTorch 2.14.0+rocm10.1.0 · WSL2.
**Final anchor:** content commit `f3e53b90f7a5350ce46adf1db0200e234e84d93b` · **PR:** #58 · **manifest entries:** 1395 · **freeze:** 2026-12-27T21:50:00Z · **final gate count:** 17 PASS / 2 PASS_WITH_SCOPE / 1 PASS_WITH_DEVIATION / 1 FAIL_UNRESOLVED_REFERENCE_INCONSISTENCY / 1 NOT_CLEAN / 1 F06_V16_COMPLETE_NO_EVALUATOR_DEFECT · **audit/publication gates:** BLOG_CLAIMS_AUDITED=PASS; GITHUB_PUBLISHED=PASS; REMOTE_VERIFIED=PASS.

> **Scope:** Four formal metrics only (PER, SongBench, MuQ-MuLan, AllMusicCaps; candidate 384×4=1536, selected 192×4=768). Q3O is `CANCELLED_BY_USER`, `0/384`, `in_scope=false`; `FULL_FIVE_METRIC_WSB=NOT_COMPLETED`. **No blanket INT8 numerical PASS; production stays B0.** VAE numerical qualification is `NOT_CLEAN`. Natural-length F07 speedup is inconclusive (CI includes 1.0).

## Start here

- [`FINAL_ACCEPTANCE.json`](FINAL_ACCEPTANCE.json) — authoritative 23-gate snapshot, counts, six judgements, blocklist.
- [`FINAL_REPORT_ZH.md`](FINAL_REPORT_ZH.md) / [`TECHNICAL_REPORT_EN.md`](TECHNICAL_REPORT_EN.md) — final reports, 20-question answers, Go/No-Go.
- [`SCOREBOARD.md`](SCOREBOARD.md) — one-table gate status.
- [`BLOG_CLAIMS.md`](BLOG_CLAIMS.md) — public claim ledger (106 active claims + F09/F12 records).
- [`EVIDENCE_INDEX.md`](EVIDENCE_INDEX.md) — claim → report → raw data → recompute → fixed path.
- [`BLOG_EVIDENCE_FREEZE.md`](BLOG_EVIDENCE_FREEZE.md) — frozen anchor register and use rules.
- [`RELEASE_CANDIDATE.md`](RELEASE_CANDIDATE.md) — release checklist and what is final.
- [`REPRODUCE.md`](REPRODUCE.md) — CPU and GPU reproduction commands.
- [`LIMITATIONS.md`](LIMITATIONS.md), [`AUTHOR_REVIEW.md`](AUTHOR_REVIEW.md) — unresolved limits and contribution boundary.
- [`MISSION_STATUS.json`](MISSION_STATUS.json), [`RECOVERY_CHECKPOINT.json`](RECOVERY_CHECKPOINT.json), [`GPU_JOB_QUEUE.json`](GPU_JOB_QUEUE.json) — final state and single-GPU queue ledger.

## Workstreams that produced the evidence

F01 B1/oracle; F02 divergence; F03 B2; F04 VAE; F05 ASR batch/env; F06 native anomaly; F07 R/B performance ablation; F08 graph recount; F10 metric repair / RTF; F11 figures and reports; F12 publication.
Reports: `V16_F01_*` … `V16_F10_REPORT.md` and `V16_F0*`.

## Integrity

- `MANIFEST_SHA256.txt` is `sha256sum -c`-compatible from the repository root.
- `PUBLICATION_MANIFEST.json` lists every public file, its size and sha256, plus local-only exclusions.
- `REMOTE_VERIFICATION.json` records a fresh-clone check at the fixed manifest commit.
- Final anchor: content commit `f3e53b90f7a5350ce46adf1db0200e234e84d93b`; PR #58; manifest entries 1395; verification record: `REMOTE_VERIFICATION.json`; gate/acceptance record: `FINAL_ACCEPTANCE.json`.

## Note on inherited files

The parent v1.5 evidence remains at `../execution-v1.5/rx7900xtx-final-qualification/`. Some unmodified v1.5 files copied during F00 may remain in this working directory for continuity; they are **not** v1.6 findings. Everything authoritative for v1.6 is named `V16_*`, the final docs listed above, or is in `analysis/f*_v16/`. See `EVIDENCE_INDEX.md`.
