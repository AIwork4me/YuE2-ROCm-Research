# YuE2 INT8 H128 on Radeon PRO W7900 (gfx1100) — AMD Blog Readiness

**Status:** research package and evidence complete; **human listening/MOS is pending**.
This is a reproducible, paired evaluation of the author's latest YuE2 SGLang AMD
optimization branch and the published INT8 H128 AR-delta checkpoint on an AMD
Radeon PRO W7900D (gfx1100, 48 GB) under Linux ROCm. No values from the
author's Radeon 8060S runs or historical BF16 runs are reused as W7900 INT8
measurements.

## Headline results (all traceable to fixed-commit evidence)

| Result | Value | Claim |
|---|---:|---|
| W7900 formal requests completed (31 paired specs × 2 variants) | **62/62** | [C003](blog/CLAIMS.csv) |
| INT8 delta loaded: quantized modules / weight+scale tensors | **165 / 330** | [C031–C034](blog/CLAIMS.csv) |
| INT8 GEMV kernel launches in 4 profiled decode steps (torch.profiler) | **660** | [C052](blog/CLAIMS.csv) |
| Fused quant kernel launches in 4 profiled decode steps | **436** | [C053](blog/CLAIMS.csv) |
| INT8 GEMV launches in BF16 trace | **0** | [C055](blog/CLAIMS.csv) |
| 40.96 s ODE2: BF16 / INT8 server time | **22.075 / 19.749 s** (1.118×) | [C100–C104](blog/CLAIMS.csv) |
| 40.96 s ODE32: BF16 / INT8 server time | **28.544 / 26.075 s** (1.095×) | [C120–C122](blog/CLAIMS.csv) |
| 40.96 s paired median stage ratios (BF16/INT8): AR / NAR / VAE | **1.128× / 1.004× / 1.014×** | [C134, C137, C138](blog/CLAIMS.csv) |
| 40.96 s paired median end-to-end server ratio | **1.104×** | [C133](blog/CLAIMS.csv) |
| Fresh idle board VRAM: BF16 → INT8 | **8.278 → 9.494 GiB (+1.216 GiB)** | [C180–C183](blog/CLAIMS.csv) |
| Fused quant vs author Python activation quant | **19.762 vs 25.232 s (1.277×)** | [C200–C202](blog/CLAIMS.csv) |
| VAE 1024-frame first decode: default MIOpen → `MIOPEN_FIND_MODE=FAST` | **106.433 → 2.288 s** | [C210, C212](blog/CLAIMS.csv) |
| Early EOS in formal requests | **9/62** (BF16 5, INT8 4) | [C008–C010](blog/CLAIMS.csv) |

The short-request wins come from the AR decode stage (INT8 GEMV + fused
activation quantization); NAR and VAE are unchanged (ratios ≈ 1.0). INT8 does
**not** reduce resident VRAM because the BF16 base weights remain resident while
the INT8 delta is added. Long-song early EOS remains a real limitation, and
ASR-based lyric coverage is noisy; human listening is still required.

## Mandatory deliverables

- [QUICKSTART.md](QUICKSTART.md) — clean pinned reproduction
- [FINAL_REPORT_ZH.md](FINAL_REPORT_ZH.md) — full Chinese final report
- [FINAL_VERDICT.json](FINAL_VERDICT.json) — machine-readable verdict
- [blog/TECHNICAL_BRIEF_EN.md](blog/TECHNICAL_BRIEF_EN.md) — English technical brief
- [blog/METHODOLOGY.md](blog/METHODOLOGY.md) — protocol, definitions, limitations
- [blog/CITATIONS.md](blog/CITATIONS.md) — fixed-commit claim ledger and permalinks
- [blog/CLAIMS.csv](blog/CLAIMS.csv) — 156 machine-verifiable claims
- [blog/FIGURES/](blog/FIGURES/) — figures and plotting CSVs
- [protocol/PREREGISTRATION.json](protocol/PREREGISTRATION.json) — 62-request pre-registration
- [evidence/](evidence/) — formal, kernel, quality, ablation, memory, archive evidence
- [patches/](patches/) — two minimal patches against pinned upstream commits
- [scripts/](scripts/) — experiment runner, analyzers, verification and figure code

## Evidence boundaries

- Raw WAVs, server logs, artifacts, raw profiler traces and raw ASR transcripts
  are preserved on NFS (`nfs-yue2-int8-blog-w7900-20261223`, verified
  round-trip SHA-256 `[C240]`). Public Git contains desensitised numeric
  evidence, hashes, sizes and archive indexes only.
- Human listening/MOS is marked pending; paired MP3 excerpts are in
  [blog/listening/](blog/listening/) for review.
- No official WildSongBench scoring, MuQ/PER/Q3O re-run, multi-GPU or batched
  scalability is claimed for this INT8 campaign.
- All blog numbers must cite the fixed data commit
  `bda1543647f9e0aa5627c508afabadb2cbb0e663` via `blog/CITATIONS.md`.

## One-command CPU verification

```bash
python3 scripts/public_evidence_guard.py
python3 research/yue2-int8-blog/scripts/verify_public_package.py \
  --package research/yue2-int8-blog
```
