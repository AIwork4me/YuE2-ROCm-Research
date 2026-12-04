# RC7.4-X Overnight Campaign Spec (control copy)

- **Mission set**: RC7.4-EVAL (P0), RC7.4-PERF (P1-HIGHEST), RC7.4-CAUSE (P1), RC7.4-SONG (P1), Integrated qualification (P2)
- **Start (local/UTC)**: 2026-12-04T12:45Z
- **Budget**: CAMPAIGN_BUDGET_HOURS=8
- **Absolute deadline**: 2026-12-04T20:45Z
- **Report reserve**: 45 min (verification/GitHub/report only after 20:00Z; no new experiments after 20:00Z)
- **Host**: AMD Radeon PRO W7900 48GB (gfx1100, DID 0x744b, D7070910 SKU, Node 2, GUID 6853), ROCm 7.2.4 userspace / driver 7.1.3.31500000, HIP 7.2.53211
- **Repo**: /workspace/YuE2-SGLang-ROCm (clone of AIwork4me/YuE2-ROCm-Research); worktrees under /data/yue2/wt/rc74x-*
- **Base commit for all four mission branches**: 15d8272 (PR #32 head, mission/rc74-w7900-performance-causal-research), fetched and verified 2026-12-04T12:46Z
- **Other lineage references**: PR #30 RC806 = 7fbe30f; PR #31 RC7.3-C.1 = 2dd746c; main = 667f407. Not assumed to contain each other.
- **Unpushed local lineage preserved (not to be overwritten)**: mission/w7900-q3o-rocm-48g-full-scoring @ da4ed3e (Q3O ROCm judge engine work; scripts q3o_rocm_engine.py etc.; its public-safe tooling is re-used by EVAL under attribution)
- **Runtime trees**: sglang-rc74b @ rc7-runtime e14af062f2 (B3 frozen runtime identity, uncommitted C04-b sampling.py patch preserved as-is); venvs under /data/yue2/environments (torch 2.12.0+rocm7.14.1 generation / 2.10.0+rocm7.14.1 evaluator family)
- **Frozen evidence**: 83,390 historical entries verified intact in RC806 A03; append-only policy for new evidence under /data/yue2/overnight/rc74-x/
- **GPU lease**: /data/yue2/gpu.lock (empty at admission; GPU free, no KFD PIDs)

## Time governance

- Checkpoint every experiment; status re-evaluated at 30-min granularity
- Max single GPU experiment: 60 min unless pre-declared with cancel strategy
- Historical cost references: server boot ~2-3 min; 40s-song E2E ~60-90 s warm; full-song E2E ~230 s; PER 2-audio 4-repeat ~10 min incl. engine boot; MuLan/AMC/SongBench seconds per song; Q3O judge ~1-2+ min/song streaming

## Hard rules (constitution extract)

- Frozen generation contract for perf mains: official weights, cot=full, full ABC planning, ode_steps=32 (verify executed solver steps + function evaluations), natural dual EOS, real GPU
- No falsified PASS; negative results preserved with receipts
- Evidence append-only; immutable identity (IDs, hashes, journal)
- No merging/closing PRs; no force push; draft PRs only
- Public evidence hygiene: no restricted lyrics/raw WSB audio/weights in public repo; sanitized reports only
