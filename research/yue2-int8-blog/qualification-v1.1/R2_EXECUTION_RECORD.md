# MISSION YuE2 INT8 1.1-R2 — Execution and Correction Record

Recorded: 2026-12-23 (UTC). This file records the R2 takeover requirements,
acceptance criteria, observed baseline state, deviations, and correction
versions. The frozen protocol (`protocol/PREREGISTRATION.json`) and its
SHA-256 (`ec8c5902d7738d6f2bb1d7496815df1d8de4882a3423364d170e98685305cf39`)
are not modified. Old public results remain in their original commits and
files; every correction below is additive and separately versioned.

## Baseline reviewed

- Branch: `validation/yue2-int8-blog-w7900`, Draft PR #55.
- Review baseline commit: `f7973bb1d23dca309a3de1e60faec83ec601eb11`.
- Last data commit: `91750537372592373c9136cea22f38c84d3c0564`.
- At takeover the public tree contained 5/768 WSB candidates, 20 diagnostic
  ASR repeats, 20 diagnostic four-metric results, 0 Q3O results, 93/93
  mechanism slots, and one provisional selected pair per arm (p183).
- Real host state inspected at takeover: W7900D gfx1100 GPU present and idle
  (no live YuE2/vLLM/ASR evaluator process); the local state volume
  retained all 5 accepted candidates and the incomplete `A_p187_c1.partial`
  directory from an interrupted request.
- Last generation attempt was stopped between `A_p187_c1` and the next slot;
  no container/exit-code record proves why the predecessor session ended.
  Cause of that stop is recorded as `UNKNOWN`, not reconstructed from code
  defects found later.

## R2 top-level questions and acceptance

1. **INT8 hardware instruction verification.** Extract the actual loaded GPU
   code object from the deployed extension, inspect AMDGPU ELF target and
   features, disassemble the exact dispatched symbol, correlate source,
   static ISA, real dispatch and executed-opcode layers. Confirm DOT4 and
   WMMA separately. If the formal main path has no WMMA, independently test
   WMMA signed-int8 hardware capability and benchmark it against DOT4 at the
   real K/N shapes. Static instruction counts, kernel launches and dynamic
   instruction counts remain separate columns.
2. **Actual end-to-end gain.** Report BF16 (A), author original INT8/Python
   activation quantization (R), and AMD fused INT8 (B) separately for raw
   GEMV, full linear layer, AR, end-to-end fixed trajectory, full songs and
   full WildSongBench. Report raw seconds, speed-up, percent time reduction,
   absolute saving and 95% intervals. A/B is the primary conclusion; R/B is
   the fused-quantization contribution. Neither is attributed to one
   instruction without a controlled single-variable experiment.
3. **Music quality.** Full formal target is 768 candidates, 3,072 native ASR
   repeats, 3,840 extended metric results, 1,920 selected-subset results,
   with PER, SongBench, MuQ-MuLan, AllMusicCaps and Q3O, 95% paired
   prompt-stratified bootstrap intervals and pre-registered non-inferiority.
   Diagnostics are never mixed into the primary table. Missing data stays
   `PENDING`; no zero filling or substitution.

## Recording/engineering fixes versioned in this round

- `R2.1` (this correction series, reported separately from formal scores):
  strict plan-key/zero-padding binding in `collect_scores.py`; fail-closed
  scoring orchestration and failure ledger in `score_and_collect.py`;
  `--resume` acceptance for mechanism entry; batch-vs-cumulative count and
  crash-reconciliation fix for WSB generation; strict validator/recompute
  metric intersections and joint-PASS guard; publisher/outbox and remote
  readback verification; expanded fault-injection regression tests.
- No change to model math, seeds, budgets, sampling, VAE, selection rule,
  evaluator identity or the frozen 768-slot roster is made in R2.1.

## Observed causes and corrections (not inferred as predecessor stop cause)

| Finding | Evidence | Correction/batch |
|---|---|---|
| `collect_scores.py` emitted un-padded slot IDs (`p59`) while plan uses 3 digits (`p059`) | old source plus plan `wsb_slots.csv` | R2.1 plan-keyed lookup, explicit 3-digit round-trip tests |
| `score_and_collect.py` ignored non-zero evaluator exits and could return 0 with partial/empty output | old source | R2.1 fail ledger, expected-file checks, `PARTIAL`/non-zero propagation |
| `resume.sh mechanism` forwarded `--resume` to an argparse without that option | old scripts | R2.1 accepts and records resume flag |
| WSB promoted directory before `public_record.json`/ledger commit | old `run_wsb_full.py` | R2.1 startup reconciliation + atomic ledger/outbox ordering |
| Validator did not require five complete metric pairs for joint non-inferiority | old `bootstrap_paired.py`/`validate_public.py` | R2.1 strict per-metric intersections and refusal to PASS incomplete |

## Current execution status (updated by each checkpoint)

See `STATUS.json` and `SCOREBOARD.md`. Every remote data commit is read back
from the GitHub branch by fixed SHA; local commits are never called uploaded.

R2 evidence checkpoint:
- ISA/WMMA: actual loaded B extension `2d10ce…` (extracted gfx1100 code object
  `fb5f8f…`) has 16 static `v_dot4_i32_i8` and 0 WMMA in the dispatched
  `gemv_int8_block_kernel`; fresh A/R/B HTTP traces with registry/hash capture
  reproduce 0/16500/16500 INT8 GEMV and 0/0/10900 fused-quant launch counts.
  Signed INT8 WMMA hardware test matched CPU int32 exactly on boundaries and
  random inputs; padded M=1 WMMA was 230–596% slower than DOT4 with 93.75%
  wasted compute. No PC-level dynamic instruction trace exists; executed
  opcode is path-inferred and dynamic instruction count is UNVERIFIED.
- Performance: controlled same-shape layer bench completed for four real
  (N,K) shapes with rotating interleaved event timing; single GEMV A/B
  1.28–1.48×, full linear A/B 0.76–1.33× after activation-quantization
  overhead; mechanism A/B fixed 1024 ODE32 1.091×
  over sums (8.34% time reduction, 23.37 s saved over 10 requests), natural
  full-budget 1.006× over sums; paired full-song partial evidence and CI are
  in `evidence/performance/r2_performance_report.json`. Independent in-plan
  confirmation pilot M01/M02 (6/93 slots, exact A→R→B / B→R→A order, fresh
  server per slot, warmup and hardware samples) reproduced A/B ≈1.089–1.092×;
  full 93-slot confirmation remains pending.
- Quality: public scoring tables contain the first newly generated lower-index
  `p059` A/B candidates and old 5 candidates; all four non-Q3O metrics and
  four real ASR repeats per scored candidate are present; Q3O remains blocked
  by 24 missing frozen model files totaling 70,530,503,800 bytes. Native vLLM
  PER primary environment is still not rebuilt; current PER receipts are the
  disclosed frozen-evaluator Transformers ROCm fallback. Full denominators
  remain incomplete, so FINAL gates stay PARTIAL/BLOCKED and joint
  non-inferiority stays INCOMPLETE (never PASS).

## Unique resume command

```bash
# Shell variables below are host-local placeholders; set them to the actual
# mounted directories on the W7900D host (values are intentionally not public).
export YUE2_QUAL_STATE="<state-volume>/qualification"
export SGLANG_REPO="<runtime-checkout>/sglang-yue2"
export FLASH_FLOAT_REPO="<runtime-checkout>/flash-float-jit-kernels"
export MODEL_ROOT="<model-volume>/models"
export INT8_LINK_ROOT="<model-volume>/models_int8"
export TORCH_EXTENSIONS_DIR="<runtime-checkout>/torch_extensions"
export WSB_EVAL_ROOT="<evaluator-volume>/wsb_eval_rocm"
export WSB_MANIFEST="<state-volume>/qualification/inputs/reproduction_manifest.jsonl"
export YUE2_UPSTREAM_SONG="<state-volume>/qualification/inputs/upstream_song.json"
bash research/yue2-int8-blog/qualification-v1.1/resume.sh all
```
