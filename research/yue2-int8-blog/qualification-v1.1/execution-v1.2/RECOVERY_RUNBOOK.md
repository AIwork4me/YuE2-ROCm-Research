# Recovery Runbook (execution-v1.2)

## One-command resume after container restart

Define the host environment file once (outside public Git), e.g.
`$YUE2_QUAL_STATE/env.sh`, exporting:

```
YUE2_QUAL_STATE, MODEL_ROOT, INT8_LINK_ROOT, SGLANG_REPO, FLASH_FLOAT_REPO,
TORCH_EXTENSIONS_DIR, WSB_EVAL_ROOT, WSB_MANIFEST, YUE2_UPSTREAM_SONG,
Q3O_MODEL_DIR, Q3O_EXPECTED_BYTES, PYTHONPATH
```

Then:

```bash
source "$YUE2_QUAL_STATE/env.sh"
bash scripts/full_campaign_status.sh
bash scripts/resume_full_campaign.sh        # detached, lock-protected
```

`resume_full_campaign.sh` verifies the recorded supervisor PID is dead, removes
only stale PID-style GPU locks whose owner is gone, and starts
`scripts/start_full_campaign.sh` (setsid + nohup + heartbeat verification).

## Environment reconstruction from public/verified inputs

1. Pinned code:
   - SGLang fork `5a105f0…` + `patches/0001-…patch`
   - flash-float-jit `ce4bdb5…` + `patches/0002-…patch`
   - Evaluator bundle `2026.09.09.2` (`bd550b36…`) extracted pristine and
     rebuilt with `scripts/rebuild_evaluator_rocm.sh` (all hash gates verifed).
2. Pinned weights (SHA-256 verified against `protocol/PREREGISTRATION.json`):
   YuE2-3B `1d55c42c…`, INT8 delta `20a95c25…`, YuE2-Vae `807ce9d5…`,
   YuE2-Vae-legacy `b6d28362…`.
3. Inputs (restricted, local only):
   `reproduction_manifest.jsonl` SHA-256 `859e5225…` and
   `upstream_song.json` SHA-256 `6b590fc4…`.
4. Q3O 30B frozen weights (`Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f79…`,
   24 files, 70,530,503,800 bytes): resumable chunked download into
   `Q3O_MODEL_DIR`; `LIVE_PROGRESS.md` reports percent; scoring waits until
   complete and SHA-checked.

## Host-specific platform adaptations (disclosed, queued in RECOVERY_LOG)

- ROCm/PyTorch build on this host (`torch 2.10.0+rocm7.2.4`) rejects
  `seqused_k` in `aten::_flash_attention_forward` (`mha_varlen_fwd: seqused_k
  must be nullopt`). `SGLANG_YUE2_ROCM_ATEN_FLASH=0` (default in the local
  checkout) selects the built-in sliced-SDPA eager decode path, which computes
  the same non-causal varlen attention with exact per-row effective length.
  Set `=1` only on a PyTorch build that supports GPU `seqused_k`.
- Missing optional `sgl_kernel` makes NAR use the Triton fallback; installing
  the ROCm `sgl_kernel` build restores the fast NAR path without protocol
  changes.

## Failure handling

- Every failure is appended to `FAILURE_LEDGER.jsonl` with sanitized reason,
  recovery action and status.
- Generation slot failures: `run_wsb_full.py` retries each slot up to 2 times;
  supervisor retries a failed batch, and quarantines the first slot of a batch
  after 3 consecutive no-progress batch failures while continuing other slots.
- Publisher network failure: local outbox and pending requests remain; the
  next cycle (or ≤30 min timer during generation) retries push + readback.
- Scoring failure: partial valid sub-results preserved; retried later; never
  fabricates values and never blocks generation.
