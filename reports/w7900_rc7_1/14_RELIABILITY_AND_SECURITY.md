# RC7.1 M12 — Reliability & Security

## 1. Runtime reliability (this session's physical evidence)

| Scenario | Evidence | Result |
|---|---|---|
| Server lifecycle under one GPU lock | every generation run (Mode F n=3, Mode C 80, pilots 80, campaign) | verified stop, port release, lock released on every exit (lifecycle receipts under logs/rws_*) |
| Cold start | Mode F/B3 cold + campaign first request | recorded per run; B3 cold = JIT pre-built at boot |
| Long continuous load | pilot B3 40 candidates 3.3 h wall; pilot A0 40 × 3.9 h; formal campaign 384 (multi-hour, monitored) | 0 crashes / 0 OOM / 0 illegal outputs |
| Mixed request lengths | Mode C (24-64 s songs) + WSB full campaign (~100-360 s songs) in one server boot | stable; VAE P95 1.1 s across all tile shapes (MIOpen FAST) |
| Kill mid-campaign + resume | pilot/campaign driver idempotent resume (candidate_complete + journal + receipts) | designed + exercised by the quarantine path; cross-run bundles are quarantined and regenerated (P0.1) |
| Disk guard | driver free-space check before each candidate | active (20 GiB threshold) |
| Evidence failure paths | D01-D10 negative tests + the three live defects this session (executor REPO bug, missing finalize, missing validate_audio_binding) | every failure produced a nonzero exit + receipt; no silent success observed |
| GPU identity binding | gpu_identity.py verify at every lifecycle start | GPU_EXECUTION_VERIFIED (UUID GPU-14588db1…, BDF 0000:03:00.0) in every run |

Live reliability defects found & fixed this session (all root-caused,
patched, regression-tested):
1. benchmark executor `NameError: REPO` (lifecycle propagated rc=1 —
   fail-closed held);
2. direct-curl flow never built the official candidate bundle
   (finalize step added to the request executor);
3. committed `rc5_score_transcripts.py` called a `validate_audio_binding`
   that was never defined (same hole in RC6.1's committed copy) — defined
   with the receipt-documented semantics;
4. uv install of the frozen evaluator venvs stalls behind the egress
   proxy (30 s default HTTP timeout) — rerun with UV_HTTP_TIMEOUT;
5. vLLM PyPI wheel is CUDA-only and the AMD wheel index is proxy-blocked —
   vLLM 0.19.1 built from source for ROCm (documented in M5);
6. RC7's manual GEMV link fix (libamdhip64.so symlink) was undocumented —
   published as installer step (caught by the fresh-clone generation test).

## 2. Public evidence security

Working-tree gates re-run after every commit in this session:

- `scripts/evidence_lyrics_detector.py` — PASS (775 tracked files,
  tier1+tier2; ground truth = frozen licensed manifest, 1813 windows).
- `scripts/public_evidence_guard.py` — PASS.
- `scripts/verify_numeric_receipt_integrity.py` — PASS (redaction-era
  numeric receipts unchanged).

RC7.1 additions to the security model:

- This session's restricted-data handling: WSB titles were removed from
  the pilot selection file (found by the detector, fixed before commit);
  the original RC7.1 testset lyrics (authored for this repo) are published
  under an exact-byte allowlist exemption
  (examples/rc71_modeC/ORIGINAL_CONTENT.sha256): any edit to those files
  invalidates the exemption and re-triggers the full scan, and the tier-2
  real-lyric fingerprint scan ALWAYS applies to them (verified: zero
  matches against the 1813 ground-truth windows).
- No ASR transcripts, reference lyrics, full songs, model weights, tokens,
  private endpoints or host identities are committed; evaluation outputs
  referenced in reports carry hashes only.
- Historical git objects: not rewritten (owner authorization required for
  history cleanup — PR #20's redaction state remains as documented in RC7;
  no force-push performed this mission).

## 3. Boundary disclosures

- Same-host fresh-clone success does not establish third-party-host
  reproduction (network-restricted proxy paths are documented per step).
- The evaluator ROCm torch-family substitution is receipt-recorded on
  every worker run (WSB_ROCM_TORCH_OVERRIDE=1).
