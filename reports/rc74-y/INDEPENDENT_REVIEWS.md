# Independent Review Record (four roles)

Scope: internal adversarial review by separate role checklists. This is **not**
an external third-party review; external sign-off remains a release gate.

## Reviewer A — Scientific Correctness

* Confirms the pilot pre-registration was written before generation/scoring and
  chosen prompt rule is deterministic (shortest/longest lyrics per language).
* Rejects any population non-inferiority claim: n=4 prompts, extreme selection.
* Confirms S0/S3 paired deltas are zero only because audio is byte-identical;
  this validates neutrality of the three optimizations, not musical quality.
* Flags: Q3O selected means are within the pilot margin (−0.099), but MuLan,
  AllMusicCaps and PER fail the absolute pilot margins. These must stay in the
  final report as descriptive negative results.
* Flags: duration analysis on historical armA is exploratory/retrospective,
  not a fresh holdout; the holdout is prompt-grouped but historical.
* Confirms G30 causal chain is NOT established for B4-Graph and that this does
  not block B4-Safe, whose divergence is exactly zero.

## Reviewer B — ROCm Engineering

* Confirmed physical evidence: W7900D unique ID `0xb06d0be3ca5604d6`, gfx1100,
  HIP 7.14.60850, torch 2.12 generation / 2.10 evaluator, real GPU kernels.
* Reproduction caught two runtime bugs: unsupported `cfg_scale` on the HTTP
  API (fixed by omitting it; finalize materializes official 1.0) and
  `renameat2(RENAME_NOREPLACE)` returning EINVAL on NFS (fixed with a
  capability-based receipted two-phase commit; fail-closed on error).
* Confirmed Q3O 30B fits 48 GB only with hybrid expert streaming; peak 44.26
  GiB, full audio, no truncation.
* Rejects the claim that the author's published multipliers apply here; only
  rows1 and fused projections were measured in a matched A/B.
* Open: no rocprofv3 kernel trace in this pass; no second host.

## Reviewer C — Evaluator Correctness

* Confirmed byte-exact bundle recovery (`bd550b36…`, release 2026.09.09.2),
  104/104 code hashes and 175/175 assets verified.
* Confirmed the ROCm patch chain hashes: wsb_eval `efb89042…`,
  eval_worker `8482d261…` (includes batch-1 fix), scoring math untouched.
* Found the frozen `verify_result` does not recompute the request/config/
  weights identity; a tampered result identity is accepted by the official
  verifier. Campaign wrapper recomputes it and rejects. Disclosed.
* Found the qwen_asr batched transformers path on gfx1100 caps every repeat at
  4096 tokens (32/32), collapsing PER to 49.88%; patch 0011 forces batch 1.
  After the fix, 1/8 candidates still has 4/4 capped repeats and one has 4/4
  empty transcripts; these are retained, not filtered.
* Q3O independent-process repeatability: the same four selected songs scored
  identically in the 4-song and 8-song runs.
* Open: no NVIDIA CUDA/vLLM equivalence run for PER/Q3O; absolute MuLan/AMC
  gaps are not explained by a matched per-prompt reference.

## Reviewer D — Release & Evidence Governance

* Evidence root `/workspace/rc74y_evidence` is NFS-backed (NFSv4.1) and
  contains dataset tar, prompts, manifests, pilot audio/artifacts, scores,
  qualification receipts and restore-drill receipts.
* Confirmed no historical score is presented as a new measurement; official
  references are labelled separately.
* Confirmed failed rounds are preserved (`soak_basic` v1, v2 stopped) and new
  rounds are separate (`v3`).
* Licence: evaluator third-party notices retained; dataset card declares no
  explicit licence, and generated audio/weights are not redistributed; rights
  confirmation remains with the project owner.
* Open: extended 100-request soak, cancellation/timeout matrix, second-host
  reproduction and external independent review were not completed.

## Findings raised and fixed in this pass

F-01 cfg_scale 400; F-02 NFS renameat2; F-03 Python asset download blocked;
F-04 silent verifier path bug in run_wsb; F-05 SIGTERM port race;
E-01 identity-tamper verifier gap; E-02 ASR batch-8 truncation. All are in
`campaign/rc74-y/FAILURE_RCA_LEDGER.jsonl` and the evaluator reconciliation
reports. None was hidden.
