# RC7.2 M2 — Independent Audit Hardening: False-PASS Paths Closed

## 1. Auditor v1 false-PASS paths (all reproduced, all fixed in v2)

`scripts/rc72_independent_audit.py` supersedes `scripts/rc71_independent_audit.py`.
Every gap from the mission's M2.1 checklist was verified in the v1 source
and is closed in v2:

| # | v1 behavior | v2 fix (violation code) |
|---|---|---|
| 1 | `audio_rehash_bad` collected but never appended to `problems` — hash mismatch still PASSed | `AUDIO_HASH_MISMATCH` is a problem (FAIL) |
| 2 | "identity count == 1" only — any single wrong identity passed | identity must EQUAL the trusted root value → `GENERATION_IDENTITY_MISMATCH` |
| 3 | all-None identities → single-element set → PASS | `GENERATION_IDENTITY_MISSING` (NC01 kills this path) |
| 4 | GPU UUID never validated | `GPU_RECEIPT_MISSING` / `GPU_IDENTITY_MISMATCH` (live rocm-smi binding) |
| 5 | no runtime tree/model/run_id checks | `RUNTIME_IDENTITY_MISMATCH` / `MODEL_IDENTITY_MISMATCH` / `CAMPAIGN_IDENTITY_MISMATCH` |
| 6 | no expected-candidate-set check | full 384-id contract → `MISSING_CANDIDATE` / `UNKNOWN_CANDIDATE` |
| 7 | no PER row uniqueness | `PER_DUPLICATE_ROW` |
| 8 | metric receipts only counted | per-receipt `result_sha256` tamper check + recompute → `SCORING_RECEIPT_TAMPERED` |
| 9 | Q3O: only "score exists & count" | identity binding, frozen-weight hash, range, status, dims → `Q3O_*`, `OUT_OF_RANGE_Q3O`, `JUDGE_IDENTITY_MISSING` |
| 10 | NaN/Inf risk | `PER_NONFINITE` / `NAN_SCORE` / `INF_SCORE` (exception-safe hashing) |
| 11 | cross_join compared declared hashes only | actual MP3 bytes re-hashed → `MP3_HASH_MISMATCH` / `MISSING_ACTUAL_MP3` |
| 12 | (full_generation_audit) not re-derived here | v2 recomputes from raw receipts; summary cross-checked → `AGGREGATE_TAMPERED` |
| 13 | FULL_AUDIT_PASS could rely on declared summaries | v2 never trusts a summary: everything recomputed |
| 14 | transcript receipts unbound | `STALE_TRANSCRIPT_RECEIPT`, `TRANSCRIPT_RECEIPT_MISSING` |

## 2. Trusted root (02_TRUSTED_ROOT_MANIFEST.json)

Receipts are no longer self-validating: a root manifest binds every layer
to an independent source — frozen generation identity (written before the
campaign), WSB bundle prompts.jsonl (byte re-hashed), live GPU probe,
model-file hashes re-hashed, evaluator bundle release.json, Q3O judge
identity (15 model shards content-hashed), the uniform PER scoring
identity, per-metric environment receipts, and the selected-manifest hash.
`live_ok = true` at build time; the auditor refuses to PASS receipts that
disagree with the root.

## 3. Full-campaign re-audit of the REAL tree (not a copy)

`02_FULL_GENERATION_REAUDIT.json` + `02_FULL_EVALUATOR_REAUDIT.json`:

* **ALL sections PASS, 0 problems.**
* 384/384 receipts: candidate-id contract exact, seeds official,
  single generation identity == frozen `7b931087…`, runtime tree
  `a6bfc249…`, model `1d55c42c…`, GPU UUID == live hardware, run_id bound.
* 384/384 FLACs re-hashed AND decoded (finite PCM, 48 kHz stereo matching
  receipts, durations within 0.5 s of receipts).
* 384/384 official MP3s re-hashed; FLAC→MP3→PER-row chain closed through
  encoding receipts (`cross_join` PASS).
* PER: 384 unique rows, arithmetic verified, 4/4 repeats, uniform engine
  identity; **full-384 micro 13.535146%** (RC7.1 published 13.535%).
* Selection: 192/192 re-derived with the official ordering key.
* Metrics: recomputed from raw receipts — SongBench 6.74099,
  MuLan 0.507012, AMC 0.407567; summaries match recomputation.
* Q3O: 192/192 receipts, identity == run identity doc, frozen-weight
  hashes verified, mean 4.363322.

**All five recomputed values are identical to the RC7.1 published
scoreboard (RECOMPUTED_MATCH).**

## 4. Verdict

* `INDEPENDENT_AUDIT_TRUST_VERDICT = PASS`
* `FULL_GENERATION_EVIDENCE_VERDICT = PASS`
* `FIVE_METRIC_EVIDENCE_VERDICT = PASS` (evidence chain; scientific
  equivalence to the official evaluator is M3/M4/M5 scope — the Q3O
  judge's 30 s audio-truncation defect found in M3 does NOT invalidate
  the receipts' integrity; it changes their *interpretation*, handled by
  the RC7.2 corrected arm.)

## 5. Honest scope statement

A local audit proves the evidence chain is internally consistent and
bound to frozen identities, weights and hardware. It does not observe
historical GPU computations step-by-step, and it does not establish
numerical equivalence to the official CUDA evaluator.
