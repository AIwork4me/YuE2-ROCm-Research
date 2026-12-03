# RC7.2 M1 — Mutation Framework Repair: RCA of the Invalid 20/20 Verdict

## 1. Withdrawn verdict

RC7.1 reported **20/20 mutations killed** (13_INDEPENDENT_AUDIT_AND_MUTATION_RESULTS.json)
and derived `BENCHMARK_EVIDENCE_INTEGRITY_VERDICT = PASS (… 20/20 mutations
killed)` from it. That verdict is **withdrawn**:

> `MUTATION_ASSURANCE_INVALID_PENDING_REVALIDATION` — superseded by
> `reports/w7900_rc7_2/01_MUTATION_ASSURANCE_VERDICT.json`
> (RC7.2 revalidation: 31/31 KILLED, see §5).

The historical JSON is left byte-untouched; this report supersedes it.

## 2. Reproduced defects (RED evidence, live re-run on this host)

Re-running the RC7.1 harness as-is
(`scripts/rc71_independent_audit.py --mutate all`) reproduces the recorded
result exactly (`/data/yue2/rc72/experiments/m1_red_reproduction.json`):

* **14/20 mutations ended in harness exceptions** yet were counted
  `detected=true`: M01/M03/M08/M09/M17/M20 (FileNotFoundError — D01),
  M02/M14 (TypeError Path/dict — D02), M04/M12/M18 (TypeError list index —
  D03), M15/M19 (OSError "File name too long" — D04/D05), M10
  (FileNotFoundError request.json — D06/D07).
* **D10**: the catch-all `except Exception: results[name] =
  {"detected": True…}` (rc71_independent_audit.py:509-511) converted every
  harness bug into a "killed" mutation.
* **D09**: a pristine control (same copy, NO mutation) produces **384
  problems** ("encoding receipt missing" x384) counted as detections — the
  RC7.1 harness had **zero discriminating power**
  (m1_red_pristine_control.json).
* **D08**: M07's "detection" evidence was `cross_join: encoding receipt
  missing` — an artifact of the incomplete metadata-only copy, not the
  audio-swap mutation.
* **D11**: `--mutate <name>` computed `names` and never used it; all
  mutations ran regardless.

Genuine detections inside the old run were only M05/M06/M11/M16 (4/20);
even these were not distinguishable from the 384 baseline false problems.

## 3. Root causes (source-level)

1. `_mutate_receipt` received a full `Path` and re-joined
   `receipts/<cid>.json` (D01); `_mutate_metric` received a `dict`
   (D02); `_mutate_per_row` received a JSONL *string* (D03);
   `_mutate_q3o` probed `q3o/<cid>.json` flat files while the real layout
   is `q3o/receipts/<cid>/q3o.json` (D04) and also received a dict (D05).
2. `_copy_meta` never copied `songs/*/request.json` (D06), the `audio/`
   MP3+encoding tree (D07), so mutations and audits ran against an
   environment missing half the evidence chain.
3. The auditor v1 collected `audio_rehash_bad` but never appended it to
   `problems` (hash mismatch → PASS; M2 fix), checked only "identity
   count == 1" (all-None passes; NC01), and never verified identity
   against a trusted root.
4. No pristine baseline control (D09) and exception-as-detection (D10)
   made "killed" meaningless.

## 4. The repaired harness (RC7.2)

`scripts/rc72_mutation_harness.py` + `scripts/rc72_independent_audit.py`:

1. **Full-fidelity template copy** (real FLAC/MP3 bytes, all receipts,
   transcripts, manifests) — built once, audited as **pristine control:
   PASS, 0 problems** before any mutation runs.
2. Per mutation: fresh copy of the template → injection → **injection
   verified** (structural fingerprint of every touched file changed) →
   hardened audit → **expected violation code must be observed** →
   original tree re-hashed against the **frozen evidence manifest** for
   every touched path.
3. Legitimate outcomes: KILLED / SURVIVED / INVALID_TEST / HARNESS_ERROR /
   NOT_RUN. Exceptions are NEVER KILLED.
4. M07 split into M07a (receipt hash swap) and M07b (real audio file
   swap); negative controls N01–N10 added (all-identities-null, PER
   duplicate row, unknown prompt id, NaN/Inf/out-of-range scores,
   valid-score-wrong-audio, stale transcript receipt, missing MP3,
   wrong selection context).

## 5. Revalidation result (this host, 2026-12-02)

* Pristine control: PASS (0 problems).
* **M01–M20 (with M07a/M07b) + N01–N10: 31/31 KILLED**, each by its
  expected violation code, each with injection proof and
  original-evidence-unchanged proof.
* 0 original-evidence violations (frozen-manifest re-hash).

`MUTATION_ASSURANCE_VERDICT = PASS` (see 01_MUTATION_ASSURANCE_VERDICT.json
and 01_MUTATION_EXECUTION_MATRIX.json).

## 6. Interpretation

The RC7.1 *data* was never shown to be wrong — the v2 audit of the real
tree passes with 0 problems (M2). What was wrong was the *assurance
claim*: the mutation suite could not have detected any tamper. RC7.2
restores that assurance with a harness whose pristine control passes and
whose every mutation is killed by a named violation code.
