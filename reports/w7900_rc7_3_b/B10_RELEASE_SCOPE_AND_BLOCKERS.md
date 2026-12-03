# B10 — Release Scope & Blockers (RC7.3-B)

## Release scope (explicit, owner-approvable)

**Candidate verdict: `RC73_DEVELOPER_REFERENCE_CONDITIONAL_READY`** — a
developer-reference release for the single-host W7900 ROCm stack, with the
following EXPLICIT scope boundary:

- **Included claims** (each backed by executed evidence in this tree):
  frozen-evidence integrity (83,390/83,390), full raw-evidence re-audit and
  five-metric recomputation, mutation assurance (31/31 re-executed), Q3O
  processor correctness + corrected full-audio arm physical reproducibility
  (token-identical), fresh-workspace evaluator installation and physical
  five-metric pilot, PER anomaly mechanism closure, active cancellation +
  unfinished-slot resume (generation and evaluator), versioned
  evidence-derived release gate ledger, same-host developer reproducibility.
- **EXCLUDED by scope (G46 FAIL retained)**: reliable duration control
  (1/40 historical contract). No capability claim; the README and gate
  ledger keep the failure visible.

## Unresolved blockers

| Class | Gate | Blocker | Owner action needed |
|---|---|---|---|
| Technical | G46 | duration-control contract FAIL | separate authorized investigation if the capability is ever required |
| Hardware/external | G21, G23, G32 | no authorized CUDA host for official Q3O/PER cross-engine cells | external task packages prepared (RC7.2 author runbooks, B04 reproducer) |
| Independent | G47, G48 | no second host, no independent human operator | external reproduction task package (RC7.2) |
| Rights | G49, G50 | five historical restricted-content blobs reachable; one text-bearing window in the historical RC7.2 final report (ground-truth tier, licensed host only) | owner rights disposition; possible history rewrite needs explicit owner authorization (no force-push done) |
| Acceptance | G53, G54, G55 | author/AMD acceptance and publication approval not submitted | PREPARED_NOT_SUBMITTED packages |
| CI | G56 | ledger binds the last CI-verified content commit; the final head's checks must be verified post-push (PR check record) | verify PR checks at head after the final push |

## Ledger mechanics

- Generator: `scripts/rc73_gate_ledger.py` — all 57 statuses derived from
  evidence artifacts; the historical `rc72_gate_ledger.py` is preserved
  untouched.
- Negative-control battery: 21/21 pass
  (`tests/test_rc73_gate_ledger_negative.py`); the generator rejects missing,
  corrupted, tampered, stale and self-asserted evidence in every required
  class (B10.1).
- G57 derivation: CONDITIONAL_READY only because G46 is the single FAIL and
  the scope explicitly excludes duration control; any other mandatory FAIL
  blocks the release outright (proven by the negative controls).
