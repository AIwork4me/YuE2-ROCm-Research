# C13 Owner Action Package

- Schema: `rc73c1/owner_action_package/1`
- Date: 2026-12-03
- Purpose: the concrete, bounded set of actions only the repository owner / rights holder can execute to unblock the remaining release scopes. Every action is recorded through an authenticated channel (live GitHub record by the owner account bound to the candidate SHA); no action is simulated by this mission.

## Action 1 — Rights disposition (unblocks G49/G50; scopes C and D)

Decide the disposition of:
1. The five historical restricted-content blobs reachable in Git history (identities and safe references are in the RC7.2 security-review records; nothing is reproduced here).
2. The single text-bearing window in `reports/w7900_rc7_2/FINAL_REPORT_ZH.md` (present since `1cf5837`).

Options per item (owner choice):
- **KEEP** (accept the exposure under the current repository visibility, recorded as an accepted risk);
- **REWRITE** (owner-authorized history rewrite + force-push of the affected refs — requires re-running the full frozen-evidence verification afterwards because ref identities change);
- **REDACT-THEN-REWRITE** for the report window.

Record the decision as a live PR review/comment on PR #27 bound to the candidate commit SHA. Until recorded: `G49/G50 = BLOCKED_RIGHTS_CLEARANCE`.

## Action 2 — Scope waiver policy (optional; scope C duration control)

G46 (reliable 40 s duration control) is a scientific FAIL (1/40) and stays FAIL. If the owner decides a stable product may ship WITHOUT duration control, record an OWNER_SCOPE_WAIVER through a live PR review/comment bound to the candidate SHA stating scope, rationale, failure conditions and the candidate identity. The engine (`rc73c1_semantic_gates.py`) accepts only waivers that verify through `rc73c1_approvals.verify_record == VERIFIED`. A local JSON never qualifies.

## Action 3 — Third-party acceptance introductions (unblocks G53/G54/G55)

- Establish the YuE2 authors' authoritative GitHub identities through a trusted introduction, then add them to `C13_TRUSTED_IDENTITIES.json` with stable numeric user ids and the `YUE2_AUTHOR_ACCEPTANCE` authority.
- Establish an authenticated AMD engineering/publication channel and add the authorised identities with the corresponding authority classes.

No trusted channel exists today; G53/G54/G55 remain `PENDING_AUTHENTICATED_EXTERNAL_APPROVAL`. The repository owner account can never approve these classes.

## Action 4 — Independent reproduction commissioning (unblocks G47/G48; scope C)

Hand the reproduction package (RC7.2 reproduction package + RC7.3-C.1 C14 lock manifests) to a second physical host operator and an independent human developer. Their execution receipts (bound to a candidate SHA and their device identity) would satisfy G47/G48. Same-host or same-operator evidence can never satisfy these gates (engine-enforced via the GPU unique-id identity check).

## Boundary

This package contains only identities, counts, risk classes and safe references. No restricted content, no credentials, no model weights. The public repository stays as-is; no history rewrite, visibility change or data deletion was performed by this mission.
