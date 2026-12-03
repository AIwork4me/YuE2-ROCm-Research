# C13 Rights & Publication Blockers

- Schema: `rc73c1/rights_and_publication_blockers/1`
- Date: 2026-12-03
- Status: **BLOCKED_RIGHTS_CLEARANCE (G49/G50)** — no authenticated owner/legal disposition exists
- Boundary: this document records identities, counts, risk classes and safe references ONLY; restricted content is never reproduced here.

## 1. Open items (inherited from RC7.3-B/RC7.3-C, unchanged)

| Item | Identity | Risk class | Disposition required |
|---|---|---|---|
| Five historical restricted-content blobs | reachable in Git history (disclosed by the RC7.2 security review; NOT reproduced or re-hashed here) | benchmark-derived restricted text | owner rights disposition (keep / rewrite history with owner authorization / accept) |
| One text-bearing window | `reports/w7900_rc7_2/FINAL_REPORT_ZH.md` (present since `1cf5837`) | restricted benchmark lyrics fragment | owner redaction decision with history-rewrite authorization, or acceptance |
| Current HEAD public content | fresh key-scan clean (CI `public_evidence_guard` + `evidence_lyrics_detector`, both green at the candidate HEAD) | none found | none |

## 2. Constraints honoured this session

- No Git history rewrite; no force-push; no visibility change; no deletion of historical research data.
- No restricted text uploaded; no restricted raw data copied into public reports.
- New RC7.3-C.1 evidence uses only numbers, synthetic diagnostics and hash identities.

## 3. Required owner action (see C13_OWNER_ACTION_PACKAGE.md)

1. Decide the disposition of the five historical blobs (the safe references are in the RC7.2 security review records).
2. Decide the disposition of the single text-bearing window in the historical RC7.2 final report.
3. Record the decision through an authenticated channel (live GitHub record by the owner account bound to the candidate SHA, or a legal instrument).
Until then: **G49/G50 = BLOCKED_RIGHTS_CLEARANCE**; release scopes C (product) and D (publication) remain blocked.
