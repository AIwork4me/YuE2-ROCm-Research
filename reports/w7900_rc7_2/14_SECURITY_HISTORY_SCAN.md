# RC7.2 M8.1 — Git History Security Scan (PR #22 Reachable Objects)

## 1. Scan scope and method

* All 243 commits reachable from `mission/rc7-1-performance-quality-closure`
  (HEAD `1a028fb`) but not from `origin/main` — 1,153 distinct blobs.
* Tier-1 restricted-content probe: 192 distinct 60-byte lyric windows from
  the licensed frozen `reproduction_manifest.jsonl` (ground truth), matched
  against every text blob (`json/jsonl/md/csv/txt`).
* Credential patterns (GitHub/HF/AWS tokens, private keys) over all blobs.
* Large-blob check (model weights) over all blobs.
* Working tree: `scripts/public_evidence_guard.py` + full HEAD-tree blob
  scan (544 text blobs).

## 2. Results

* **Working tree / HEAD tree: 0 hits** (clean; guard PASS).
* **Credential patterns: 0 hits.**
* **Blobs > 100 MB: 0** (no model weights in history).
* **Historical restricted-content blobs: 5** (lyrics of licensed WSB
  prompts in pre-redaction form, all removed/redacted in later commits but
  still reachable through historical commits):

| blob | path | carrying commits | risk | current state |
|---|---|---|---|---|
| `f0116133fdad…` | reports/developer_reference/rc6_1/04_Q3O_CORRECTED_SELECTION_MANIFEST.json | b2d98c7556..54072b1ca7 (5) | WSB lyric fields pre-redaction | redacted at HEAD by 15fc2cd |
| `77510e647f4b…` | evidence/evaluator_audit/per_runB_10candidates.jsonl | 9d77f5ea23..fee027d5a2 (77, side-branch topology) | raw per-song evaluator text | redacted at HEAD by 4dc29f0/5f1e892 |
| `32a0cf6d3095…` | evidence/evaluator_audit/per_runC_10candidates_repeat.jsonl | 9d77f5ea23..fee027d5a2 (77) | same | same |
| `5ea422cfd2e5…` | evidence/per_song.jsonl | 9d77f5ea23..fee027d5a2 (77) | same | removed at HEAD |
| `3647a6f6a1dd…` | evidence/publication/armB_campaign/per_song_redacted.jsonl | 81c4e0287a..fee027d5a2 (44) | "redacted" export still carried lyric windows | quarantined at HEAD by 65edc4e |

## 3. Exposure assessment

* The repository is public; anyone with the remote URL can fetch these
  historical objects (`git cat-file`), exposing licensed WSB reference
  lyrics for 10-candidate evaluator-audit extracts and one historical
  selection manifest.
* No credentials, private endpoints, host-specific secrets, or model
  weights were found in any reachable object.
* RC7.2 reports do not copy any restricted text into new files (guard
  re-run on the new reports: PASS).

## 4. Remediation options

1. **History rewrite (filter-repo / BFG) removing the 5 blobs** — requires
   force-push and coordinated re-clones: **BLOCKED_OWNER_AUTHORIZATION**
   (the mission forbids unauthorized history rewrite; PR #22 chain and all
   descendant worktrees would be invalidated).
2. **Accept disclosed risk** (current default): working tree clean,
   historical exposure documented here, license-sensitive material
   limited to lyric text of a benchmark whose prompts dataset card is
   itself public on HuggingFace (prompts.jsonl is a public download;
   `reproduction_manifest.jsonl` with lyrics is licensed-restricted).
3. Owner may additionally request GitHub support to purge cached objects
   post-rewrite.

## 5. Verdict

`SECURITY_AND_LICENSE_VERDICT = PASS_WITH_DISCLOSED_HISTORY_FINDINGS` —
current tree clean, zero credentials/weights exposure; five historical
lyric-bearing blobs documented; history rewrite pending owner
authorization (BLOCKED_OWNER_AUTHORIZATION, not silently executed).
