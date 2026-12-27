# Public evidence guard — historical findings and remediation plan

Mission YuE2 INT8 1.6-Q-R2, 2026-12-27. Context: `scripts/public_evidence_guard.py` (CI step "Public evidence
guard", workflow `yue2-int8-blog-cpu`) scans every tracked JSON/JSONL for blocked field names (`target`,
`title`, `lyrics`, `reference_lyrics`, `prompt_text`, `transcript`, …) and refuses invalid structured
evidence. The base branch of PR #59 (`validation/yue2-int8-v15-final-qualification`, `452b5c3`) already
reports **11 059** findings; at the review baseline `0876004` the PR head reported **11 061**.

## This PR: the +2 are fixed (11 061 → 11 059, i.e. back to the base count; dir F now contributes 0)

| file (dir F) | finding | fix |
|---|---|---|
| `analysis/bandwidth/gpu_counters.json` | `invalid structured evidence: JSONDecodeError` — UTF-8 BOM (`EF BB BF`) written by PowerShell `Set-Content -Encoding UTF8` | rewritten as UTF-8 without BOM (bytes verified, JSON re-parsed) |
| `analysis/bandwidth/windows_environment.json` | same | same |

Verified by running the guard's `inspect_file()` over every JSON/JSONL in dir F: **0 findings** (was 2).
Rule going forward: PowerShell samplers must write UTF-8 without BOM (`[IO.File]::AppendAllText` with
`UTF8Encoding($false)`); Windows `Path.write_text`/Write-tool output is LF-normalised before commit.

The checker was **not** weakened, no sensitive-field rule was relaxed, and no historical evidence was
deleted to obtain this result.

## Historical 11 059 findings (base branch, pre-dating this PR) — listed separately, not addressed here

These live in the historical evidence trees that this PR does not touch (`evidence/`, `reports/`,
`research/yue2-int8-blog/qualification-v1.1/execution-v1.[1-5]/…`, checkpoints, evaluator audit dumps).
The guard's own header states the scope honestly: *"Historical objects, prose, CSV, binaries and unknown
field names require separate rights review."* Typical blocked field classes in those files:

1. **Evaluator inputs/outputs carrying creative content**: `target`, `reference_lyrics`, `lyrics`,
   `title`, `prompt_text`, `generation_prompt`, `tags_full`, `style_target`, `control_prompt` — the
   YuE2 generation targets and the judge transcripts (`asr_text`, `transcript`, `text`) in per-song ledgers,
   `evidence/per_song.jsonl`-style artifacts and checkpoint JSONs.
2. **Historical cross-device ledgers**: `execution-v1.3/…/metric_results_B.jsonl` and the v1.5
   `Q3O_AUDIO_TRANSFER_MANIFEST.csv` neighbours carry `target` blocks (control prompts, style tags).
3. **Private path leakage** in older run receipts (`/home/<user>`, `/mnt/c/Users/<user>`).

### Remediation plan (proposed; each step is a separate PR with its own review; none is a checker change)

| step | action | guardrail |
|---|---|---|
| R1 | Inventory: run the guard on `main`, group the 11 059 findings by file and field class; publish the inventory (file, field, count — never values) | no content is printed; inventory is metadata only |
| R2 | **Redact-in-place with provenance**: for each historical JSON/JSONL with lyric/target/transcript fields, replace the value by `sha256(value)` + length, keep every numeric score/hash/timing untouched, add `"redacted_fields": [...]` and a `REDACTION_MANIFEST.json` mapping file → sha256(before) → sha256(after) | scientific numbers preserved byte-for-byte; original bytes remain recoverable from Git history for maintainers with rights clearance; nothing is deleted |
| R3 | **Move raw evaluator artifacts out of the public tree**: files that are 100 % raw judge I/O (`evidence/per_song.jsonl`-like) go to the `NOT_PUBLIC` set only with an explicit maintainers' sign-off recorded in the PR, or are replaced by their redacted projection | `NOT_PUBLIC` additions require sign-off; the FORBIDDEN set is never narrowed |
| R4 | **Alias private paths** in historical receipts (`/home/<name>` → `<user>`), as already done in dir F | mechanical, reviewable diff |
| R5 | Add a CI gate that **fails on any new finding relative to a committed baseline count** (`ratchet`), so the historical set can only shrink | a ratchet is stricter than today's behaviour, never looser |
| R6 | Close out: when the count reaches 0, remove the ratchet baseline so the guard is a hard pass again | — |

Until R1–R6 land, the base-branch count (11 059) remains a pre-existing red CI step that this PR neither
adds to nor can clear without touching historical evidence; this PR keeps its own contribution at 0.
