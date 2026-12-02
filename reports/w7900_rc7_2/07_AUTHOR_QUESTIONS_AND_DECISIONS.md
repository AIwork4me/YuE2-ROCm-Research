# RC7.2 — Author Questions & Decisions Log

Open questions sent with 07_AUTHOR_REVIEW_PACKAGE_EN.md (2026-12-02).
Status tracking only — no answer has been received yet; nothing here is
a confirmed author statement.

| # | Question | Why it matters | Status | Impact if answered |
|---|---|---|---|---|
| Q1 | Q3O judge audio input semantics: full song (vLLM behavior) or windowed? | We fixed a 30 s HF-processor truncation; corrected arm raises 4.363 → ~4.6+ (running) | ASKED | Confirms the corrected arm is the right caliber for the scoreboard |
| Q2 | Did the paper's PER run include ASR-empty/pathological candidates? | Our 8.702% includes one unrescuable prompt (wsb_120); paper 8.44% caliber unknown | ASKED | Same-caliber comparison of the +0.26 pp residual |
| Q3 | Official MoE top-k tie-break on CUDA vLLM | We use lowest-expert-index; 21–24% boundary-tie rate on routed slots | ASKED | Closes the residual engine-difference disclosure |
| Q4 | Official reference audio (subset) for same-audio CUDA judge comparison | Enables the decisive 2×2 audio×judge factorial | ASKED (BLOCKED without CUDA host or audio) | Converts NOT_ESTABLISHED into measured judge effect |
| Q5 | Permission to submit the truncation caveat upstream (WSB evaluator README) | Public-good disclosure for HF re-implementations | ASKED | Upstream contribution path |
| Q6 | Author SGLang reference Q3O value | The author SGLang table has no Q3O; we cannot align to an unpublished number | NOTED | Removes ambiguity in "author reference" row |

Decision record: none taken yet. All external acceptance remains
NOT_SUBMITTED / BLOCKED_EXTERNAL; no author statement is claimed.
