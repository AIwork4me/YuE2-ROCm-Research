# C15 — Q3O processor current-version runtime regression (B04)

Status: COMPLETE. Historical defect reproduced on legacy; fix verified at
runtime on mid and current versions. No upstream issue needed (fix confirmed
real; C06's "do not submit the historical mislabel as current" holds).

## Question

Does the current Transformers Qwen3OmniMoe processor still truncate audio
features at 30 s (the RC7.1-era defect on v4.57.6), or is the upstream
`truncation=False` default (v5.23.0 source audit, C06) actually effective at
runtime?

## Method

Boundary matrix executed on the frozen WSB-pinned processor snapshot
(26291f793822fb6be9555850f06dfe95f2d7e695) with three real installed
Transformers arms (CPU, synthetic tones only; reproducer adapted per arm to
the tokenizer's own audio token string):

| arm | venv | transformers | note |
|---|---|---|---|
| L legacy | environments/per-asr-vllm | 4.57.6 | the historical defective default |
| M mid | environments/yue2-gfx1100 | 5.17.0 | BEFORE the C06-audited v5.23.0 change |
| C current | /opt/venv | 5.24.0 | current version |

Cases: 1/29/30/31/60/180/300/355 s; hop boundaries (30 s exact-multiple /
−1 sample / +1 sample); empty input; 48 kHz waveform passed as 16 kHz; two
30 s audios in one conversation; per-case default path, `truncation=False`,
and explicit `truncation=True` opt-in.

## Results (default path, valid frames → effective audio seconds)

| case | L 4.57.6 | M 5.17.0 | C 5.24.0 |
|---|---|---|---|
| 29 s | 2900 → 29.0 | 2900 → 29.0 | 2900 → 29.0 |
| 30 s | 3000 → 30.0 | 3000 → 30.0 | 3000 → 30.0 |
| 31 s | 3000 → **30.0 TRUNCATED** | 3100 → 31.0 | 3100 → 31.0 |
| 60 s | 3000 → **30.0 TRUNCATED** | 6000 → 60.0 | 6000 → 60.0 |
| 180 s | 3000 → **30.0 TRUNCATED** | 18000 → 180.0 | 18000 → 180.0 |
| 300 s | 3000 → **30.0 TRUNCATED** | 30000 → 300.0 | 30000 → 300.0 |
| 355 s | 3000 → **30.0 TRUNCATED** | 35500 → 355.0 | 35500 → 355.0 |
| 48k-as-16k | 3000 → 30.0 (silent rate misread) | same | same |
| 2×30 s audios | 6000 → 60.0 | 6000 → 60.0 | 6000 → 60.0 |
| empty input | ValueError (fail-closed) | ValueError | ValueError |

Raw receipts: arm_L_457.json, arm_M_517.json, arm_C_524.json.

## Findings

1. **Legacy defect reproduced at runtime** (4.57.6): everything past 30 s is
   truncated to 3000 frames / 30.0 s. Matches the historical RC7.1 Q3O RCA.
2. **The fix is real and runtime-effective** — and landed EARLIER than the
   C06 source audit suggested: v5.17.0 already sets `truncation=False` in
   `processing_qwen3_omni_moe.py` and retains 355 s fully (35500 frames).
   v5.24.0 (current) likewise.
3. **API change on current**: the audio placeholder token string is
   `<|audio_pad|>` in 5.24.0 (was `<|audio|>` in ≤5.17). Token ID unchanged
   (151675). The reproducer now derives the string from the installed
   tokenizer (per-arm self-description). This is a reproducer-compat note,
   not a processor regression.
4. **Cross-version caveats (all arms)**: the processor does not validate
   sample rate (48 kHz handed as 16 kHz is silently interpreted as 30 s) —
   upstream pipelines must resample; empty input raises ValueError
   (fail-closed, consistent).
5. Explicit `truncation=True` opt-in still truncates at 30 s on 5.x arms
   (contract preserved for callers who want it).

## Verdict

Q3O_PROCESSOR_CURRENT_VERSION_FIXED:
- current Transformers (5.24.0) retains full audio length; the historical
  30 s truncation does not reproduce.
- No duplicate upstream issue filed (C06 guidance satisfied; the v5.23.0
  source review conclusion is extended: the fix predates 5.23.0 — present in
  5.17.0).
- The frozen scored evaluator (4.57.6-pinned, corrected path) remains the
  official metric per RC7.3-C policy; this regression informs the
  current-version Q3 candidate (B05 GPU confirmation, separate arm), never
  silently replaces the frozen evaluator.
