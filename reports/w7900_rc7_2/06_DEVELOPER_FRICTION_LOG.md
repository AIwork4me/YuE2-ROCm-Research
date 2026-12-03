# RC7.2 — Developer Friction Log

| # | Friction | Found by | Fix | Status |
|---|---|---|---|---|
| 1 | installer idempotency rejected on double-install | RC7.1 fresh-clone double-install test | series-level tree-hash precheck (d6ed9ea) | closed (RC7.1) |
| 2 | GEMV JIT link not reproducible on fresh clone | RC7.1 fresh-clone JIT build | libamdhip64 resolution published in installer | closed (RC7.1) |
| 3 | Q3O judge hears only 30 s of multi-minute songs (HF processor default truncation) | RC7.2 M3 source audit + frames measurement | `truncation=False` + hop pad + feature_attention_mask override (rc72_q3o_rescore.py); tests added | closed (RC7.2) — upstream disclosure prepared |
| 4 | vLLM V1 engine-core subprocess loses the ROCm platform shim (amdsmi probe fails -> UnspecifiedPlatform) | RC7.2 M4.5 diagnostic | PYTHONPATH propagation of `_rocm_sdk_core/share/amd_smi` (RC7.1 pattern, documented again) | workaround documented; upstream candidate |
| 5 | vLLM 0.19.1 batched-inference numerics flip near-tie logits into the ASR empty-transcript attractor (batch 8 vs batch 1) | RC7.2 M4.5 same-bytes A/B | RCA only — official protocol (batch 8) kept | documented; upstream candidate |
| 6 | evaluator venv amdsmi symlink breaks torch device_count (amdsmi enumerates 0 GPUs) | RC7.2 M4.5 env repair attempt | do NOT install amdsmi into the venv; use PYTHONPATH for the vLLM probe only | documented |
