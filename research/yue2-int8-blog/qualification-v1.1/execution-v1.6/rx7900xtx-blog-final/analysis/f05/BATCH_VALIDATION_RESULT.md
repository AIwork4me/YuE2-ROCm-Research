# F05 — batch4 validation result (NATIVE_VLLM_BATCH_PREREG §4 gate): FAILED → sequential fallback

- Recorded UTC: 2026-12-26T23:34Z
- Evidence: `analysis/f05/batch_validation.json`, `batch_validation.log`, `batch_validation_verdict.json`
- Job: `f05_batch_validation`, lock acquired 23:32:13Z, released 23:33:36Z (rc 143 after stop).
- Settings: vLLM 0.36.0+rocm101, max_num_seqs=4, kv_cache_memory_bytes=2500000000, sdk prompt, greedy max_tokens 4096; load 38.3s (compile cache reused).

## Result: gate NOT met

| metric | value |
|---|---|
| B_p108_c1 batch4 call | 2.416 s, 4 × 215 tokens, 4 × stop |
| B_p108_c1 sequential singles | 1.717, 1.192, 1.189, 1.190 s → total 5.288 s |
| speedup | 2.19× |
| batch4 == sequential (per repeat) | [True, True, False, True] |
| batch4 distinct texts | 2 of 4 |
| sequential distinct texts | 1 of 4 (all identical) |
| B_p075_c0 batch4 (224.5 s) | 8.52 s, tokens [410,409,410,409], 3 distinct texts of 4 |

The one mismatch: repeat 2 differs by one punctuation/case token: batch4 `. G` vs sequential `, g` at chars 676–679 (same 878-char length, same 215 tokens).

→ Per the pre-registered gate (batch4 all equal AND == sequential AND speedup>1), **batching is rejected**;
the formal 1536 run falls back to **sequential max_num_seqs=1** (as pre-agreed). Batching-induced nondeterminism
is itself a finding: vLLM continuous batching changes greedy decoding at the margin.

## Timing update (important)

The earlier single-audio sample 5.037 s included first-call JIT/warmup. The 4 sequential singles above were
1.717 s (first), then **1.189–1.192 s** for a 132.24 s audio at 215 tokens → RTF ≈ 0.009 (~111× realtime).

- audio-linear: 1.19 s × (225.86 s mean / 132.24 s) = 2.03 s/call → 1536 calls = 3120 s ≈ **52 min**;
- token-linear: 1.19 s × 521.2/215 = 2.88 s/call → 1536 = 4424 s ≈ **1.23 h** (mean 521 tok/call in v1.4; 80 rows hit 4096 cap);
- plus engine load ~40–80 s and a few minutes scoring.
→ **Sequential ETA ≈ 1.0–1.5 h** (not 3.7–5.2 h; the previous estimate was inflated by the first-call warmup).

## State

- No formal native row has been written yet (native_raw_gen.jsonl does not exist; asr_repeats_native_B.jsonl pending).
- Lock was released 23:33:36Z; f03_v1_start1 acquired 23:33:39Z. Sequential 1536 awaits the next lead-assigned slot.
