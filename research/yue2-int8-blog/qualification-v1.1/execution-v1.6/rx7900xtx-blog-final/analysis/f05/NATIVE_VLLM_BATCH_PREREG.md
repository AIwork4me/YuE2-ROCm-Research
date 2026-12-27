# F05 — native ROCm vLLM PER: batching protocol addendum (NATIVE_VLLM_BATCH_PREREG)

- Status: **FROZEN BEFORE FORMAL BATCH RUN**
- Recorded UTC: 2026-12-26T23:28Z
- Author: teammate `vllm-native` (F05); approved by lead (message 23:26Z: batch-4 allowed as pre-registered addendum).
- Parent: `analysis/f05/NATIVE_VLLM_PREREG.md` (vLLM 0.36.0+rocm101 addendum), `PREREGISTRATION_V15.json` (unchanged).
- Scope: change the 1536-call native vLLM PER run from sequential `llm.generate` calls (1 prompt, max_num_seqs=1)
  to one `llm.generate` call per candidate carrying its 4 repeats as a list of 4 prompt dicts (max_num_seqs=4).

## 1. Why

The single-audio native proof (B_p108_c1, 132.24 s) took 5.037 s (215 tokens) at max_num_seqs=1 with
`kv_cache_memory_bytes=2500000000`. Extrapolated to 1536 sequential calls this is 3.7–5.2 h. Batching the 4
repeats of one candidate in one generate call uses vLLM continuous batching (same engine, same model, same
prompt, same sampling, same audio) and is expected to reduce wall time ~2x while preserving output semantics.

## 2. Frozen settings (unchanged from the single-audio proof)

- vLLM 0.36.0+rocm101 (wheel sha256 efe645d...734f2, commit 770a0d5e...) in `runtime-vllm101` (Python 3.14.0rc3,
  torch 2.14.0+rocm10.1.0, HIP 7.16.26385); Qwen3-ASR-1.7B snapshot rev 7278e1e7...;
- dtype bfloat16; max_model_len 16384; gpu_memory_utilization 0.85; seed 0; enable_prefix_caching False;
  limit_mm_per_prompt {'audio': 1}; enforce_eager False; `kv_cache_memory_bytes=2500000000`;
- prompt='sdk' (frozen fallback template sha256 0f4c636e27aa9873c9cfdec51e4bebde56f2b7ee7f466b209f9225fcdfe3b52d);
- SamplingParams(temperature=0.0, max_tokens=4096) greedy; language=None; context=""; no stop strings;
- audio: 16 kHz mono float32 arrays from evaluator `normalize_audios` (1 chunk each at 1200 s cap);
- reference/per: evaluator `historical_per.PerScorer` + `edit_distance`, validated 384/384 reference tokens match.

## 3. Batch design

- For one candidate (slot_id): `wav = f05_wavs/<slot>.npy`;
  `prompts = [{'prompt': SDK_PROMPT, 'multi_modal_data': {'audio': [wav]}}] * 4`;
  one call: `outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=4096), use_tqdm=False)`;
  `len(outs)==4`; `outs[i]` → `repeat_index=i` (four distinct requests/sequences; not cached, not copied).
- max_num_seqs=4; kv_cache_memory_bytes=2.5e9 (KV 21,760 tokens).
- Everything else identical to sequential single-audio proof.

## 4. Validation gate (before formal run)

Slot `B_p108_c1` (the sequential-proof audio):
1. batch-4 call (max_num_seqs=4); 2. then 4 sequential single-call repeats in the same process (max_num_seqs=4 engine,
   one prompt each); 3. compare batch-4 texts to the sequential repetitions and to the earlier sequential proof
   (`probe_retry.jsonl`, 215 tokens, text starting 'I walked the shore...'); record call times, per-slot time,
   speedup; also one batch-4 call for a longer candidate `B_p075_c0` (224.5 s) to test KV capacity.
**Pass condition:** batch-4 outputs all equal to the sequential single-call text (100% of 4) AND speedup > 1.
If outputs vary or differ from sequential, or no speedup: fall back to sequential max_num_seqs=1.

## 5. Formal run and stopping rule

- 384 candidates (slots from `wsb_slots_B_384.csv`) × 4 repeats = 1536 raw native rows.
- Resumable; append-only raw ledger `analysis/f05/native_raw_gen_batch.jsonl`; scored final ledger
  `E/asr_repeats_native_B.jsonl`; no deletions; failures in ledger (errors are not counted as complete rows).
- Resume rule: skip (slot_id, repeat_index) already complete; redo partial/error rows.
- After the first ~10 slots (40 rows) write the ETA report and let lead decide whether to continue to 1536 or stop.
- No relaxation of any threshold; no transcript copied from fallback; native transcript differences are reported.

## 6. Reporting fields (E/asr_repeats_native_B.jsonl)

`slot_id, prompt_index, candidate_index, repeat_index, seed, text, raw_text, language, hyp_phonemes,
reference_phonemes, edits, per, generated_tokens, finish_reason, eos, truncated, empty, chunks, status,
audio_sha256, prepared_mp3_sha256, asr_backend='native-vllm-rocm101-0.36.0', evaluator_id/identity,
evaluator_path, runtime_fingerprint, prompt_variant='sdk', prompt_template_sha256, batch_size,
batch_call_elapsed_s, elapsed_s, prompt_tokens, llm_token_ids, llm_engine_info_file`.

## 7. Not claimed

- Not vLLM 0.19.1; not transcript-equivalent to the v1.4 transformers-rocm-fallback (1-sample probe: native PER
  0.02075 vs fallback 0.06415, texts differ) — the native run is an independent PER protocol.

## 8. RESULTS (appended after validation, 2026-12-26T23:34Z)

Batch4 validation FAILED the §4 gate: B_p108_c1 batch4_eq_seq=[True,True,False,True] (repeat 2 differs by one
punctuation/case token: '. G' vs ', g'), batch4 has 2 distinct texts of 4 while 4 sequential singles are identical;
B_p075_c0 batch4 tokens [410,409,410,409] (3 distinct texts). Speedup 2.19x (2.416s vs 5.288s).
→ batching REJECTED; formal run falls back to sequential max_num_seqs=1.
See BATCH_VALIDATION_RESULT.md.
