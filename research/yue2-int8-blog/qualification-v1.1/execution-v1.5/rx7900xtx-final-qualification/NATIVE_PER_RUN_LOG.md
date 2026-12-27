# NATIVE_PER_RUN_LOG — F05 native ROCm vLLM PER, 1536/1536 on RX 7900 XTX

- Status: **COMPLETE — NATIVE_PER_PASS** (with version deviation: vLLM 0.36.0+rocm101, not 0.19.1)
- Run UTC: lock acquired 2026-12-26T23:35:27Z → finished 2026-12-27T00:54:35Z (74m 48s = 4748 s).
- Evidence root: `execution-v1.5/rx7900xtx-final-qualification/` (E).
- Backend label: `native-vllm-rocm101-0.36.0`
- Protocol: `analysis/f05/NATIVE_VLLM_PREREG.md` + `NATIVE_VLLM_BATCH_PREREG.md` (§8 result: batching rejected).

## Settings used (final, sequential)

- Engine: vLLM 0.36.0+rocm101 (wheel sha256 efe645d...734f2, commit 770a0d5e) in isolated `runtime-vllm101`
  (CPython 3.14.0rc3, torch 2.14.0+rocm10.1.0, HIP 7.16.26385, triton 3.8.0+git669b31ac.rocm10.1.0);
  platform `RocmPlatform`, device `AMD Radeon RX 7900 XTX` (gfx1100), 24 GB, WSL2 `/dev/dxg`;
- model `Qwen3-ASR-1.7B` frozen snapshot rev `7278e1e70fe206f11671096ffdd38061171dd6e5`; architecture
  `Qwen3ASRForConditionalGeneration`;
- `dtype=bfloat16`, `max_model_len=16384`, `gpu_memory_utilization=0.85`, `max_num_seqs=1`, `seed=0`,
  `enable_prefix_caching=False`, `limit_mm_per_prompt={'audio':1}`, `enforce_eager=False`,
  **`kv_cache_memory_bytes=2500000000`** (needed for audio encoder conv2d; see build doc);
- prompt: `sdk` = frozen qwen_asr chat-template prompt
  `<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n`
  sha256 `0f4c636e27aa9873c9cfdec51e4bebde56f2b7ee7f466b209f9225fcdfe3b52d`;
- `SamplingParams(temperature=0.0, max_tokens=4096)` greedy; language=None, context="";
- audio: 384 `eval_views/B/B_*/audio.flac` → evaluator `qwen_asr.inference.utils.normalize_audios` → 16 kHz mono
  float32 arrays (`runtime-vllm101/f05_wavs/<slot>.npy`; 384/384 audio SHA verified; 384/384 one chunk at 1200 s);
- PER: evaluator `historical_per.PerScorer.tokens()` + `edit_distance`; 384/384 reference token lists verified equal;
  1536 reference_phonemes sum = 310,222;
- 384 slots × 4 sequential `llm.generate` calls each (one prompt per call, max_num_seqs=1) = 1536 calls;
  `repeat_index` 0..3; no copied/fallback transcripts; resumable ledger (all rows written by this run).

## Execution facts

| item | value |
|---|---|
| rows written | 1536/1536 (384 slots × 4 repeats, 0 missing) |
| errors | 0 |
| all-4-identical slots | 384/384 (sequential greedy deterministic) |
| engine load | 18.05 s (compile cache warm) |
| generation sum elapsed | 4568.9 s (mean 2.97 s/call) |
| audio processed (4 repeats) | 346,914.1 s (= 4 × 86,728.5 s) |
| generated tokens | 640,396 (mean 416.9) |
| RTF (gen time / audio time) | 0.0132 (~76× realtime) |
| generate / score exit | RC 0 / RC 0 |
| lock | f05_native_per_seq1536 acquired 23:35:27Z, released 00:54:35Z |

Timeline note: started right after `f03_v1_start1` released (23:35:27Z); `f03_v1_start2` waited behind us.

## PER result (canonical selection: min per over 4 repeats, tie → repeat index)

| | native vLLM | v1.4 transformers-rocm-fallback |
|---|---|---|
| micro PER = sum edits / sum reference phonemes | **55,081 / 310,222 = 17.755%** | 116,696 / 310,222 = 37.617% |
| macro mean PER | 18.909% | 38.068% |
| median PER | 6.378% | 16.498% |
| min / max PER | 0.0 / 13.396 | 0.0021 / 28.381 |
| truncated repeats (finish=length) | 32 (8 slots all-4 truncated) | 80 (20 slots all-4 truncated) |
| empty repeats | 16 (4 slots) | 36 |

- agreement native vs fallback (best repeat): text exact 4/384; hyp phoneme count equal 27/384; per exact 7/384;
  native better 360, worse 17, equal 7; |Δper| > 0.01 for 362/384.
- non-truncated subset (360 slots both): native micro 10.94% vs fallback 19.61%.
- native all-4-truncated slots: B_p012_c0, B_p053_c0, B_p090_c0, B_p101_c0, B_p103_c0, B_p105_c1, B_p135_c0, B_p139_c1.
- native empty slots: B_p120_c0, B_p120_c1, B_p125_c1, B_p188_c1.
- native-worse anomalies: B_p135_c0 (native truncated 4096 → PER 13.396; fallback 0.0348), B_p090_c0 (10.69 vs 7.42 both truncated),
  B_p054_c0 (1.0 vs 0.577), B_p006_c1 (0.512 vs 0.242), B_p101_c0 (0.631 vs 0.473 truncated).
- **NOT transcript-equivalent to the frozen fallback**: same checkpoint/audio/reference but different backend numerics;
  the native run is a new independent PER protocol (native much better: 17.76% vs 37.62% micro).

## Files

- `E/asr_repeats_native_B.jsonl` — 1536 rows (text, raw_text, language, hyp_phonemes, reference_phonemes, edits, per,
  generated_tokens, finish_reason, truncated, empty, status, audio_sha256, prepared_mp3_sha256, asr_backend,
  evaluator ids/path, runtime_fingerprint, native_prompt_variant=sdk, prompt_tokens, elapsed_s, llm_token_ids, ...)
- `E/asr_native_per_candidates.csv` — 384-row PER table (slot, prompt_index, candidate_index, reference_phonemes,
  edits, per, hyp_phonemes, generated_tokens, finish_reason, truncated, empty, best_repeat_index, all4_identical,
  fallback_per, fallback_edits, per_delta).
- `analysis/f05/native_per_report.json` — validation + aggregates.
- `analysis/f05/native_raw_gen.jsonl` — raw generation ledger (1536 rows incl. token ids).
- `analysis/f05/native_engine_info.json`, `native_formal_generate.log`, `native_formal_score.log`,
  `native_task[s].jsonl`, `native_wavs_manifest.json`.
- `analysis/f05/batch_validation.json` + `BATCH_VALIDATION_RESULT.md` — batching rejected (nondeterminism) before the run.

## Deviations / caveats

1. **vLLM 0.36.0+rocm101** (not the specified 0.19.1; no ROCm 10.1 wheel exists for 0.19.1). Never call it 0.19.1.
2. `kv_cache_memory_bytes=2500000000` (fixes audio-encoder conv2d `hipErrorInvalidValue` at default KV allocation).
3. prompt = `sdk` chat template (frozen fallback form); the no-system-turn vllm prompt variant was not tested.
4. batching (4 repeats per call, max_num_seqs=4) was rejected by the pre-registered validation (one repeat text differed
   by one punctuation token, plus nondeterminism on a 2nd slot) → sequential max_num_seqs=1 used.
5. sequential repeats reuse vLLM's multimodal processor cache for the same audio (audio-feature preprocessing only;
   each repeat is still a fresh independent `llm.generate` request with fresh decode).
6. selection (selected_192) / candidate_scores recompute is left to the lead; F05 produced the 384-row PER table only.
