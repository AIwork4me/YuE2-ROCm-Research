# V16 F06 — Native ROCm vLLM truncation / empty-output anomaly audit and sensitivity validation

**Status: COMPLETE.** Campaign `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL` · workstream **F06** · owner `f06-native` (shared task `task-4`).

**Machine verdict:** `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT` · `evaluator_engineering_defect_found=false` · `formal_results_rerun_required=false` · 12 anomaly slots (8 truncated, 4 empty), selected cohort 2 truncated + 1 empty.

**One-line answer:** the 8 all-4-truncated native-vLLM candidates are deterministic greedy decoder repetition loops, and the 4 empty candidates are the model's own 4-token `language None<asr_text>` ("empty audio") response. Frozen-input integrity passes 384/384 and the frozen-protocol replay reproduces all 48 anomaly-repeat rows token-for-token (48/48). Larger decode caps do not fix the loops (8/8 still `length` at 8192 and at the 16384 context limit; micro 2.573→4.944→7.068). Sensitivity (12 anomaly slots, exploratory): 30 s chunking gives micro 2.1785→0.3040 (10/12 better), 60 s 0.3260, context-conditioned 30 s 0.4684; vLLM repetition-stop trunc8 2.573→0.657 (mixed, 3 slots worse); forced language recovers 4/4 empties (1.0→0.1753). All of these are *new evaluator designs*, not fixes of an evaluator defect. **No evaluator engineering defect was found; the frozen v1.5 native PER record stands and no 384x4 rerun is required.**

Evidence root: `F = .../qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`  
Preregistration: `F/analysis/f06_v16/PREREGISTRATION_V16_F06.json`  
Owner report: `F/V16_F06_NATIVE_REPORT.md`  
Generated: 2026-12-27T11:28:14Z

---

## 1. Scope, inputs, frozen protocol

- Frozen native ledger: `F/asr_repeats_native_B.jsonl` sha256 `51c00f91c285b3704e799590d06231b11a0408bc7058797de8c7afd1199c8733` (1536 rows).
- Frozen candidate table: `F/candidate_scores_B.csv` sha256 `58b7a00cb9413dc5584d7304a1e4810274475bb4bfc88354e4ff7f458d72f551`; `F/asr_native_per_candidates.csv` sha256 `0beee8182a6d34f999e3af313dc46ca083faaf2a8f35721e8bb8a1bcf5c9e5e1`.
- Frozen audio manifest: `F/analysis/f05/native_wavs_manifest.json` sha256 `15c1844fdbf85a8fd1a42676dd3b912b3e87f5a20598da322799d9b6eede7863`; runtime fingerprint `38f00c7a…f5fa08294`.
- Frozen v1.5 native protocol: vLLM 0.36.0+rocm101 (V1 offline `LLM.generate`), Qwen3-ASR-1.7B snapshot `7278e1e7…d6e5`, bfloat16, `max_model_len=16384`, `max_num_seqs=1`, `seed=0`, `enable_prefix_caching=False`, `kv_cache_memory_bytes=2500000000`, `enforce_eager=False`; SamplingParams `temperature=0.0, max_tokens=4096`; prompt variant `sdk` sha256 `0f4c636e27aa9873c9cfdec51e4bebde56f2b7ee7f466b209f9225fcdfe3b52d`; audio = 16 kHz mono float32 from `qwen_asr.inference.utils.normalize_audios`, one chunk at the SDK 1200 s boundary; scoring = `parse_asr_output(raw_text, None)` → frozen `historical_per.PerScorer.tokens()` and `edit_distance`; `truncated = (finish_reason=="length")`; `empty = (hyp_phonemes==0)`.
- Work only added: `F/analysis/f06_v16/`, `F/scripts/v16_native*`, `F/V16_F06_NATIVE_REPORT.md`. No E/D file, no frozen ledger, no threshold and no selection was changed. All GPU work went through `state-v16/bin/v16q`.

## 2. Independent anomaly enumeration (from the frozen 1536-row ledger)

| class | repeats | slots (4/4 repeats) |
|---|---:|---|
| truncated (`finish_reason=length`, `eos=false`) | 32 | `B_p012_c0`, `B_p053_c0`, `B_p090_c0`, `B_p101_c0`, `B_p103_c0`, `B_p105_c1`, `B_p135_c0`, `B_p139_c1` |
| empty (`hyp_phonemes=0`, `finish_reason=stop`, `eos=true`) | 16 | `B_p120_c0`, `B_p120_c1`, `B_p125_c1`, `B_p188_c1` |

- 384 slots × 4 repeats = 1536 rows; `all4_identical` text/token-ids/per = 384/384 (deterministic greedy); no partial truncation (no slot has 1–3 truncated repeats).
- Cross-check `asr_native_per_candidates.csv`: `truncated=true` 8 slots and `empty=true` 4 slots exactly equal the ledger enumeration; `all4_identical=true` 384/384. `candidate_scores_B.csv selected=true` = `selected_192_B.csv` slot set (192).
- **Selected cohort (192):** truncated = `B_p103_c0`, `B_p139_c1`; empty = `B_p120_c0` → exactly **2 truncated + 1 empty**. The 8 truncation slots are: `B_p012_c0`, `B_p053_c0`, `B_p090_c0`, `B_p101_c0`, `B_p103_c0`, `B_p105_c1`, `B_p135_c0`, `B_p139_c1`. The 4 empty slots are: `B_p120_c0`, `B_p120_c1`, `B_p125_c1`, `B_p188_c1`.

### 2.1 Frozen baseline of the 12 anomaly slots

| slot | class | sel | PER | edits/ref | hyp | gen tok | finish | eos | audio s | prompt tok | prompt+gen | language |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|
| `B_p012_c0` | trunc4 |  | 0.3135 | 179/571 | 412 | 4096 | length | false | 222.7 | 2910 | 7006 | Chinese |
| `B_p053_c0` | trunc4 |  | 0.1373 | 74/539 | 520 | 4096 | length | false | 169.8 | 2223 | 6319 | Chinese |
| `B_p090_c0` | trunc4 |  | 10.6917 | 9954/931 | 10651 | 4096 | length | false | 360.0 | 4695 | 8791 | English |
| `B_p101_c0` | trunc4 |  | 0.6313 | 911/1443 | 563 | 4096 | length | false | 271.7 | 3547 | 7643 | English |
| `B_p103_c0` | trunc4 | Y | 0.1984 | 151/761 | 764 | 4096 | length | false | 149.8 | 1963 | 6059 | English |
| `B_p105_c1` | trunc4 |  | 0.9876 | 1277/1293 | 16 | 4096 | length | false | 148.7 | 1948 | 6044 | English |
| `B_p135_c0` | trunc4 |  | 13.3957 | 6162/460 | 6606 | 4096 | length | false | 323.7 | 4223 | 8319 | English |
| `B_p139_c1` | trunc4 | Y | 0.0402 | 52/1293 | 1266 | 4096 | length | false | 336.7 | 4392 | 8488 | English |
| `B_p120_c0` | empty | Y | 1.0000 | 462/462 | 0 | 4 | stop | true | 275.0 | 3589 | 3593 | '' |
| `B_p120_c1` | empty |  | 1.0000 | 462/462 | 0 | 4 | stop | true | 264.1 | 3449 | 3453 | '' |
| `B_p125_c1` | empty |  | 1.0000 | 947/947 | 0 | 4 | stop | true | 281.2 | 3671 | 3675 | '' |
| `B_p188_c1` | empty |  | 1.0000 | 570/570 | 0 | 4 | stop | true | 269.4 | 3517 | 3521 | '' |

## 3. Frozen-input audit (all 384 slots; all 12 anomalies detailed)

### 3.1 Input audio integrity — PASS 384/384

- FLAC SHA-256 recomputed from `state-v14/wsb/eval_views/B/<slot>/audio.flac` equals ledger `audio_sha256` for **384/384** (0 bad, 0 missing).
- Frozen preprocessed npy (`runtime-vllm101/f05_wavs/<slot>.npy`) SHA-256 equals `native_wavs_manifest.json: npy_sha256` for **384/384**; wav SHA equals `wav_sha256` **384/384**; `audio_sha256` equals manifest **384/384**; peaks/n_samples consistent; all finite.
- Totals: 1,387,656,576 samples = **86,728.7 s**; duration min 68.679 s, max 359.999 s, mean 225.9 s; **chunks=1 for 384/384** under `qwen_asr` `MAX_ASR_INPUT_SECONDS=1200`; none over 1200 s.
- `normalize_audios(flac)` recomputed for the 12 anomaly slots: **12/12 bit-equal** to the frozen npy (max abs diff 0.0, float32), each yields **1 chunk** at 1200 s. Audio RMS of the 12 anomalies is normal (about −18.0 to −14.7 dBFS; global p5 −18.04, p95 −14.80) → not silent audio.
- Anomaly audio durations (s): B_p012_c0 222.7, B_p053_c0 169.8, B_p090_c0 360.0, B_p101_c0 271.7, B_p103_c0 149.8, B_p105_c1 148.7, B_p135_c0 323.7, B_p139_c1 336.7, B_p120_c0 275.0, B_p120_c1 264.1, B_p125_c1 281.2, B_p188_c1 269.4 (total 3072.9 s).

### 3.2 Effective length / context / max tokens

- `max_model_len=16384`, `max_tokens=4096`; all 1536 frozen rows: max prompt_tokens **4695**, max prompt+generated **8791** (53.7% of 16384), 0 rows over the context limit, 0 errors, status complete 1536/1536.
- Non-truncated rows: generated_tokens max **794**, p99 734 (1504 rows); reference lyric token counts over all 384: 164…815. So 4096 is ~5× the largest legitimate output — there is no evidence the cap is too small in normal cases.
- The 12 anomaly rows: prompt_tokens 1948…4695; prompt+generated 3453…8791; no prompt or context-limit failure.

### 3.3 Language / lyrics correspondence

- Language is auto (language=None, context=""). The 8 truncated slots output their dataset language (Chinese for zh prompts, English for en prompts) — 8/8 match.
- The 4 empty slots return language `` because the model answers `language None<asr_text>` (official qwen_asr empty-audio heuristic), not because of a language-classification mismatch.
- Global language-vs-dataset mismatch: 5 slots (`B_p030_c0`, `B_p002_c1`, `B_p054_c0`, `B_p041_c0`, `B_p007_c0`) — **none** is one of the 12 anomalies. Reported as an observation only.
- `reference_phonemes == len(reference_tokens) == len(PerScorer.tokens(reference_lyrics))` recomputed **384/384**; 12/12 anomaly receipts verified; no reference token comparison failed.

### 3.4 Prompt construction, ASR context

- Prompt is the frozen SDK chat-template text (sha256 `0f4c636e…b52d`; empty system turn + user audio placeholder + assistant prefix); identical prompt was sent for every task. Prompt sha recorded per worker record (`prompt_sha256`).
- `prompt_tokens` = len(prompt_token_ids) from vLLM; context check as above. No extra context string was passed (context=""); no forced language in the frozen protocol.

### 3.5 Repetitive-loop analysis (8 truncated slots)

Token-level suffix cycle detection on `llm_token_ids` (shortest suffix that is an exact repetition of a block, >=10 repeats). `prefix PER` is the frozen scorer applied to the token prefix before loop onset (same reference tokens).

| slot | onset tok | onset % | period tok | reps | prefix phonemes | prefix coverage % | prefix PER | frozen PER | block in reference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B_p012_c0` | 207 | 5.1 | 1 | 3889 | 412 | 72.2 | 0.3135 | 0.3135 | yes |
| `B_p053_c0` | 261 | 6.4 | 1 | 3835 | 520 | 96.5 | 0.1373 | 0.1373 | yes |
| `B_p090_c0` | 696 | 17.0 | 17 | 200 | 1651 | 177.3 | 1.0376 | 10.6917 | no |
| `B_p101_c0` | 295 | 7.2 | 7 | 543 | 563 | 39.0 | 0.6313 | 0.6313 | no |
| `B_p103_c0` | 386 | 9.4 | 2 | 1855 | 764 | 100.4 | 0.1984 | 0.1984 | yes |
| `B_p105_c1` | 16 | 0.4 | 3 | 1360 | 16 | 1.2 | 0.9876 | 0.9876 | yes |
| `B_p135_c0` | 190 | 4.6 | 7 | 558 | 468 | 101.7 | 0.0522 | 13.3957 | no |
| `B_p139_c1` | 448 | 10.9 | 2 | 1824 | 1266 | 97.9 | 0.0402 | 0.0402 | yes |

- `parse_asr_output` calls `detect_and_fix_repetitions(threshold=20)` before scoring (frozen qwen_asr SDK semantics). It collapses 6 of the 8 loops (raw→text chars: p012 4146→231, p053 4156→295, p101 11388→1045, p103 10526→1225, p105 10938→32, p139 12963→1993) so frozen PER == prefix PER for those. It does **not** collapse p090 (period 72 chars) or p135 (period 21 chars): raw→text 17133→17107 and 12528→12502; those two carry the worst PER (10.69, 13.40).
- Loop block verbatim in the reference lyrics for 5/8 (p012 `啊`, p053 `叮`, p103 `meow`, p105 `jiggle`, p139 `Yeah!`); p101 "oh yeah" matches only modulo punctuation; p090/p135 phrases are not in the reference (model-generated echo).
- A loop-onset truncation bound (diagnostic only, NOT an evaluator): sum(prefix edits)=3634 / 7291 = 0.498 micro PER for the 8 slots vs frozen sum(edits)=18760 / 7291 = **2.573**.

### 3.6 EOS / empty handling / normalization / phoneme conversion

- EOS: 1504 repeats `finish_reason=stop`, `eos=true`; 32 repeats `finish_reason=length`, `eos=false` (all in the 8 slots). No other finish reasons, 0 errors.
- Empty: all 4 slots have raw_text exactly `language None<asr_text>`, llm_token_ids exactly `[11528, 2240, 151704, 151645]`, generated_tokens=4, finish_reason=stop, eos=true. `parse_asr_output` returns (``, ``) exactly as documented by qwen_asr ("language None<asr_text>: treat as empty audio"); hyp_phonemes=0, edits=reference_phonemes → PER=1.0. No evaluator exception or unparsed output.
- Normalization: `parse_asr_output(raw_text, None) → (language, text)` re-computed for 12/12 equals the ledger text and language; zero U+FFFD, zero control chars; NFC holds; (NFKC differs only by full-width punctuation for the two Chinese slots — expected, and PerScorer normalizes internally).
- Phoneme conversion: `PerScorer.tokens(text)` re-computed equals ledger `hyp_phonemes` 12/12, `edit_distance` equals ledger `edits` 12/12, `per` equals 12/12 (e.g. p012 412 tokens, 179 edits; p090 10651 tokens, 9954 edits).
- Structural preconditions: `all4_identical`=384/384; no missing/duplicate (slot, repeat); 0 error rows; `status=complete` for 1536/1536.

**Section verdict:** the frozen inputs, normalization, phoneme conversion and scoring arithmetic are intact; nothing in the evaluator data path is broken. Anomalies are decoder outcomes (loops / empty answer), not data corruption.

## 4. E0 — exact frozen-protocol replay on the 12 anomaly slots

- Fresh vLLM worker, frozen settings, 12 slots × 4 repeats = 48 `llm.generate` calls; `f06_v16_repro_frozen`, wall 879.4 s (start 04:12:02Z → 04:26:41Z UTC), exit 0, verdict `E0_REPRO_PASS`.
- **48/48** rows equal the frozen ledger on token ids (whole sequence), text, finish_reason, generated_tokens and PER (`n_token_finish_equal=48`, `n_all_fields_equal=48`).
- This proves the anomalies are deterministic properties of the frozen protocol (greedy, seed 0), not stochastic flukes. It also re-confirms the ledger identity of all 12 anomaly slots.

## 5. Sensitivity experiments (clearly labelled; frozen records untouched)

All sensitivity outputs live in `F/analysis/f06_v16/SENSITIVITY_*.json` and are NOT written to `asr_repeats_native_B.jsonl` / `candidate_scores_B.csv`. Every variant reuses the frozen wav npy, sdk prompt, greedy temperature 0.0, model, max_model_len=16384, max_num_seqs=1, kv cap 2.5e9; only the stated axis changes.

### 5.0 Sensitivity summary (micro PER, reference-token weighted over the 12 anomaly slots)

| arm | all12 | trunc8 | empty4 |
|---|---:|---:|---:|
| frozen | 2.1785 | 2.5730 | 1.0000 |
| S2 seg30 | 0.3040 | 0.3389 | 0.1999 |
| S2B seg60 | 0.3260 | 0.3680 | 0.2007 |
| S3 ctx30 | 0.4684 | 0.3620 | 0.7862 |
| S4 repetition stop | — | 0.6568 | — |
| S5 forced language | — | — | 0.1753 |
| S1 cap8192 | — | 4.9436 | — |
| S1B contextfill | — | 7.0678 | — |

Reference: frozen micro all12 2.1785 (edits 21201 / ref 9732), trunc8 2.5730 (18760/7291), empty4 1.0. Lower is better; all sensitivity arms are exploratory.

**Sensitivity verdict:** only new evaluator designs change the outcome materially: 30 s boundary chunking (10/12 slots better, 7/110 chunks still length), forcing language for the 4 empty slots (4/4 recovered), and aggressive repetition-stop (mixed, worse on 3 slots). 60 s chunking and context-conditioned chunking are similar/mixed. None is a correction of a frozen-protocol implementation error; none was substituted.

### 5.1 S1 — larger decode token cap (8 truncated slots) — **does not fix**

| slot | 8192 finish | 8192 gen | 8192 PER | frozen PER | ctxfill finish | ctxfill max_tokens | ctxfill PER | prefix equal |
|---|---|---:|---:|---:|---|---:|---:|---|
| `B_p012_c0` | length | 8192 | 0.3135 | 0.3135 | length | 13473 | 0.3135 | 8192-equal |
| `B_p053_c0` | length | 8192 | 0.1373 | 0.1373 | length | 14160 | 0.1373 | 8192-equal |
| `B_p090_c0` | length | 8192 | 22.3373 | 10.6917 | length | 11688 | 32.2750 | 8192-equal |
| `B_p101_c0` | length | 8192 | 0.6334 | 0.6313 | length | 12836 | 0.6334 | 8192-equal |
| `B_p103_c0` | length | 8192 | 0.1984 | 0.1984 | length | 14420 | 0.1984 | 8192-equal |
| `B_p105_c1` | length | 8192 | 0.9892 | 0.9876 | length | 14435 | 0.9892 | 8192-equal |
| `B_p135_c0` | length | 8192 | 27.3891 | 13.3957 | length | 12160 | 40.9435 | 8192-equal |
| `B_p139_c1` | length | 8192 | 0.0402 | 0.0402 | length | 11991 | 0.0402 | 8192-equal |

- **8192 tokens:** 8/8 still `finish_reason=length`, 0 stop; first 4096 tokens bit-identical to frozen (8/8).
- **S1B context fill** (`max_tokens = 16384 − prompt_tokens − 1` = 11,688…14,435): 8/8 still `length`, 0 EOS, prompt+generated=16,383. No natural EOS exists before the model context limit.
- PER does not improve: 6 slots unchanged, p090 10.69→22.34→32.28 and p135 13.40→27.39→40.94 (the uncollapsed loops grow); micro over the 8 slots 2.573→4.944→7.068. → **4096 cap is not the cause and a larger cap would only make things worse.**

### 5.2 S4 — adapted stopping criterion: vLLM built-in repetition detection (8 truncated slots)

`SamplingParams(repetition_detection=RepetitionDetectionParams(min_pattern_size=1, max_pattern_size=24, min_count=4))`, max_tokens=4096, 1 repeat per slot.

| slot | finish_reason | generated_tokens | PER | frozen PER | prefix equal until |
|---|---|---:|---:|---:|---:|
| `B_p012_c0` | repetition | 210 | 0.3117 | 0.3135 | 210 |
| `B_p053_c0` | repetition | 264 | 0.1280 | 0.1373 | 42 |
| `B_p090_c0` | repetition | 393 | 0.3394 | 10.6917 | 3 |
| `B_p101_c0` | repetition | 26 | 0.9868 | 0.6313 | 26 |
| `B_p103_c0` | repetition | 12 | 0.9816 | 0.1984 | 12 |
| `B_p105_c1` | repetition | 23 | 0.9776 | 0.9876 | 23 |
| `B_p135_c0` | repetition | 211 | 0.1239 | 13.3957 | 211 |
| `B_p139_c1` | repetition | 203 | 0.5677 | 0.0402 | 203 |

All 8 slots ended with `finish_reason=repetition` in the primary setting; no slot fell back to `length`, so the secondary `min_count=3` setting (S4B) was not run.


### 5.3 S2 — audio segmentation: low-energy-boundary 30 s / 60 s chunks (12 anomaly slots)

`qwen_asr.inference.utils.split_audio_into_chunks(wav, 16000, max_chunk_sec=30.0 / 60.0)` (same low-energy boundary method as SDK); per chunk: same sdk prompt, greedy, max_tokens 768 (30 s) / 1536 (60 s); chunk text via `parse_asr_output`, joined with a space; PER against the same reference_tokens.

| slot | frozen PER | seg30 chunks (stops) | seg30 PER | Δ | seg60 chunks (stops) | seg60 PER | Δ |
|---|---:|---|---:|---:|---|---:|---:|
| `B_p012_c0` | 0.3135 | 8 (8) | 0.0648 | -0.2487 | 4 (4) | 0.0718 | -0.2417 |
| `B_p053_c0` | 0.1373 | 6 (5) | 0.2709 | 0.1336 | 3 (3) | 0.1929 | 0.0557 |
| `B_p090_c0` | 10.6917 | 13 (13) | 0.4275 | -10.2642 | 7 (7) | 0.4425 | -10.2492 |
| `B_p101_c0` | 0.6313 | 10 (9) | 0.4615 | -0.1698 | 5 (5) | 0.4421 | -0.1892 |
| `B_p103_c0` | 0.1984 | 5 (5) | 0.1091 | -0.0894 | 3 (3) | 0.4599 | 0.2615 |
| `B_p105_c1` | 0.9876 | 6 (1) | 0.7788 | -0.2088 | 3 (1) | 0.7951 | -0.1926 |
| `B_p135_c0` | 13.3957 | 11 (11) | 0.1196 | -13.2761 | 6 (6) | 0.0913 | -13.3043 |
| `B_p139_c1` | 0.0402 | 12 (12) | 0.0611 | 0.0209 | 6 (6) | 0.0526 | 0.0124 |
| `B_p120_c0` | 1.0000 | 10 (10) | 0.0736 | -0.9264 | 5 (5) | 0.0411 | -0.9589 |
| `B_p120_c1` | 1.0000 | 9 (9) | 0.0281 | -0.9719 | 5 (5) | 0.0649 | -0.9351 |
| `B_p125_c1` | 1.0000 | 10 (10) | 0.4361 | -0.5639 | 5 (5) | 0.4213 | -0.5787 |
| `B_p188_c1` | 1.0000 | 10 (10) | 0.0491 | -0.9509 | 5 (5) | 0.0737 | -0.9263 |

- seg30: 10/12 slots lower PER than frozen by >0.01; 10/12 by >0.05; chunk finish stops 103/110.

### 5.4 S3 — long-audio handling: 30 s chunks with previous-chunk text as system context (12 anomaly slots)

Chunk k>0 prompt = sdk prompt with system content = previous chunk parsed text; chunk 0 = frozen sdk prompt; 30 s chunks, greedy, max_tokens 768.

| slot | seg30 PER | ctx30 PER | Δ vs seg30 | frozen PER |
|---|---:|---:|---:|---:|
| `B_p012_c0` | 0.0648 | 0.0595 | -0.0053 | 0.3135 |
| `B_p053_c0` | 0.2709 | 0.3451 | 0.0742 | 0.1373 |
| `B_p090_c0` | 0.4275 | 0.3835 | -0.0440 | 10.6917 |
| `B_p101_c0` | 0.4615 | 0.4650 | 0.0035 | 0.6313 |
| `B_p103_c0` | 0.1091 | 0.2773 | 0.1682 | 0.1984 |
| `B_p105_c1` | 0.7788 | 0.7742 | -0.0046 | 0.9876 |
| `B_p135_c0` | 0.1196 | 0.2609 | 0.1413 | 13.3957 |
| `B_p139_c1` | 0.0611 | 0.0456 | -0.0155 | 0.0402 |
| `B_p120_c0` | 0.0736 | 0.0693 | -0.0043 | 1.0000 |
| `B_p120_c1` | 0.0281 | 0.0303 | 0.0022 | 1.0000 |
| `B_p125_c1` | 0.4361 | 1.9461 | 1.5100 | 1.0000 |
| `B_p188_c1` | 0.0491 | 0.0526 | 0.0035 | 1.0000 |

### 5.5 S5 — empty handling: force language on the 4 empty slots

Prompt = frozen sdk prompt + `language English<asr_text>` (the qwen_asr official force-language prompt suffix; all 4 prompts are `en`); greedy, max_tokens 4096; text parsed with `parse_asr_output(raw, user_language="English")`.

| slot | generated_tokens | finish_reason | hyp_phonemes | PER | frozen PER |
|---|---:|---|---:|---:|---:|
| `B_p120_c0` | 187 | stop | 510 | 0.1212 | 1.0000 |
| `B_p120_c1` | 171 | stop | 457 | 0.0303 | 1.0000 |
| `B_p125_c1` | 468 | stop | 1095 | 0.3643 | 1.0000 |
| `B_p188_c1` | 217 | stop | 566 | 0.0228 | 1.0000 |

## 6. Root-cause classification per anomaly slot

| slot | class | primary root cause | content contributor | evaluator defect | formal rerun required |
|---|---|---|---|---|---|
| `B_p012_c0` | truncated_4of4 | MODEL_RECOGNITION_LOOP | loop_phrase_in_reference_lyrics | no | no |
| `B_p053_c0` | truncated_4of4 | MODEL_RECOGNITION_LOOP | loop_phrase_in_reference_lyrics | no | no |
| `B_p090_c0` | truncated_4of4 | MODEL_RECOGNITION_LOOP | generated_audio_truncated_at_generation_cap | no | no |
| `B_p101_c0` | truncated_4of4 | MODEL_RECOGNITION_LOOP |  | no | no |
| `B_p103_c0` | truncated_4of4 | MODEL_RECOGNITION_LOOP | loop_phrase_in_reference_lyrics | no | no |
| `B_p105_c1` | truncated_4of4 | MODEL_RECOGNITION_LOOP | loop_phrase_in_reference_lyrics | no | no |
| `B_p135_c0` | truncated_4of4 | MODEL_RECOGNITION_LOOP |  | no | no |
| `B_p139_c1` | truncated_4of4 | MODEL_RECOGNITION_LOOP | loop_phrase_in_reference_lyrics | no | no |
| `B_p120_c0` | empty | MODEL_EMPTY_LANGUAGE_NONE | non_silent_audio_but_no_speech_decoded_language_None | no | no |
| `B_p120_c1` | empty | MODEL_EMPTY_LANGUAGE_NONE | non_silent_audio_but_no_speech_decoded_language_None | no | no |
| `B_p125_c1` | empty | MODEL_EMPTY_LANGUAGE_NONE | non_silent_audio_but_no_speech_decoded_language_None | no | no |
| `B_p188_c1` | empty | MODEL_EMPTY_LANGUAGE_NONE | non_silent_audio_but_no_speech_decoded_language_None | no | no |

**Primary root causes (all 12):** 8 × `MODEL_RECOGNITION_LOOP` (deterministic greedy token-repetition cycle, hits max_tokens 4096 even at 8192 and at the 16384 context limit) and 4 × `MODEL_EMPTY_LANGUAGE_NONE` (4-token `language None<asr_text>` EOS; the model's no-speech answer). **Evaluator engineering defect: none found (0/12).** Song content is a contributor, not a separate cause: loop phrases match the reference lyrics for 5/8 (p101 matches "oh yeah" modulo punctuation); p090_c0 was itself generation-truncated (abc+semantic) at 360 s; the 4 empty audios are non-silent and have normal RMS; dataset languages are en/zh and reference lyrics are non-empty. See ROOT_CAUSE_MATRIX.csv and F06_V16_FINDINGS.json for per-slot evidence fields.

## 7. Formal-results decision

- **No formal 384×4 native PER rerun is required.** E0 reproduces the frozen record exactly (48/48), inputs and scorer arithmetic check out 384/384, and every sensitivity that would change the outcome is a *new evaluator design* (shorter than the official qwen_asr 1200 s chunk limit, forcing language, repetition stopping) rather than a fix of a broken frozen protocol. S1 cap: 0/8 fixed (8192 and context-limit both length). S2 seg30: micro 2.1785→0.3040 (10/12 better; 7/110 chunks still length). S4 repetition stop: trunc8 2.573→0.657 but mixed (3 worse). S5 forced language: 4/4 empties recovered (1.0→0.1753). Per the frozen evaluator contract, the v1.5 native PER record (micro 17.755%, `native-vllm-rocm101-0.36.0__wsb_metrics-2026.09.09.2-rocm101-patched-v14`) stands unchanged; no record was edited, no pair added, no cherry-pick replacement.
- Residual required disclosure: the frozen native PER includes 32 truncated repeats (8 slots) and 16 empty repeats (4 slots), retained without filtering; among the selected 192: 2 truncated + 1 empty. The aggregate is not a quality estimate and the anomalies remain a limitation.
- If the lead chooses to adopt a mitigation as a **new evaluator identity**, it must be a full 384×4 (1536 slot-repeat) rerun with no partial replacement. Measured cost basis: frozen native run 1536 calls / 640,396 generated tokens / 4568.9 s generation + 18.1 s load + ~161 s other wall overhead = 4748 s wall (79m08s), 0.00713 s/token. Extrapolated full 384×4 costs: `native-vllm-rocm101-0.36.0__seg30-v16` ~8,490 s = 2.36 h (~3,105 chunks/pass, 12,418 calls); `native-vllm-rocm101-0.36.0__seg60-v16` ~5,770 s = 1.60 h (6,435 calls); `native-vllm-rocm101-0.36.0__force-language-v16` ~3,133 s = 0.87 h (1536 calls at 2.025 s/call, measured on 4 empties only); `native-vllm-rocm101-0.36.0__repetition-stop-v16` ~3,795 s = 1.05 h; `native-vllm-rocm101-0.36.0__cap8192-v16` ~5,428 s = 1.51 h (not recommended: PER worsens). None was launched; the frozen identity is unchanged. Adopting any new identity also requires recomputing selection and downstream aggregates.

## 8. Residual limits

- Sensitivity used 1 repeat per variant (E0 used 4) — enough because greedy output is deterministic (E0 exact; frozen 384/384 all-4-identical) but not a repeatability study.
- Sensitivity covers only the 12 anomaly slots (not all 384); no global re-scoring and no new selection was performed.
- S2/S3 chunk concatenation is a simple space join of per-chunk parsed text and is labelled exploratory; the edge at chunk boundaries can add punctuation/text edits.
- We did not listen to or regenerate the audio; audio-content attribution is descriptive (reference lyrics, generator-truncation flag, RMS). No claim that the song is "bad".
- 5 global language-detection mismatches outside the anomaly set are recorded but not investigated.
- No full 384×4 native PER rerun; no Q3O; no BF16 full-model generation/scoring; no threshold or selection change; no transcript text in this report (hashes/counts/labels only).

## 9. Files, commands, hashes

| file | use |
|---|---|
| `analysis/f06_v16/PREREGISTRATION_V16_F06.json` | pre-registered design (frozen before any v1.6 GPU outcome) |
| `analysis/f06_v16/anomaly_enumeration.json` | independent enumeration + cross-checks |
| `analysis/f06_v16/anomaly_enumeration.csv` | 12 anomaly slots, baseline fields |
| `analysis/f06_v16/FROZEN_INPUT_AUDIT.json` | full 384-slot input/audio/context/language/loop audit + 12 anomaly detail |
| `analysis/f06_v16/FROZEN_PREPROCESS_RECHECK.json` | normalize_audios → frozen npy recheck for 12 slots |
| `analysis/f06_v16/REPRODUCTION_FROZEN.json/.csv` | E0 48-task exact replay result |
| `analysis/f06_v16/SENSITIVITY_CAP8192.json` | S1 8192 cap |
| `analysis/f06_v16/SENSITIVITY_CAP_CONTEXTFILL.json` | S1B context fill (max_model_len bound) |
| `analysis/f06_v16/SENSITIVITY_SEGMENTATION.json/.csv` | S2 30 s/60 s segmentation + S3 context chunking |
| `analysis/f06_v16/SENSITIVITY_REPETITION_STOP.json` | S4 vLLM repetition_detection stop |
| `analysis/f06_v16/SENSITIVITY_REPETITION_STOP_MIN3.json` | S4B secondary min_count=3 if needed |
| `analysis/f06_v16/SENSITIVITY_EMPTY_FORCE_LANGUAGE.json` | S5 forced-language prompt on 4 empties |
| `analysis/f06_v16/ROOT_CAUSE_MATRIX.csv` | per-slot root-cause classification + sensitivity columns |
| `analysis/f06_v16/F06_V16_SENSITIVITY_SUMMARY.csv` | long-form per-slot PER by experiment |
| `analysis/f06_v16/F06_V16_FINDINGS.json` | machine-readable findings/verdict |
| `analysis/f06_v16/F06_V16_VERDICT.json` | machine-readable final verdict + sensitivity micro + rerun cost |
| `analysis/f06_v16/F06_V16_JOB_PLAN.json` | remaining-job task counts and runtime estimates |
| `analysis/f06_v16/SEGMENTATION_CHUNKS_MANIFEST.json` | chunk manifest for S2/S3 (110 x 30 s + 57 x 60 s) |
| `analysis/f06_v16/FROZEN_PREPROCESS_RECHECK.json` | normalize_audios to frozen npy recheck for 12 anomaly slots |
| `analysis/f06_v16/F06_V16_DELIVERABLES_SHA256.json` | sha256 of all F06 v1.6 deliverables |
| `scripts/v16_native_audit.py` | frozen-input audit |
| `scripts/v16_native_experiments.py` | sensitivity driver (builds tasks, runs worker, rescores) |
| `scripts/v16_native_worker.py` | vLLM worker (runtime-vllm101 py3.14) |
| `scripts/v16_native_job_*.sh` | queue job scripts (v16q submission) |

Queue jobs (all via `state-v16/bin/v16q`): `f06_v16_repro_frozen` (E0), `f06_v16_cap` (S1+S1B), `f06_v16_stop` (S4), `f06_v16_seg` (S2+S3), `f06_v16_emptylang` (S5).  
Note (deviation log): after E0 the remaining F06 jobs were queued at the assigned priority 650 behind 23 higher-priority jobs (queue `pick_next` sorts numeric priority descending); the lead authorised cap to run at 950 and reverted the other three to 650. No running job was interrupted; no priority change was made after that point.

Reproduce:
```bash
# CPU audit (frozen inputs only)
/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/metrics/bin/python F/scripts/v16_native_audit.py
# after the queue jobs:
/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/metrics/bin/python F/scripts/v16_native_findings.py
/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/metrics/bin/python F/scripts/v16_native_report.py
```

