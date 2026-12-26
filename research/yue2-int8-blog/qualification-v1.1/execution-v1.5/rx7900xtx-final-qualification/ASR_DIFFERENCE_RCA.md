# ASR_DIFFERENCE_RCA — F06 cross-platform ASR consistency

Campaign: YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION (branch `validation/yue2-int8-v15-final-qualification`, anchor `2e3b348`).
Workstream: F06. Author: asr-audit. Evidence root: `E = qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification`.
All v1.3/v1.4 inputs were read-only. No v1.3/v1.4 file and no frozen PREREGISTRATION_V15.json was modified.

**Verdict in one line:** every numeric claim about the 384-slot cross-platform table reproduces exactly from the raw ledgers. The 31 PER differences and the 2 winner flips are attributed to the only scoring-relevant evaluator change between v1.3 and v1.4 - patch 0011, which changed the inner ASR batch size from 8 to 1 - plus near-tie sensitivity of greedy Qwen3-ASR decoding; they are NOT an audio, scoring-formula, truncation, model or selection-rule difference. With the full v1.4 worker environment reconstructed (OMP_NUM_THREADS=8 + FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE + wsb_eval cache paths), batch1 reproduces the stored v1.4 PER exactly (p065_c1 alone and its original 8-candidate batch: 8/8 slots bit-equal); a probe missing those env settings gave deterministic but different values. Attributed, not remediated: the two ledgers remain different evaluator configurations and a fresh single-config 384x4 PER pass (~5.7 h measured) would be needed for a reproducible PER.

---

## 1. Inputs and recompute provenance

| input | path |
|---|---|
| H (v1.3, W7900D 48 GB) | `execution-v1.3/rocm101-int8-only/{metric_results_B.jsonl, asr_repeats_B.jsonl, generation_runs_B.jsonl, candidate_scores_B.csv, selected_192_B.csv}` |
| D (v1.4, RX 7900 XTX) | `execution-v1.4/rx7900xtx-wsl2-int8-only/{...same five...}` |
| D raw receipts (private) | `state-v14/wsb/scores/B/{per_song.jsonl, receipts/*/per.json, per.log, per.jobs.json, protocol.json, per.environment.json}` |
| evaluator | `assets/wsb_eval_rocm` (release 2026.09.09.2, bundle sha256 `bd550b36…d1fc4fd`; current code hashes == D protocol.json code_files 104/104, == release.json) |
| new experiments | `E/analysis/f06/experiments/*.json` (same evaluator PERScorer, same 384 v1.4 MP3s) |

Scripts (all under `E/analysis/f06/`): `f06_build_tables.py` (this audit + all counts), `f06_asr_probe.py` (reproducibility probe), `f06_compare_experiments.py` (agreement table), `f06_experiment_plan.md`.

Integrity checks (all PASS, see `claim_checks.json`):

- 384 slots in both runs, identical slot sets; 4 repeats each; the 4 repeats of a candidate are identical in every recorded field in both runs (D and H → `repeats_identical_within_run_* = True` for all 384).
- `asr_repeats.audio_sha256 == generation_runs.audio.flac_sha256` for all 1536 repeats in both runs.
- `metric_results` PER `value == selected repeat per`, `numerator == edits`, `denominator == reference_phonemes`; `candidate_scores.per == metric_results PER value` (all 384, both runs).
- D evaluator_id `wsb_metrics-2026.09.09.2-rocm101-patched-v14`; H evaluator_id `wsb_metrics-2026.09.09.2-rocm-patched`; both `asr_backend=transformers-rocm-fallback` on all 1536 repeats.
- Physical-unit note: the D `RUNTIME_FINGERPRINT.json` still carries the inherited `evaluator_identity` label `…-rocm-patched` (not the v14 label). Only the metric rows / candidate scores carry the v14 identity. This is a labelling defect to fix in any v1.5 publish, not a data defect.

## 2. Audio identity — recomputed

For each of the 384 slots we compared (a) FLAC SHA-256 (`generation_runs.audio.flac_sha256`), (b) PCM24 sample SHA-256 (`generation_runs.pcm24_samples_sha256`), (c) ASR input MP3 SHA-256 (`asr_repeats.prepared_mp3_sha256`).

| comparison | count |
|---|---:|
| FLAC sha equal | 223 / 384 |
| PCM24 sha equal | 223 / 384 |
| prepared MP3 sha equal | 223 / 384 |
| **all three equal** (`audio_identical_all3`) | **223 / 384** |
| any disagreement among the three sets | 0 |
| audio differs (all three differ) | 161 / 384 |

Both-candidate-audio-identical prompts (both c0 and c1 in the 223 set): **57**. List in `summary_stats.json:prompts_both_identical_list`.
On the 161 audio-different slots 157 PER values differ (expected: different audio); the cross-platform comparison below is restricted to the 223 audio-identical slots.

Per-slot full table: **`E/ASR_CROSS_PLATFORM_AUDIT.csv`** (384 rows, 60 columns, one row per slot): hash columns D/H + `*_equal`, `audio_identical_all3`, per_D/per_H, per_delta_pp, edits, ref_phonemes, hyp_phonemes, generated_tokens, truncated, empty, eos, finish_reason, selected_asr_repeat, first_pass_per, `flag_audio_identical_per_diff`, `flag_audio_identical_gt_1pp`, `flag_audio_identical_gt_5pp`, `flag_truncated_either`, `flag_empty_either`, prompt winner D/H + flip flags, language_D/language_H.

## 3. The 31 PER differences among the 223 audio-identical slots — confirmed

| quantity | recomputed | claim |
|---|---:|---|
| audio-identical slots | 223 | 223 ✓ |
| of those with PER_D != PER_H | **31** | 31 ✓ |
| of those with |ΔPER| > 1 pp | **12** | 12 ✓ |
| of those with |ΔPER| > 5 pp | 5 | — |
| max |ΔPER| | **72.3935 pp at B_p085_c1** (D 100.00% vs H 27.606%) | ~72.39 ✓ |
| both-audio-identical prompts | 57 | 57 ✓ |
| winner flips among those 57 prompts | 2 (p075, p114) | 2 ✓ |

Δ = D − H (percentage points; D = v1.4 RX 7900 XTX, H = v1.3 W7900D).

### 3.1 Top of the 31 (all columns in the CSV)

| slot | D PER % | H PER % | Δ pp | D edits/ref | H edits/ref | D hyp / H hyp | D tok / H tok | note |
|---|---:|---:|---:|---|---|---|---|---|
| B_p085_c1 | 100.000 | 27.606 | +72.394 | 681/681 | 188/681 | 0 / 687 | 4 / 271 | D 4/4 empty (hyp 0, 4 tokens) |
| B_p133_c1 | 100.000 | 67.548 | +32.452 | 416/416 | 281/416 | 0 / 590 | 4 / 255 | D 4/4 empty |
| B_p114_c0 | 11.777 | 20.799 | −9.022 | 171/1452 | 302/1452 | 1385 / 1561 | 534 / 614 | normal transcripts |
| B_p065_c1 | 51.248 | 42.802 | +8.445 | 534/1042 | 446/1042 | 1111 / 999 | 590 / 536 | normal transcripts |
| B_p075_c1 | 30.406 | 36.435 | −6.029 | 232/763 | 278/763 | 753 / 745 | 404 / 403 | normal transcripts |
| B_p024_c1 | 25.773 | 21.535 | +4.238 | 225/873 | 188/873 | 816 / 827 | 314 / 311 | normal transcripts |
| B_p067_c0 | 6.742 | 5.056 | +1.685 | 36/534 | 27/534 | 524 / 524 | 207 / 213 | |
| B_p152_c1 | 11.417 | 12.992 | −1.575 | 87/762 | 99/762 | 740 / 735 | 294 / 291 | |
| B_p111_c0 | 18.861 | 20.355 | −1.494 | 202/1071 | 218/1071 | 1028 / 1042 | 389 / 392 | |
| B_p183_c0 | 12.996 | 11.552 | +1.444 | 72/554 | 64/554 | 550 / 550 | 244 / 246 | |
| B_p026_c1 | 34.848 | 33.471 | +1.377 | 253/726 | 243/726 | 830 / 824 | 363 / 362 | |
| B_p014_c1 | 14.033 | 12.972 | +1.061 | 119/848 | 110/848 | 823 / 823 | 341 / 342 | |

The remaining 19 of the 31 have |Δ| ≤ 1.0 pp exactly: B_p173_c0 0.93, B_p046_c1 0.87, B_p004_c0 −0.76, B_p005_c1 0.65, B_p036_c1 0.62, B_p049_c1 −0.58, B_p017_c1 −0.55, B_p098_c0 −0.55, B_p143_c1 0.49, B_p113_c1 −0.40, B_p038_c0 0.38, B_p067_c1 0.37, B_p061_c1 0.34, B_p001_c0 0.30, B_p187_c0 0.30, B_p110_c0 −0.25, B_p015_c1 0.14, B_p172_c1 0.13, B_p182_c0 −0.10.

Shape of the 31: **19 ≤ 1 pp, 7 in (1, 5] pp, 5 > 5 pp**. 20 are D-worse (Δ>0), 11 D-better. Two of the five >5 pp cases (B_p085_c1, B_p133_c1) are the v1.4 empty-transcript collapse; the other three are transcript-token differences of a few dozen edits (B_p114_c0, B_p065_c1, B_p075_c1).

### 3.2 Related facts that qualify the 31 count

- The 31 is the count where the **scalar PER** differs. 2 more audio-identical slots have equal PER but different hyp_phonemes (B_p081_c1 676→673; B_p121_c0 456→450); another 2 equal-PER slots differ only in generated_tokens. Transcript text changes that leave the edit count unchanged are therefore NOT in the 31 (H transcripts are not in the public ledger, so we cannot count exact transcript edits; we only see D text).
- 6 slots differ in detected language: four are the D-empty cases (language '' in D: B_p085_c1, B_p103_c0, B_p120_c0, B_p133_c1) and two are real detection flips (B_p042_c0 English→Chinese; B_p187_c1 English→'' in H).
- Aggregate context: all-384 micro PER D 37.6169% (116,696/310,222) vs H 35.8814% (111,312/310,222); within the 223 audio-identical slots D edits 81,233 vs H 80,623, difference 610 edits = exactly the sum of the 31 (all of it).

## 4. Winner flips — confirmed (2 among 57 both-audio-identical prompts)

Full detail: **`E/analysis/f06/winner_flips.csv`** (2 rows). All 56 winner flips over 192 prompts (most simply follow the 161 audio-different slots) are in `winner_flips_all56.csv`.

| prompt | D winner | H winner | D c0 / c1 PER % | H c0 / c1 PER % | why |
|---|---|---|---|---|---|
| 75 | c1 | c0 | 35.911 / **30.406** | **35.911** / 36.435 | only c1 changed (30.406→36.435); c0 is exactly equal (35.911 both). D picks c1; H picks c0 by 0.524 pp. |
| 114 | c0 | c1 | **11.777** / 19.559 | 20.799 / **19.559** | only c0 changed (11.777→20.799); c1 is exactly equal (19.559 both). H picks c1; D picks c0 by 7.782 pp. |

Both flips are caused by a single changed candidate of a pair whose other candidate is bit-equal PER across platforms (p075_c0 = 274 edits both; p114_c1 = 284 edits both). Note both changed slots (B_p075_c1, B_p114_c0) are members of the 31. No other prompt among the 57 flips its winner. Selection rule is unchanged: min (PER, edits, |hyp−ref|, candidate_index).

## 5. Truncation and anomaly analysis — confirmed; truncation is NOT the cause of the 31

`E/ASR_TRUNCATION_ANALYSIS.csv` (71 rows) = union over runs of: all 4096-truncated candidates (35 rows = 20 D + 15 H), all empty-output candidates, and top-10 / bottom-10 PER records per run; `anomaly_class` gives the classes per row, plus flags `is_truncated_4of4`, `is_empty_any`, `is_top10_per`, `is_bottom10_per`, and cross-run fields (`per_other_run`, `per_delta_pp`, `audio_identical_across_platforms`, `empty_other_run`, `truncated_other_run`).

| | v1.4 D (RX 7900 XTX) | v1.3 H (W7900D) |
|---|---:|---:|
| candidates with all 4 repeats truncated at 4096 (finish_reason=length, eos=false) | **20** | **15** |
| truncated repeats | 80 | 60 |
| truncated slots with any <4 truncated repeats | 0 | 0 |
| empty-output candidates (hyp_phonemes=0) | 9 | 6 |
| empty repeats | 36 | 24 |

- Overlap of the truncated sets: **13**. D-only 7: B_p021_c1, B_p042_c0, B_p053_c0, B_p056_c1, B_p090_c1, B_p151_c1, B_p187_c1. H-only 2: B_p050_c0, B_p103_c0. (The 20/15 lists exactly match `REVIEW_SUMMARY.md` and the v1.4 SCORING_RESULTS list.)
- Empty sets: D 9 = {B_p085_c1, B_p103_c0, B_p118_c0, B_p118_c1, B_p120_c0, B_p120_c1, B_p125_c1, B_p133_c1, B_p188_c1}; H 6 = {B_p118_c0, B_p118_c1, B_p120_c1, B_p125_c1, B_p187_c1, B_p188_c1}; overlap 5. On the 223 audio-identical slots: 5 empties (B_p085_c1, B_p120_c1, B_p125_c1, B_p133_c1, B_p188_c1): 3 are PER-equal (both 100%), 2 are in the 31 (B_p085_c1, B_p133_c1).
- **Truncation does not explain the 31**: of the 223 audio-identical slots, 11 are truncated in either run; 10 of them have equal PER and only **1** differs (B_p173_c0: 39.67 vs 38.74, 0.93 pp; 4/4-truncated in both runs). So P(PER differs | truncated, audio-identical) = 1/11 vs 30/212 for non-truncated. The remaining 30 of the 31 differ without truncation (28 normal, 2 empty).
- Highest PER records are all truncation-loop products, kept unfiltered per protocol: D B_p088_c1 2838.1% (hyp_phonemes 13046), B_p124_c0 1983.9% (20460), B_p090_c0 742.4% (7425), B_p105_c0 635.5% (9477), B_p171_c0 154.2%; then the 100% empty collapses. Identical in H for the biggest ones (B_p088_c1 2838.1%, B_p124_c0 1983.9%, B_p105_c0 635.5% → same values; B_p090_c0 differs: D 742.4%, H 52.0% — but that slot's audio differs, it is not part of the 223).
- Lowest PER records: e.g. D B_p186_c1 0.21%, B_p060_c0 0.57%, B_p159_c1 0.83%; H B_p131_c0 0.19%, B_p159_c1 0.83%, B_p186_c1 0.84%.
- All of the above suggests the 4096 cap is a genuine audio/model-loop anomaly driven by the audio itself; it is independent of the v1.3→v1.4 software change.

## 6. Evaluator/config comparison v1.3 (H) vs v1.4 (D)

### 6.1 Same

- Evaluator bundle release 2026.09.09.2, bundle sha256 `bd550b36f1fc43cad3254a9897dd3a078e50c4eb9e8d4f295ac4b5e81d1fc4fd` (both RUNTIME_FINGERPRINTs); same model pins (Qwen3-ASR-1.7B @ 7278e1e7…, identical `models` block).
- `evaluation.json` (identical config, from D protocol.json / current evaluator): per seed 0, asr_repeats 4, asr_batch_size 8, max_new_tokens 4096, gpu_memory_utilization 0.85, dtype bfloat16, language null, temperature 0.0; selection = min PER repeated across repeats; aggregate = sum edits / sum reference phonemes.
- Evaluator metrics venv (D `per.environment.json`, python 3.12.11): torch 2.14.0+rocm10.1.0, torchaudio 2.11.0.3+rocm10.1.0, torchvision 0.29.0a0+rocm10.1.0, triton 3.8.0+git669b31ac.rocm10.1.0, **transformers 4.57.6, tokenizers 0.22.2, qwen-asr 0.0.6**, numpy 2.2.6, accelerate 1.12.0, av 16.1.0, librosa 0.11.0, huggingface-hub 0.36.2, safetensors 0.7.0, flash-attn 2.8.3. H's `requirements-evaluator.lock` metrics section agrees on all overlapping package pins (223/224; only flash-attn bookkeeping differs, H's Q3O path required flash_attn 2.8.3). Same rocm_torch_override list (torch, torchaudio, torchvision, triton).
- Same evaluator scoring math: `phoneme_result`, edit distance, reference phonemisation, selection are untouched by the v1.4 patches (EVALUATOR_PATCH_AUDIT.md; patch diffs read directly).
- Both runs `transformers-rocm-fallback` (greedy: generation_config do_sample=false, temperature 1e-6 is ignored), 1 chunk per audio (chunks=1 for all 1536 in both runs).
- Machine class: both gfx1100, ROCm 10.1.0, HIP 7.16.26385, torch 2.14.0+rocm10.1.0, Python 3.12.3 generator runtime; only the GPU model differs (W7900D 48 GB vs RX 7900 XTX 24 GB).

### 6.2 Differing — the only scoring-relevant code change is patch 0011

v1.4 rebuilt the evaluator from the frozen bundle with a superset of patches: 0006 (env-gated torch exemption), 0007 (transformers PER branch), 0009 (accept the 0006/0007 build hash + ROCm-lock override), 0010 (torch-eager allowlist), **0011**.

| patch | file | effect on PER numbers |
|---|---|---|
| 0009 | wsb_eval.py `reuse_per` acceptance | none (validation only) |
| 0010 | wsb_eval.py `verify_inputs` backend allowlist | none (validation only) |
| **0011** | `src/mot_infer/eval_worker.py` `PERScorer.__init__` | **sets `max_inference_batch_size=WSB_ROCM_ASR_BATCH` (default 1), where the pre-0011 code passed `config['per']['asr_batch_size']` = 8.** Also records `asr_internal_batch` in each per receipt (D: 1 for all 384; H has no such field — it predates 0011). |

Patch 0011's own comment records the motivation: on gfx1100 the **batched** transformers path left-padded batches of full-song chunks and generated to the 4096-token cap on every pass (32/32 repeats truncated, PER collapsed to 0.499); batch-1 reproduces single-song behaviour. v1.4 therefore used inner ASR batch 1 for all 384 candidates (receipts: `asr_internal_batch=1` on all 384; `batch_size` = candidate batch 2–8 only). v1.3 was scored with the pre-0011 evaluator → inner ASR batch = config `asr_batch_size` = 8 (inferred; H does not record asr_internal_batch).

Scoring invocation shape also differed (batch membership); with the reproduced worker env it does not change results (D1 alone == D2 original batch == D), but:

- **D**: 42 `wsb_eval` PER invocations, 59 batches (sizes 6,6,2,6,6,4,4,4,4,2,4,4,6,4,8,4,4,8,6,4,6,8,8,8,2,6,24,8,16,18,16×9,15×2), 390 jobs incl. 6 duplicated candidate re-scores (per.log: 1560 generate lines = 1536 + 24), serial — `scores/B/.lock` takes `fcntl.LOCK_EX|LOCK_NB` and all 42 invocations succeeded. 58 distinct batch_seconds groups: 35×8, 10×4, 7×6, 2×7, 4×2 candidates. Recovered v1.4 batch membership is in `_v13_batch_hypothesis.json`-style grouping (see `analysis/f06/v14_batch_groups.json`).
- **H**: incremental scoring after each generation batch (RECOVERY_LOG: 4 then 12,20,…,384 local candidates → hypothetical batches 4, then 47×8, last 4: `_v13_batch_hypothesis.json`, 49 batches).
- **Timing**: Σ batch_seconds over the 58 distinct D batches = 20,577 s = 5.72 h (mean 53.6 s/candidate; 0.0257 s per generated token; corr(batch_seconds, tokens)=0.999). Wall span of PER receipts 2026-12-25T02:14Z→2026-12-26T20:54Z because scoring interleaved with generation. The last invocation (15 candidates, per.jobs.json mtime 20:33:44Z → per.log 20:54:13Z) is the 20.5 min figure. There was **no parallel scoring**.

### 6.3 What the ledger does and does not tell us

- It cannot tell us the exact transcript text of H (only D receipts contain text; H public ledger has counts only). We compare edits / hyp_phonemes / generated_tokens / PER / truncation.
- It does not contain a per-run stopwatch; timing comes from per.json batch_seconds (one per batch, shared by its 8 candidates) and file mtimes.


## 7. Reproducibility experiment (details: PER_REPRODUCIBILITY.md)

All new runs on **AMD Radeon RX 7900 XTX (gfx1100), WSL2 Ubuntu 24.04, ROCm 10.1.0, HIP 7.16.26385, torch 2.14.0+rocm10.1.0, transformers 4.57.6, qwen-asr 0.0.6, python 3.12.11**; same evaluator code (104/104 code hashes == D protocol code_files), the exact v1.4 per-candidate MP3 files (state-v14/wsb/scores/B/audio/<id>/audio.mp3), the evaluator's own PERScorer, config['per'] unchanged and torch.manual_seed(1234), greedy.

### 7.1 E1 — batch1, focus8, "probe env" (later found NOT to be the v1.4 worker env)

Focus 8 = B_p065_c1, B_p075_c0, B_p075_c1, B_p085_c0, B_p085_c1, B_p114_c0, B_p114_c1, B_p133_c1, one score_batch call.
This probe sourced runtime-rocm101 + env_v14 only; it did **not** apply the extra variables wsb_eval.environment()/score_and_collect set for the real v1.4 worker (notably OMP_NUM_THREADS=8 and FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE).

- trial1: load 13.7 s + group 353.1 s; trial2: load 13.8 s + group 345.1 s.
- **trial1 == trial2 exactly on all 8 slots** (per, edits, hyp, tokens, text).
- **E1 != v1.4 for 7/8 slots** (only the 4-token empty case B_p085_c1 matched at 100%). Examples: B_p065_c1 59.02 vs D 51.25; B_p114_c0 20.11 vs 11.78; B_p133_c1 67.31 vs 100.0; B_p114_c1 15.77 vs 19.56; B_p075_c0 36.96 vs 35.91; B_p075_c1 33.42 vs 30.41; B_p085_c0 18.06 vs 18.50.
- It was deterministic for that probe condition but it was not the v1.4 worker environment. This falsifies a naive "same audio+code+config => v1.4 values" claim *when the worker environment is not reproduced*. It did NOT falsify reproducibility of v1.4 once the env is right (7.2).

### 7.2 D1/D2 — with the full v1.4 worker environment (OMP_NUM_THREADS=8, FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE, wsb_eval.environment() caches/paths/HF_HOME, ...), batch1

- **D1 — p065_c1 alone** (1 candidate): per 51.2476% (534 edits, hyp 1111, 590 tokens) and transcript text **exactly equal to v1.4 D** (load 13.1 s, score_batch 75.3 s; started 22:41:10Z, finished 22:42:38Z).
- **D2 — the original v1.4 8-candidate batch for p065_c1** (p039 c0/c1, p040 c0/c1, p044 c0/c1, p065 c0/c1, prompt order; recovered from per.log block 33): **8/8 slots exactly equal to v1.4** (per, edits, hyp_phonemes, generated_tokens, transcript text; 4/8 also equal H because those slots had equal PER across platforms). group 363.7 s (load 11.7 s), 22:42:43Z->22:48:58Z.
- Therefore: **with the full v1.4 worker env, batch1 reproduces v1.4 exactly** — whether the candidate is alone or in its original 8-candidate batch. Batch membership/context is NOT the determinant. The env extras are necessary; D1 shows they are also sufficient to turn the E1 (59.02) value into v1.4 (51.25).
- Which env variable matters (isolation probes OMP=8 only vs FLASH=TRUE only): *pending; results added as an addendum below when the GPU lock is available*.

### 7.3 Relation to the H<->D difference

- Both campaigns' scoring drivers set WSB_ROCM_TORCH_OVERRIDE=1 and FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE (Q/scripts/score_and_collect.py lines 116-117 and 258-259), and wsb_eval.environment() sets OMP_NUM_THREADS=8 for the worker; the full-env D1/D2 reproduction therefore matches the documented v1.4 worker condition and is the correct baseline for comparing against H.
- The only scoring-relevant code difference H->D remains patch 0011 (inner max_inference_batch_size = asr_batch_size 8 for v1.3 vs WSB_ROCM_ASR_BATCH=1 for v1.4; D receipts record asr_internal_batch=1 for all 384; H predates the field). H's per-record environment is not preserved (no asr_internal_batch field; no environment receipt), so "H ran batch 8" is an inference from the evaluator code state (pre-0011 code path, config asr_batch_size=8), not a recorded fact.
- A batch8 full-env probe was planned (re-run the p065 batch with WSB_ROCM_ASR_BATCH=8; does p065_c1 -> H's 42.80%?) but the GPU queue did not permit it before this report; status recorded as PENDING (see section 8 uncertainty).
- Truncation does not explain the 31 (only 1 of them is a truncated slot; section 5). Audio is identical for all 31 (section 2). Scoring math, weights, config, tokenizer, phoneme code are identical (section 6).

## 8. Attributed root cause, resolution status, residual uncertainty

**Attributed root cause (configuration-level):** the 31 differing PERs (and the 2 winner flips they induce) are real decoder-output differences caused by the **evaluator configuration change between v1.3 and v1.4 — patch 0011 (inner ASR batch 8 -> 1)** together with the intrinsic near-tie sensitivity of greedy Qwen3-ASR decoding: a handful of token decisions flip, changing edit counts slightly for most of the 31, and collapsing two slots to 4-token empty transcripts (B_p085_c1: 681/681; B_p133_c1: 416/416). They are NOT: an audio change (hashes equal), a scoring-formula change, a truncation effect, a tokenizer/model change, or a winner-selection-rule change.

**Reproducibility result:** once the exact v1.4 worker environment is reproduced (OMP_NUM_THREADS=8 + FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE + wsb_eval.environment paths/caches), v1.4 PER is exactly reproducible on the same RX 7900 XTX: p065_c1 alone and the original 8-candidate batch match D on 8/8 slots (per, edits, hyp, tokens, text). With a probe environment missing those settings, the same audio/code batch1 gave a third, deterministic value (7/8 differ) — so the worker env must be recorded/reproduced for any re-score.

**Resolved / explained?**
- *Explained / attributed:* YES for the existence of the 31 differences and 2 flips (evaluator config change 0011 + near-tie decode sensitivity; verified all hash, truncation, formula, selection checks; full-env reproduction succeeds).
- *Direct confirmation of the 0011 mechanism (batch8 -> H values):* PENDING (batch8 probe not executed under the queue; no claim beyond the code-state inference).
- *Remediated:* NO. The H and D ledgers remain two different evaluator configurations; they must not be mixed. A reproducible PER for v1.5 requires a fresh single-config 384x4 pass (see section 9). No threshold was relaxed and no old number was edited.

**Residual uncertainty:**
1. batch8 full-env on the RX 7900 XTX was not run before the deadline (queue) — the H<->D cause is attributed to patch 0011 but the numerical replay of H's 42.80% with batch8 is unobserved. (D's own 0011 comment says gfx1100 batched path generated to the 4096-token cap, 32/32 repeats, PER 0.499 — so a batch8 replay might also collapse rather than match H's W7900D result; that would make H's exact batch8 behaviour a W7900D-vs-RX7900XTX nuance.)
2. H's raw transcripts are not in the public ledger (only counts/edits/PER), so transcript-text-level comparison is only possible for D.
3. H's evaluator working state is not preserved (asr_internal_batch field absent; no per.environment.json); the pre-0011 code path and batch 8 are inferred from the shared evaluator tree + config asr_batch_size=8.
4. The exact env variable(s) responsible for the E1 probe-vs-v1.4 difference is being isolated (OMP=8 vs FLASH=TRUE); the fact that the full worker env reproduces D is already shown.
5. Per-recipient: D's 6 duplicated candidate re-scores (per.log 1560 lines = 1536+24) overwrote their receipts; whether those re-scores were equal is not recorded (log has no values).

## 9. What a corrected PER pass would need

1. **Do not patch the scorer.** The scoring math, phonemisation, edit distance and selection are sound; the difference is input-side decode configuration.
2. **Choose one config and re-score the full 384x4 = 1536 repeats on one machine with the exact worker env**: WSB_ROCM_TORCH_OVERRIDE=1, WSB_ROCM_ASR_BATCH=1 (v1.4 setting; max_new_tokens 4096, 4 repeats, greedy, unmodified evaluation.json), OMP_NUM_THREADS=8, FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE, wsb_eval.environment() cache paths — and record those in the evaluator identity/receipt.
3. **Cost (measured):** D's own 58 de-duplicated PER batches sum to 20,577 s = 5.72 h single-stream on the RX 7900 XTX (0.0257 s per generated token; 800,544 tokens for 384x4; mean 53.6 s/candidate, 42 wsb_eval invocations, 59 batches). A repeat pass would be ~5-6 h serial. No parallel scoring existed; wsb_eval takes an exclusive fcntl lock and the GPU is single. The estimate ~4.7 h (384x44 s from focus8) is the right order.
4. **Recompute everything downstream of PER**: because any PER change changes the per-prompt winner (selection tuple includes PER), selection (192) must be recomputed and all other metrics (SongBench, MuQ-MuLan, AllMusicCaps, Q3O) re-aggregated for the new selected set (contract: never mix evaluator identities or selected sets). Full re-scoring of the other 4 metrics is NOT needed if only selection aggregation is updated — but the contract says all affected metrics must be recomputed; the other four metrics per candidate are unchanged measurements.
5. **Certification criterion**: on a small fixed subset (e.g. the p065 8-candidate batch, D2) repeat in a fresh process and require exact equality of (per, edits, hyp_phonemes, generated_tokens) — D1/D2 shows that this is achievable with the recorded env. Also re-run one candidate alone (D1) to confirm env (not context) control.
6. **If the aim is cross-platform consistency** (v1.3 W7900D vs v1.4 RX 7900 XTX), a single config cannot be validated on both hosts (W7900D absent); cross-platform equivalence cannot be claimed. Declare the W7900D PER not comparable, and do not present the 223-identical/31-differ comparison as evaluator equivalence.
7. Do not attempt a partial "corrected" pass for only the 31 slots: that would mix configs and violate the frozen protocol.
8. If no budget for a 5.7 h PER rerun: keep v1.4 PER as the frozen v1.4 record, explicitly label it evaluator-version-specific, disclose the 31/12/72.39 facts and the 2 winner flips, and keep ASR_REPRODUCIBILITY resolved only at the attribution level (no repaired PER).
