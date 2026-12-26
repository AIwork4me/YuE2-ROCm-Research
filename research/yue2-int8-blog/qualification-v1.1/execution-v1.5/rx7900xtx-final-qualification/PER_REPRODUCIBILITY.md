# PER_REPRODUCIBILITY — F06 same-audio ASR repeat experiment

Campaign: YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION (branch validation/yue2-int8-v15-final-qualification), workstream F06.
New runs executed on **AMD Radeon RX 7900 XTX (gfx1100) in WSL2 Ubuntu-24.04, ROCm 10.1.0**.
All v1.3/v1.4 inputs were read-only; new outputs live under E/analysis/f06/experiments/.

## 0. Questions and answers

Q1: Is the 31-slot v1.3→v1.4 PER difference (of 223 audio-identical slots) an evaluator-nondeterminism artefact or a configuration difference?
A: It is a **configuration difference** (the only scoring-relevant change is evaluator patch 0011: inner ASR batch 8 → 1), amplified by near-tie sensitivity of greedy Qwen3-ASR decoding. The evaluator is deterministic when the worker environment is reproduced exactly.

Q2: Can the stored v1.4 PER be reproduced on the same RX 7900 XTX from the same audio?
A: **Yes — if the full v1.4 worker environment is reproduced.** D1 (p065_c1 alone, batch1, full env) and D2 (its original 8-candidate v1.4 batch, batch1, full env) match v1.4 exactly on 8/8 slots (per, edits, hyp_phonemes, generated_tokens, transcript text).
Without those environment extras (E1 probe: OMP_NUM_THREADS unset→12 threads, FLASH_ATTENTION_TRITON_AMD_ENABLE unset, different cache paths), the same audio/code/batch1 gave a different but perfectly repeatable result (trial1 == trial2; 7/8 differ from v1.4). Therefore the worker env is part of the reproducibility condition and must be recorded.

Q3: Does batch context matter at inner batch 1?
A: No: D1 (candidate alone) and D2 (original 8-candidate batch) give identical v1.4 values; the 8-candidate D2 reproduced all 8 slots. Batch size at the score_batch level does not change the numbers when inner batch=1.

## 1. Machine identity (applies to every new run)

| item | value |
|---|---|
| GPU | AMD Radeon RX 7900 XTX, gfx1100, 25,728,102,400 B, 1 GPU |
| platform | Windows 11 + WSL2 Ubuntu-24.04 |
| ROCm / HIP | ROCm 10.1.0 / HIP 7.16.26385 |
| torch / torchaudio / torchvision / triton | 2.14.0+rocm10.1.0 / 2.11.0.3+rocm10.1.0 / 0.29.0a0+rocm10.1.0 / 3.8.0+git669b31ac.rocm10.1.0 |
| evaluator metrics venv | Python 3.12.11; transformers 4.57.6, tokenizers 0.22.2, qwen-asr 0.0.6, numpy 2.2.6, accelerate 1.12.0, librosa 0.11.0, flash-attn 2.8.3 |
| evaluator code | assets/wsb_eval_rocm release 2026.09.09.2; 104/104 code hashes equal D protocol.json code_files and release.json (wsb_eval.py efb89042…, eval_worker.py 8482d261…, i.e. with patch 0011) |
| audio inputs | the exact v1.4 per-candidate MP3s: state-v14/wsb/scores/B/audio/<id>/audio.mp3 (per_song.jsonl audio_path; prepared_mp3_sha256 matches the v1.4 ledger) |
| scoring model | Qwen3-ASR-1.7B @ 7278e1e70fe206f11671096ffdd38061171dd6e5 (same frozen evaluator assets) |
| GPU concurrency | none: each probe runs inside E/scripts/v15_gpu_run.sh (flock on state-v15/gpu.lock); times below are from the probe's own stamps |

## 2. Protocol

- Driver: E/analysis/f06/experiments/f06_asr_probe.py. It imports the frozen evaluator's own mot_infer.eval_worker.PERScorer (the exact class wsb_eval.py _worker builds), calls configure(EVAL_ROOT) and torch.manual_seed(config['seed']) (config seed = 1234), then constructs PERScorer(EVAL_ROOT, config) with configs/evaluation.json unchanged: per = {seed: 0, asr_repeats: 4, asr_batch_size: 8, max_new_tokens: 4096, gpu_memory_utilization: 0.85, dtype: bfloat16, language: null, temperature: 0.0}.
- Decoding: greedy (generation_config do_sample=false; temperature=1e-6 is the ignored flag v1.4's log also warns about). No sampling RNG. The 4 repeats are 4 independent transcribe() calls; within a run they are identical (see below) exactly like the 1536 repeats of both ledgers.
- Per group, the probe calls scorer.score_batch(rows) exactly like eval_worker.run: transcribe(audio=paths, language=None) 4 times; chunks=1 for every audio; phoneme_result(...) (same reference phonemisation, edit distance, min-PER selection).
- No caches: every probe process loads a fresh model, builds a fresh PERScorer and calls score_batch directly (no wsb_eval receipt cache is consulted).
- Every probe JSON stores: per slot per, edits, reference_phonemes, hyp_phonemes, language, text, raw_chunks (text, generated_tokens, finish_reason), generated_tokens, truncated, finish_reasons, first_pass_edits/per, selected_asr_repeat; plus stage stamp (UTC times, load_seconds, WSB_ROCM_ASR_BATCH, rocm_asr_internal_batch, torch/transformers/GPU).

### Experiment matrix

| id | what | WSB_ROCM_ASR_BATCH | group | environment |
|---|---|---:|---|---|
| E1 trial1 | focus8, fresh process | 1 | focus8 (prompt order) | runtime-rocm101 + env_v14 only (probe env): OMP_NUM_THREADS unset (torch 12 threads), FLASH_ATTENTION_TRITON_AMD_ENABLE unset, HF_HOME = f06 _experiments/hf_home |
| E1 trial2 | same, second fresh process | 1 | focus8 again | same |
| D1 | p065_c1 alone | 1 | 1 candidate | full v1.4 worker env: OMP_NUM_THREADS=8, FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE, HF_HOME/XDG/NUMBA/TORCHINDUCTOR/TRITON/TORCH_EXTENSIONS/VLLM/CUDA/YUE2_EVAL caches as wsb_eval.environment() sets, PATH=evalroot/bin:$PATH, MOT_BUNDLE=evalroot, VLLM_HOST_IP=127.0.0.1, GLOO/NCCL_SOCKET_IFNAME=lo, HF_HUB_DISABLE_TELEMETRY, VLLM_NO_USAGE_STATS, DO_NOT_TRACK, VLLM_WORKER_MULTIPROC_METHOD=spawn |
| D2 | p065_c1's original v1.4 8-candidate batch (p039,p040,p044,p065 both c0/c1, prompt order) | 1 | 8 candidates | same full v1.4 worker env |
| ISO-OMP | p065_c1 alone | 1 | 1 candidate | E1 probe env + OMP_NUM_THREADS=8 only (pending) |
| ISO-FLASH | p065_c1 alone | 1 | 1 candidate | E1 probe env + FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE only (pending) |

focus8 = B_p065_c1, B_p075_c0, B_p075_c1, B_p085_c0, B_p085_c1, B_p114_c0, B_p114_c1, B_p133_c1.
The original v1.4 batch for p065_c1 was recovered from state-v14/wsb/scores/B/per.log block 33 (16-candidate worker invocation whose first 8 jobs are p039 c0/c1, p040 c0/c1, p044 c0/c1, p065 c0/c1) and score_B.log "Starting per: 16 candidates"; its batch_seconds = 362.91 s (all 8 share it); verified identical to the batch_seconds group recovered from per.json receipts (analysis/f06/v14_batch_groups.json).

### Calls made (new ASR work, no cache)

| experiment | candidates | repeats | chunk transcripts | generate() invocations |
|---|---:|---:|---:|---:|
| E1 trial1 | 8 | 4 | 32 | 32 (inner batch 1 -> one sequence per generate) |
| E1 trial2 | 8 | 4 | 32 | 32 |
| D1 | 1 | 4 | 4 | 4 |
| D2 | 8 | 4 | 32 | 32 |
| total so far | 25 candidate-instances | | 100 candidate-repeats | 100 |

(Plus pending ISO probes: 2 × 4 chunk transcripts if they run.)

## 3. Results — E1 (batch1, focus8, probe env, two fresh processes)

Times: 2026-12-26 22:11:28Z→22:17:35Z (trial1; load 13.7 s, score_batch 353.1 s); 22:17:39Z→22:23:39Z (trial2; load 13.8 s, score_batch 345.1 s).

| slot | v1.4 D % | v1.3 H % | trial1 % | trial2 % | trial1==D | trial1==H |
|---|---:|---:|---:|---:|---|---|
| B_p065_c1 | 51.2476 | 42.8023 | 59.02 | 59.02 | no | no |
| B_p075_c0 | 35.9109 | 35.9109 | 36.96 | 36.96 | no | no |
| B_p075_c1 | 30.4063 | 36.4351 | 33.42 | 33.42 | no | no |
| B_p085_c0 | 18.5022 | 12.3348 | 18.06 | 18.06 | no | no |
| B_p085_c1 | 100.000 | 27.6065 | 100.00 | 100.00 | yes | no |
| B_p114_c0 | 11.7769 | 20.7989 | 20.11 | 20.11 | no | no |
| B_p114_c1 | 19.5592 | 19.5592 | 15.77 | 15.77 | no | no |
| B_p133_c1 | 100.000 | 67.5481 | 67.31 | 67.31 | no | no |

- trial1 == trial2 exactly on all 8 slots (per, edits, hyp_phonemes, generated_tokens, transcript text); 4/4 repeats identical within each trial.
- trial1 matches v1.4 on 1/8 only (B_p085_c1: both empty, 681/681 edits, 4 tokens) and v1.3 on 0/8.
- E1 used only runtime-rocm101 + env_v14; it did NOT apply wsb_eval.environment()'s OMP_NUM_THREADS=8 or score_and_collect's FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE. It is therefore not the v1.4-equivalent environment.

## 4. Results — D1/D2 (full v1.4 worker env, batch1)

- **D1 — p065_c1 alone** (1 candidate): 22:41:10Z→22:42:38Z, load 13.1 s, score_batch 75.3 s. per 51.2476% (534 edits, hyp 1111, 590 tokens) — **exactly v1.4** (text equal too).
- **D2 — original v1.4 8-candidate batch**: 22:42:43Z→22:48:58Z, load 11.7 s, group 363.7 s (v1.4 batch_seconds 362.91). **8/8 slots exactly equal v1.4**:

| slot | D (v1.4) % | H (v1.3) % | D2 new % | D2==D | D2==H |
|---|---:|---:|---:|---|---|
| B_p039_c0 | 32.2957 | 32.2957 | 32.2957 | yes | yes |
| B_p039_c1 | 28.9235 | 28.9235 | 28.9235 | yes | yes |
| B_p040_c0 | 32.0631 | 11.5637 | 32.0631 | yes | no |
| B_p040_c1 | 5.3876 | 5.3876 | 5.3876 | yes | yes |
| B_p044_c0 | 35.5200 | 35.5200 | 35.5200 | yes | yes |
| B_p044_c1 | 26.9600 | 42.7200 | 26.9600 | yes | no |
| B_p065_c0 | 25.3359 | 27.9271 | 25.3359 | yes | no |
| B_p065_c1 | 51.2476 | 42.8023 | 51.2476 | yes | no |

- D1 (alone) and D2 (original batch) both reproduce v1.4 exactly → **batch membership is not the determinant**; the full worker env is sufficient (and necessary versus E1).
- D2 also reproduces H on 4/8 slots — exactly the 4 whose H and D PER are equal (the other 4 are among the 31 differing slots: p040_c0, p044_c1, p065_c0, p065_c1).

## 5. Determinism verdict

1. **Within a fixed condition**: deterministic exactly. E1 trial1 == trial2 (fresh processes, 8/8) and 4/4 repeats identical; D1 == D2 == v1.4 for all overlapping slots; all 1536 repeats of D and H are per-candidate identical.
2. **v1.4 reproduction**: YES with the full v1.4 worker env at batch1: D1 (1 candidate alone) and D2 (8 candidates) match v1.4 on 8/8 slots incl. transcript text. This corrects the earlier E1-only reading: the E1 mismatch was an environment-provenance mistake in the probe (it lacked wsb_eval.environment()/score_and_collect settings), not evaluator nondeterminism.
3. **Batch context at inner batch 1**: no effect (D1 alone == D2 original batch == D).
4. **Environment**: the worker environment is part of the reproduction condition. Which variable matters is being isolated (ISO-OMP vs ISO-FLASH); see addendum below.
5. **Cross-platform (H vs D)**: with the env fixed, the remaining difference is the evaluator configuration change 0011 (inner ASR batch 8 for v1.3 vs 1 for v1.4) + near-tie decode sensitivity. The direct batch8 replay from the H side is pending (queue); see RCA §8.

## 6. Agreement artifacts

- E/analysis/f06/reproducibility_agreement.csv: every new result row (experiment, group, batch env, per_new, edits_new, hyp_phonemes_new, generated_tokens_new, per_D, edits_D, hyp_phonemes_D, generated_tokens_D, per_H, edits_H, hyp_phonemes_H, generated_tokens_H, match flags for D and H).
- Raw: experiments/e1_v14_repro_batch1_trial{1,2}.json, diag_d1_p065_c1_alone_fullenv.json, diag_d2_p065_v14_orig_batch_fullenv.json; pending diag_d4_omp_only.json, diag_d5_flash_only.json.

## 7. Residual

- ISO-OMP / ISO-FLASH isolation is pending (GPU queue). The full-env conclusion does not depend on it.
- batch8 full-env replay (would directly confirm patch 0011 produced H's values) is pending.
- H's transcripts are not publicly stored; comparisons with H use per/edits/hyp/tokens only.
- The two environment branches differ in several settings at once; naming the exact numeric driver is desirable but not required for the reproducibility verdict (full env works; the E1 env does not).

## 8. Addendum — env isolation (pending)

[filled when ISO-OMP / ISO-FLASH results arrive]
