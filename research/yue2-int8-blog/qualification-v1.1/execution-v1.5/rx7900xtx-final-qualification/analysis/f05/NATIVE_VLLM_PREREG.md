# F05 — NATIVE ROCm vLLM PER qualification: protocol addendum (vLLM 0.36.0+rocm101)

- Status: **FROZEN_BEFORE_FORMAL_RUN**
- Recorded UTC: 2026-12-26T22:14:02Z (before any formal native PER row is written)
- Author: teammate `vllm-native` (F05)
- Campaign: `YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION`
- Parent protocol: `PREREGISTRATION_V15.json` (not modified) + `MISSION.md` §7 (F05)
- Evidence root (E): `execution-v1.5/rx7900xtx-final-qualification/`
- Scope: additive, separately-versioned **native ROCm vLLM** evaluation path for WildSongBench PER, Qwen3-ASR-1.7B, RX 7900 XTX (gfx1100), WSL2 Ubuntu-24.04, ROCm 10.1.0.

## 1. Required version deviation (the specified vLLM 0.19.1 is not installable on ROCm 10.1.0)

The frozen mission target is *native ROCm vLLM 0.19.1*. On 2026-12-26/27 UTC the public wheel
indices were checked:

| Index | Observation |
|---|---|
| `https://wheels.vllm.ai/rocm/vllm/` | exactly one wheel: `vllm-0.36.0+rocm101-cp314-cp314-manylinux_2_34_x86_64.whl` (commit `770a0d5eab903ce8c34f7fd24334cb190dabae94`, 226,131,397 bytes, sha256 `efe645db1dc8a0f2262d358884c77264a90bec81ceca4e4c7764ed82eb7734f2`) |
| `https://wheels.vllm.ai/rocm/nightly/rocm101/vllm/` | exactly one nightly wheel: `vllm-0.36.0rc1.dev879+g20a55dfe0.rocm101` (ROCm commit `20a55dfe...`) |
| `https://wheels.vllm.ai/rocm/0.19.1/` | only `rocm721/` (ROCm 7.2.1) index; no `rocm101` variant for 0.19.1 |
| vLLM ROCm install docs @ 770a0d5e | ROCm 10.1 wheels exist only as nightlies and require **Python 3.14**; ROCm 7.2.1 wheels use Python 3.12 |

* vLLM 0.19.1 exists only as a ROCm 7.2.1 / Python 3.12 wheel (`rocm721`), which is incompatible with
  the frozen ROCm 10.1.0 environment (`runtime-rocm101`, Python 3.12.3, torch 2.14.0+rocm10.1.0).
  Installing ROCm 7.2.x is forbidden (`MISSION.md` §1), and no source build is possible inside the
  frozen ROCm 10.1.0 stack for 0.19.1.
* Therefore the native path uses **vLLM 0.36.0+rocm101** — the only published ROCm 10.1 wheel — with
  vLLM's own upstream **Qwen3-ASR** implementation (`vllm/model_executor/models/qwen3_asr.py`,
  `Qwen3ASRForConditionalGeneration`, `SupportsTranscription`; recipe `recipes/models/Qwen/Qwen3-ASR-1.7B.yaml`).
* This is a **different native vLLM version**, and it is never described as 0.19.1. Any text that
  needs the version says `native ROCm vLLM 0.36.0+rocm101`.
* Version-difference equivalence must be demonstrated empirically (see §5): same checkpoint, same
  audio bytes, same reference text, same PER tokenizer/phoneme code, greedy decoding, 4096-token cap,
  4 repeats; transcript-level comparison against the frozen `transformers-rocm-fallback` rows.

## 2. Isolated runtime (no changes to frozen environments)

- Root: `/home/rocm/yue2-int8-blog-1.4/runtime-vllm101` (new, dedicated).
- Python: CPython 3.14.0rc3 (uv-managed, `cpython-3.14.0rc3-linux-x86_64-gnu`), uv 0.8.22.
- vLLM: `0.36.0+rocm101` from the wheel above (sha256 `efe645d...734f2`), source commit
  `770a0d5eab903ce8c34f7fd24334cb190dabae94`.
- Bundled stack from the same ROCm 10.1 wheel index: torch 2.14.0+rocm10.1.0, torchaudio
  2.11.1+rocm10.1.0, torchvision 0.29.2+rocm10.1.0, triton 3.8.0+git669b31ac.rocm10.1.0,
  ROCm SDK 10.1.0 wheels (rocm-sdk-core / rocm-sdk-libraries / rocm-sdk-device-gfx1100),
  flash_attn 2.8.4, amd-aiter 0.1.31.post1, amdsmi 27.1.0+7da43026 (exact freeze list:
  `runtime-vllm101/LOCK_pip_freeze.txt`; recorded in `E/VLLM_RUNTIME_VERIFICATION.json`).
- Isolation: does **not** use, import or modify `runtime-rocm101` (generator env), the evaluator
  `.venvs/metrics` (Python 3.12.11), the evaluator bundle code/weights, or v1.3/v1.4 evidence.
- No ROCm 7.2.x, no rocm724 binaries; WSL2 `/dev/dxg` only; never a fake `/dev/kfd`.
- GPU access: every GPU process is wrapped by `E/scripts/v15_gpu_run.sh` (flock
  `state-v15/gpu.lock`, log `state-v15/gpu_jobs.jsonl`); one heavy GPU job at a time.
- The frozen `PREREGISTRATION_V15.json` is untouched.

## 3. Frozen inputs and identity

| Input | Value |
|---|---|
| 384 candidate audios | `state-v14/wsb/eval_views/B/B_pNNN_cN/audio.flac` |
| audio identity | SHA-256 verified 384/384 against `state-v14/wsb/evaluation_inputs_B.jsonl` (`audio_flac_sha256`), 0 missing 0 mismatch (see `analysis/f05/inputs_fingerprint.json`) |
| `evaluation_inputs_B.jsonl` sha256 | `3a02eea640c925cdc1c3fab88cd259db61244142f0c59b4a67130846637df9e6` |
| `wsb_slots_B_384.csv` sha256 | `aa3603050e596f64d2b64d7f7442da44386bee9cae2b814812689b7487567eda` |
| v1.4 fallback ledger (comparison only) | `asr_repeats_B.jsonl` sha256 `6464c6fba76da485dbbbf481bc0a7d4e7a1a96c8c63c19fea8946cb9419ec80e` |
| fallback transcripts (comparison only) | `state-v14/wsb/scores/B/receipts/wsb_*_r*_s*/per.json` → `result.asr_repeats[*].text`, `raw_chunks`, `phonemes` (384 receipts) |
| Model | `.../evaluation_models/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/7278e1e70fe206f11671096ffdd38061171dd6e5`, revision `7278e1e70fe206f11671096ffdd38061171dd6e5` |
| Model files | 10 files, 4,703,055,333 bytes; `config.json` sha256 `2e74a751...52712f`, `chat_template.json` sha256 `75a8cfca...c58ff` (full manifest `analysis/f05/inputs_fingerprint.json`) |
| Audio length | 384 audios, total 86,728.5 s, mean 225.9 s, min 68.7 s, max 360.0 s → all < 1200 s ⇒ 1 chunk each under the frozen SDK chunk rule (`MAX_ASR_INPUT_SECONDS=1200`) |

The 384 audio `audio_sha256` equal the v1.4 PER rows' `audio_sha256`. Reference lyrics are the frozen
`target.reference_lyrics` used by the evaluator (taken from the same evaluation records).

## 4. Native vLLM proof required (must all be present before any PER claim)

1. `vllm` is the installed 0.36.0+rocm101 package (`vllm.__file__` inside runtime-vllm101);
2. `current_platform` is the ROCm platform; `torch.cuda.is_available()` true; device name
   `AMD Radeon RX 7900 XTX`, gfx arch `gfx1100`;
3. the loaded model class is `Qwen3ASRForConditionalGeneration` from
   `vllm.model_executor.models.qwen3_asr`; engine stats show GPU worker (device `cuda:0` / ROCm);
4. the Qwen3-ASR checkpoint was really loaded (model path/revision, weight files);
5. at least one real audio inference produced generated token ids, a decoded transcript and a
   finish reason; engine profiling/worker logs; no CPU fallback.
6. all evidence recorded as JSON in `E/VLLM_RUNTIME_VERIFICATION.json` + `analysis/f05/` logs.

Importing vllm alone is explicitly NOT proof.

## 5. Prompt-form equivalence probe (before formal 1536)

`qwen_asr` SDK (used by the v1.4 `transformers-rocm-fallback`) builds its chat prompt with the
model chat template, which ALWAYS emits an empty system turn:

```
<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n
```

vLLM 0.36's native transcription prompt (`get_generation_prompt`) omits the empty system turn and
uses its audio placeholder; the vLLM Qwen3-ASR offline example also adds a newline after
`<|audio_end|>`:

```
<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n
```

Probe design (no formal rows written): choose **16 candidate audios** covering zh/en and the v1.4
anomalies (B_p075_c0/c1, B_p114_c0/c1, B_p085_c1, B_p133_c1 + 10 spread across prompt indexes).
For those audios run the vLLM engine with (a) the SDK chat-template prompt (empty system turn)
and (b) the vLLM-native prompt (no system turn). Compare each to the v1.4 fallback transcript
(repeat 0 and all 4 repeats) by: exact text equality, whitespace-stripped equality, phoneme-sequence
equality, and PER computed with the identical evaluator `PerScorer`/`edit_distance`.
Choose the prompt form with transcript agreement; report exact numbers. If neither matches
non-trivially (e.g. <50% exact text match) the equivalence claim is NOT made and the outcome is
reported as a prompt-semantics difference, not silently accepted.

Decoding: greedy (`SamplingParams(temperature=0.0, max_tokens=4096)`), no forced language
(`language=None`), no context (`context=""`), no stop strings; effective `max_new_tokens=4096`.
Same as frozen evaluator `per.max_new_tokens=4096`, `temperature=0.0`, `language=null`.

## 6. Formal 1536 raw row protocol (only after probe + timing reported and lead confirms)

- 384 candidate slots × 4 independent repeats = 1536 calls; `repeat_index` 0..3.
- Each repeat is a separate real `LLM.generate` engine call on the same audio bytes (one chunk).
  No caching, no copying old rows, no fallback transcript as input.
- Append-only ledger `E/asr_repeats_native_B.jsonl`: one JSON row per (slot_id, repeat_index);
  resumable by skipping completed pairs; each row carries a content identity and runtime
  fingerprint. No row is deleted or overwritten; failures logged in `E/FAILURE_LEDGER.jsonl`.
- Row fields (aligned to v1.4 `asr_repeats_B.jsonl`): `schema`, `campaign_id`, `arm`, `asr_backend`
  (`native-vllm-rocm101-0.36.0`), `evaluator_identity`, `runtime_fingerprint`, `slot_id`,
  `prompt_index`, `candidate_index`, `repeat_index`, `seed`, `audio_sha256`, `prepared_mp3_sha256`
  (if available), `text`, `raw_text` (before parse), `language`, `hyp_phonemes`,
  `reference_phonemes`, `edits`, `per`, `generated_tokens`, `finish_reason`, `eos`, `truncated`,
  `empty`, `chunks`, `status`, `timing_s`.
- `truncated = (finish_reason == "length")` — identical to frozen evaluator semantics
  (`annotate_per_termination`: `finish_reason == 'length'`).
- PER: exactly evaluator `historical_per.PerScorer.tokens()` (g2p_en + pypinyin, frozen vendor
  code) and `historical_per.edit_distance()`; `per = edits / len(reference phonemes)`.
  This runs in the frozen metrics venv Python 3.12.11 (read-only evaluation), not in the vLLM env.
- Text post-processing: exact copy of `qwen_asr.inference.utils.parse_asr_output` semantics: strip,
  `detect_and_fix_repetitions`, split at first `<asr_text>`, language from `language ...` line,
  hypothesis text = remainder stripped. Language is merged across chunks (1 chunk here).
- `repeat_index` selection is NOT done by this addendum; the frozen evaluator selection
  (minimum PER, tie by repeat index) applies unchanged.
- Aggregate reporting: mean/micro PER, agreement vs v1.4 fallback, per-repeat determinism,
  truncation/empty counts, language distribution.

## 7. Acceptance rules (no relaxation of any frozen numeric threshold)

- `VLLM_RUNTIME_VERIFICATION.json` records runtime truth; `NATIVE_PER_QUALIFICATION.json` records
  the F05 verdict. `NATIVE_PER_PASS` requires 1536/1536 complete native vLLM PER rows in
  `E/asr_repeats_native_B.jsonl` derived from a real GPU vLLM 0.36.0+rocm101 engine, with the
  equivalence probe reported. If the formal run cannot be completed within authorization,
  verdict is `BLOCKED`, never PASS.
- If the native transcript semantics differ non-trivially from the frozen fallback semantics, we
  report the difference and do not claim equivalence.
- The version target (0.19.1) is not met and is reported as a **deviation**, never as PASS of 0.19.1.

## 8. Not claimed

- Not vLLM 0.19.1; not the same `qwen_asr` vllm backend; not a re-score of v1.4 results.
- No claim about W7900D or any other GPU; no ROCm 7.x.
- Existing v1.3/v1.4 evidence is not modified.

## 9. Deviation log (append-only)

- 2026-12-26T22:14:02Z — prereg frozen. No formal native row exists yet.
