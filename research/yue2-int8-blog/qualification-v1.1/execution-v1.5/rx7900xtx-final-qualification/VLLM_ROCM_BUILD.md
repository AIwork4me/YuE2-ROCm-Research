# VLLM_ROCM_BUILD — F05 native ROCm vLLM feasibility, build and runtime verification

- Campaign: `YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION`
- Author: teammate `vllm-native` (F05)
- Device: AMD Radeon RX 7900 XTX, gfx1100, 24 GB, WSL2 Ubuntu-24.04, ROCm 10.1.0 (HIP 7.16.26385)
- Start UTC: 2026-12-26T22:03Z; evidence root E = `execution-v1.5/rx7900xtx-final-qualification/`

> STATUS: **F05 COMPLETE — NATIVE_PER_PASS with version deviation (vLLM 0.36.0+rocm101, not 0.19.1)**. 1536/1536 native PER rows produced 2026-12-26T23:35:27Z → 2026-12-27T00:54:35Z via sequential vLLM (max_num_seqs=1, kv_cache_memory_bytes=2.5e9, sdk prompt, greedy 4096). Native micro PER 17.755% (55,081/310,222) vs v1.4 fallback 37.617%; NOT transcript-equivalent (independent native protocol). See §6.3 + NATIVE_PER_RUN_LOG.md + NATIVE_PER_QUALIFICATION.json.

## 1. Question

Can the frozen WildSongBench PER evaluation for Qwen3-ASR-1.7B be run on the **native ROCm vLLM**
path on RX 7900 XTX / WSL2 / ROCm 10.1.0? The v1.4 PER was produced by the `transformers-rocm-fallback`
path (Qwen3-ASR-1.7B via transformers), which is explicitly NOT native vLLM (`NATIVE_PER` not PASS).
Target version in the mission: native ROCm vLLM 0.19.1.

## 2. Wheel availability survey (2026-12-26/27 UTC)

| URL | Result |
|---|---|
| `https://wheels.vllm.ai/rocm/` | index root: vllm, torch 2.14.0+rocm10.1.0, triton, rocm-sdk-* 10.1.0, amd-aiter, flash-attn, ... (ROCm commit `770a0d5eab903ce8c34f7fd24334cb190dabae94`) |
| `https://wheels.vllm.ai/rocm/vllm/` | **only** `vllm-0.36.0+rocm101-cp314-cp314-manylinux_2_34_x86_64.whl` (226,131,397 B, sha256 `efe645db1dc8a0f2262d358884c77264a90bec81ceca4e4c7764ed82eb7734f2`) |
| `https://wheels.vllm.ai/rocm/nightly/rocm101/vllm/` | only nightly `vllm-0.36.0rc1.dev879+g20a55dfe0.rocm101` (ROCm commit `20a55dfe...`) |
| `https://wheels.vllm.ai/rocm/0.19.1/` | exists, only `rocm721/` (ROCm 7.2.1) |
| `https://wheels.vllm.ai/rocm/0.19.1/rocm721/vllm/` | `vllm-0.19.1+rocm721-cp312-cp312-manylinux_2_35_x86_64.whl` (ROCm commit `b1388b1f...`; torch `2.10.0+git8514f05`, cp312) |
| vLLM ROCm install docs @ `770a0d5e` | ROCm 10.1 wheels: nightly only, **Python 3.14 required**; ROCm 7.2.x wheels: Python 3.12 |

**Conclusion.** vLLM 0.19.1 exists only on the ROCm 7.2.1 / Python 3.12 stack (`vllm-0.19.1+rocm721-...`, torch 2.10.0+git8514f05).
It cannot be installed in the frozen ROCm 10.1.0 environment (`runtime-rocm101`, Python 3.12.3, torch
2.14.0+rocm10.1.0); no ROCm 10.1 wheel for 0.19.1 exists in any index; installing ROCm 7.2.x is forbidden
by the mission. The only installable native ROCm vLLM for ROCm 10.1 is **0.36.0+rocm101** (stable wheel,
commit `770a0d5eab903ce8c34f7fd24334cb190dabae94`). It is used under a separate protocol addendum
(`analysis/f05/NATIVE_VLLM_PREREG.md`) and is never called 0.19.1.

**Good news for the model path:** vLLM 0.36.0 ships a native Qwen3-ASR implementation upstream:
`vllm/model_executor/models/qwen3_asr.py` (`Qwen3ASRForConditionalGeneration`, `SupportsTranscription`),
`tests/models/multimodal/generation/test_qwen3_asr.py`, recipe `recipes/models/Qwen/Qwen3-ASR-1.7B.yaml`
(model_id Qwen/Qwen3-ASR-1.7B, min_vllm_version 0.16.0). So the native path does not need the
`qwen_asr==0.0.6` vllm-backend (which pins vllm==0.14.0 and is incompatible with 0.36.0).

## 3. Isolated runtime built (`/home/rocm/yue2-int8-blog-1.4/runtime-vllm101`)

- Nothing in `runtime-rocm101`, the evaluator bundle, `.venvs/metrics` or v1.3/v1.4 evidence was modified.
- Tool: uv 0.8.22 from `assets/wsb_eval_rocm/bin/uv` (bundled, read-only use).
- Python: `uv python install 3.14 --no-bin` → CPython **3.14.0rc3** (`cpython-3.14.0rc3-linux-x86_64-gnu`, 33.1 MiB), installed under `runtime-vllm101/python`.
- Venv: `uv venv --python 3.14 --seed --managed-python runtime-vllm101/venv`.
- Install: `uv pip install --python runtime-vllm101/venv/bin/python vllm --extra-index-url https://wheels.vllm.ai/rocm/ --upgrade` (this was rerun with `-v`; `vllm[audio]` extras were NOT separately installed in the end — see note).
- Result: **254 packages**, venv 22 GB, uv cache 22 GB.
- Key freeze (`runtime-vllm101/LOCK_pip_freeze.txt`, 254 lines):

```
vllm==0.36.0+rocm101
torch==2.14.0+rocm10.1.0
torchaudio==2.11.1+rocm10.1.0
torchvision==0.29.2+rocm10.1.0
triton==3.8.0+git669b31ac.rocm10.1.0
transformers==5.27.1
tokenizers==0.23.3
numpy==2.4.6
safetensors==0.8.0
rocm==10.1.0
rocm-sdk-core==10.1.0
rocm-sdk-libraries==10.1.0
rocm-sdk-device-gfx1100==10.1.0 (and 8 other gfx device wheels, required by wheel metadata)
amd-aiter==0.1.31.post1
amdsmi==27.1.0+7da43026
```

- Wheel metadata requires all 9 `torch[device-gfx*]` / `rocm[device-gfx*]` extras, so all 9
  `rocm-sdk-device-gfx*` wheels (each ~200-300 MB) were installed. Total download 22 GB.
- Note: `vllm[audio]` extras (av/scipy/soundfile/soxr/mistral_common[audio]) were not installed;
  audio is fed to vLLM as pre-normalized 16 kHz mono float32 numpy arrays produced by the frozen
  evaluator's own `qwen_asr.inference.utils.normalize_audios` (metrics venv, librosa), so vLLM's
  own audio-file loader is not needed.
- The vLLM wheel's own requirements hold `transformers<5.28.0,>=5.18.0` → resolved 5.27.1 (not the
  frozen evaluator transformers 4.57.6; that's fine: evaluator PER scoring stays in the 3.12 metrics venv).

## 4. Build attempts / errors (chronological, append-only)

1. `uv python install 3.14` OK (cpython 3.14.0rc3). `uv venv` OK.
2. `uv pip install ... vllm --extra-index-url https://wheels.vllm.ai/rocm/ --upgrade` (uv 0.8.22, no -v):
   after 7 minutes the log showed only the env line and cache stuck at 100 MB. Killed and re-ran with `-v`.
   The verbose log showed the resolver backtracking heavily (torch/torchvision selected 38 times,
   setuptools-rust/setuptools conflict), then resolving all 9 device extras (rocm[device-gfx90a] ... gfx1201).
   Resolution completed: **Prepared 254 packages in 9m 41s**; downloads completed (22 GB); installation OK.
   Log: `runtime-vllm101/logs/03b_vllm_install_verbose.log` (huge).
3. Attempt to download uv 0.14.0 from GitHub releases failed twice (curl 56 / timeout) — abandoned; uv 0.8.22 worked.
4. `unzip` not installed in WSL — used Python `zipfile` to read wheel metadata.
5. Transient `raw.githubusercontent.com` curl timeout during a parallel download; retried/not blocking.
6. `import vllm` warning about `torchcodec` missing — benign (no torchcodec, audio passed as numpy).

## 5. Runtime verification (see `E/VLLM_RUNTIME_VERIFICATION.json`, `analysis/f05/runtime_verify.json`)

`E/analysis/f05/runtime_verify.json` (run under `v15_gpu_run.sh f05-vllm-runtime-verify`, exit 0):

- Python 3.14.0rc3; torch 2.14.0+rocm10.1.0; torch.version.hip = 7.16.26385 (identical HIP to the frozen env);
- torch.cuda.is_available() = true; device_count = 1; device name `AMD Radeon RX 7900 XTX`;
  gcnArchName `gfx1100`; total_memory 25,728,102,400 B; 48 multi-processors; 24 GB band;
- vllm.platforms.current_platform = `RocmPlatform`; is_rocm=True; is_cuda=False; device_name=rocm; device_type=cuda;
- `/dev/dxg` present, `/dev/kfd` absent; HSA_OVERRIDE_GFX_VERSION unset; no ROCm 7.x;
- vllm 0.36.0 (dist-info 0.36.0+rocm101); 254 packages frozen in `runtime-vllm101/LOCK_pip_freeze.txt`;
- runtime fingerprint: `38f00c7a68ca51b5cd085bb238e2de14a706425c656fb44c65f0f7af5fa08294`
  (`analysis/f05/runtime_fingerprint.json`);
- runtime verification result: **ROCm platform + RX 7900 XTX gfx1100 + HIP 7.16.26385 confirmed**
  (this does NOT yet prove native PER).

## 6. Native Qwen3-ASR engine proof

`E/analysis/f05/probe_run.log`, `probe_raw_engine.json`, `probe_raw.jsonl`.

**Engine load SUCCEEDED** (vLLM V1 engine, load 83.17 s):

- `vllm 0.36.0` engine: `Initializing a V1 LLM engine (v0.36.0)`, uniproc executor, world_size=1;
- `model_config.architectures` = `['Qwen3ASRForConditionalGeneration']`; dtype `torch.bfloat16`;
  max_model_len 16384; gpu_memory_utilization 0.85; enforce_eager False; enable_prefix_caching False;
  max_num_seqs 1; limit_mm_per_prompt {'audio': 1}; seed 0;
- vLLM logs: attention backend override to TRITON_ATTN (ROCM_ATTN also available);
  encoder cache 8192 tokens profiled with 1 audio item; torch.compile (inductor) 35.23 s; weights loaded;
- device: `AMD Radeon RX 7900 XTX`, gcnArchName gfx1100.

**First real audio inference FAILED inside the audio encoder (EngineCore crash).**

- input: probe wav `B_p075_c0` (224.519 s, 16 kHz mono float32, normalized by the frozen evaluator's
  `qwen_asr.inference.utils.normalize_audios`, 1 chunk at 1200 s cap), prompt = SDK chat prompt
  (`<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n`),
  SamplingParams(temperature=0.0, max_tokens=4096);
- EngineCore raised: `torch.AcceleratorError: CUDA error: invalid argument`
  (`hipErrorInvalidValue`) at `qwen3_omni_moe_thinker.py:569 embed_audio_features`:
  `F.gelu(self.conv2d1(padded_feature))` → `F.conv2d(input, weight, bias, stride, padding, ...)`;
- tensor context: audio has 22400 mel frames (n_window=50 → chunk_size=100 → 224 chunks);
  `padded_feature` after `input_features.T.reshape(...).contiguous().transpose(1, 2).unsqueeze(1)` is
  shape (224, 1, 128, 100), **non-contiguous bf16**; conv2d1 = Conv2d(1, 480, kernel 3, stride 2, padding 1);
- the EngineCore process died; all 20 probe attempts (10 slots × sdk/vllm) returned EngineDeadError
  (20 error rows in `probe_raw.jsonl`), no transcript was produced at this stage.
- At this point native proof was NOT achieved. **RESOLVED LATER (see §6.1–6.2):** after `kv_cache_memory_bytes=2.5e9`,
  a native single-audio transcript WAS produced (B_p108_c1, PER 0.02075), and the formal 1536 native PER run
  COMPLETED (see §6.3): `E/asr_repeats_native_B.jsonl` has 1536 rows; NATIVE_PER_PASS = PASS.

**Root-cause debugging initiated after this failure** — see §6.1 below.

### 6.3 Formal 1536 native PER — COMPLETE (NATIVE_PER_PASS, version deviation)

- Run: lock acquired 2026-12-26T23:35:27Z → finished 2026-12-27T00:54:35Z (4748 s); sequential `max_num_seqs=1`.
- 1536/1536 rows in `E/asr_repeats_native_B.jsonl` (384 slots × 4 repeats), 0 errors, all4-identical 384/384 slots.
- Batching was rejected by the pre-registered validation (batch4 nondeterminism; see `BATCH_VALIDATION_RESULT.md`);
  sequential `max_num_seqs=1` used.
- Timing: engine load 18.05 s (compile cache warm); generation sum 4568.9 s; mean 2.97 s/call; generated tokens 640,396;
  audio 346,914.1 s; RTF 0.0132 (~76× realtime).
- PER (canonical best-of-4, evaluator PerScorer): **native micro 17.755% (55,081 / 310,222), macro mean 18.909%,
  median 6.378%** vs v1.4 fallback micro 37.617%, macro 38.068%, median 16.498%.
- Agreement native vs fallback: best text exact 4/384; hyp phoneme count equal 27/384; per exact 7/384;
  native better 360, worse 17, equal 7. Truncated repeats: 32 native (8 all-4-truncated slots) vs 80 fallback (20 slots).
- → **native PER is NOT transcript-equivalent to the v1.4 transformers-rocm-fallback**; it is a new independent PER
  protocol (much lower PER).
- Deliverables: `asr_repeats_native_B.jsonl`, `asr_native_per_candidates.csv` (384-row PER table), `NATIVE_PER_RUN_LOG.md`,
  `NATIVE_PER_QUALIFICATION.json` (verdict PASS), `analysis/f05/native_per_report.json`.

## 7. Reproduce

```bash
# 1. env (already built, 22 GB): runtime-vllm101/
R=/home/rocm/yue2-int8-blog-1.4/runtime-vllm101
$R/venv/bin/python -c 'import vllm, torch; print(vllm.__version__, torch.__version__, torch.version.hip)'
# 2. runtime verification
$R/venv/bin/python E/analysis/f05/f05_runtime_verify.py E/analysis/f05/runtime_verify.json
# 3. probe
$R/venv/bin/python E/analysis/f05/f05_engine_probe.py --out E/analysis/f05/probe_raw.jsonl --variants sdk,vllm ...
# 4. formal runner (metrics venv python 3.12; inside v15_gpu_run.sh)
/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/metrics/bin/python E/scripts/run_native_per_v15.py --phase all
```

## 8. Honest limits

- This is **not vLLM 0.19.1**; it is vLLM 0.36.0+rocm101 on ROCm 10.1.0 / Python 3.14.0rc3 (separate addendum).
- WSL2 `/dev/dxg` (no `/dev/kfd`), no ROCm 7.x, no fake kfd.
- Native proof requires loaded model + GPU worker + actual audio inference + decoding (not just import),
  see `E/VLLM_RUNTIME_VERIFICATION.json`.
### 6.1 Root-cause debugging (append-only)

1. Standalone conv2d repro `analysis/f05/f05_debug_conv.py` (no vLLM, ~24 GB free) — **all cases PASSED**:
   contiguous bf16 (224,1,128,100) 3.19 s; transposed non-contiguous bf16 OK; contiguous-after-transpose OK;
   batches n=8/32/112 OK; fp32 full OK (`analysis/f05/f05_debug_conv.log`).
   → conv2d itself (shape / layout / dtype) is NOT the fault.
2. Hypothesis: memory pressure from default KV-cache allocation at gpu_memory_utilization=0.85
   (weights ~4.4 GiB + ~15 GB KV cache leaves only ~3.6 GB headroom for the audio encoder).
3. Retry with **kv_cache_memory_bytes=2,500,000,000** (2.5e9): engine loaded 77.9 s; KV cache 21,760 tokens
   (1.33x concurrency for 16,384-token requests); **first audio SUCCESS** (B_p108_c1, 132.24 s):
   generated 215 tokens, finish_reason stop, 5.037 s, prompt_tokens 1734;
   transcript begins `language English<asr_text>I walked the shore with empty hands, ...`.
   → root cause = memory pressure at default KV allocation; capped KV leaves room for the audio encoder conv.
4. Note: actual audio feature length for B_p075_c0 was 22451 frames → 225 chunks (not 224) → prompt 2934 tokens.

### 6.2 Fixed native path — single-audio proof (first native transcript)

- settings: same as §6 but with `kv_cache_memory_bytes=2500000000`; prompt='sdk'; SamplingParams(temperature=0.0,
  max_tokens=4096); max_num_seqs=1; enable_prefix_caching=False; gpu_memory_utilization=0.85; dtype bfloat16;
  max_model_len=16384; enforce_eager=False; seed=0; limit_mm_per_prompt={'audio':1}.
- input: `B_p108_c1` (EN, 132.24 s, 16 kHz mono float32 from evaluator normalize_audios).
- result: 215 generated tokens, finish_reason stop, 5.037 s (RTF 0.0381 ≈ 26x realtime), prompt_tokens 1734.
- evidence: `analysis/f05/probe_retry.jsonl`, `probe_retry.log`, `probe_retry_engine.json`, `probe_retry_compare.json`,
  `f05_debug_conv.log`, `f05_debug_outcome.json`, `patches/f05_conv_contiguous.patch` (not needed / not applied).
- equivalence vs v1.4 fallback (same audio, same reference tokens via PerScorer): native PER 0.02075 (edits 11 /
  ref 530, hyp phonemes 532) vs fallback PER 0.06415; tokens 215 vs 206; both `stop`; text NOT identical
  (e.g. 'I walked the shore ... picked up dreams like broken bends' vs 'I walk the shore ... stuck dreams like broken bands').
  → **transcript-level equivalence is NOT exact on this sample** (native is better on PER). prompt template sha256
  `0f4c636e27aa9873c9cfdec51e4bebde56f2b7ee7f466b209f9225fcdfe3b52d`; prompt_tokens 16 (before audio expansion).
  The alternative vllm/no-system-turn prompt was NOT tested (the first probe died before variant 2 ran).
- Next: 384 x 4 = 1536 native calls with the fixed settings (runner `E/scripts/run_native_per_v15.py`, pending lead slot).