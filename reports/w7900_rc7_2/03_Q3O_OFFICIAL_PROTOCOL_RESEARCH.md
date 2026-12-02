# RC7.2 M3.0 — Q3O Official Protocol Research (Sources & Findings)

All findings below are traceable to frozen local artifacts or upstream
source code; community speculation was not used as evidence.

## 1. Official protocol (frozen evaluator bundle, byte-verified)

Source: `/data/yue2/benchmark/WildSongBench/evaluation/wsb_metrics`
(release.json `2026.09.09.2`, all code file hashes re-verified in M0/M2).

* **Scorer**: `vendor/wsb_q3o.py::PaperQ3OScorer` ("Paper Control"):
  frozen candidate-specific weights (1536 rows = 192 prompts x 8 systems,
  sha256-pinned, per-row `object_hash(weight_judgement)` verified), seed /
  sample / target binding, audio sha check, `render_score_prompt` over
  `open_format_qwen35_omni_judge.txt`, madmom MIREX key worker,
  `finish_judgement` (native Q3O + traditional-key "paper" score).
* **Judge engine (official)**: vLLM 0.14.0 V0 (`VLLM_USE_V1=0`),
  `Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f79…`, BF16, greedy
  (temperature 0, top_p 1, top_k -1), max_tokens 1024,
  max_model_len 32768, max_num_seqs 1, seed 1234, gpu_mem 0.86, tp 1,
  flash_attn 2.8.3 admission gate.
* **Audio input (official)**: local MP3 file ->
  `qwen_omni_utils.process_mm_info` (librosa 16 kHz mono) ->
  vLLM's Qwen3-Omni multimodal processing: **pads the waveform to a hop
  multiple (160), defaults `truncation=False`, and overrides
  `feature_attention_mask` with `ones(num_frame)`** — i.e. the judge
  hears the FULL song (source:
  `vllm/model_executor/models/qwen3_omni_moe_thinker.py::_call_hf_processor`,
  verified in vLLM 0.19.1 source at
  `/tmp/opencode/vllm-0.19.1/`; the same semantics were documented in the
  RC-Q3O-48G protocol audit `reports/w7900_q3o_48g/00_PROTOCOL_AUDIT.md`).
* **Dimensions**: vocal_timbre, vocal_gender, genre, mood, inst, tempo,
  key. Missing score with weight>0 => `invalid_score` (score_for_overall
  = 0) => row status `failed`. Overall = sum(score*w)/sum(w) over 7 dims.
* **Paper score**: traditional-key override (MIREX x5; weight zeroed when
  no key requested). Official YuE2 paper reference (results.md):
  **4.6819** (full precision 4.681896986601725, 0-5 scale).

## 2. Official reproduction calibration (WSB README, Sep 12 2026)

* Q3O on the ORIGINAL paper audio (CUDA): **4.69 vs 4.68**;
* Q3O on **fresh H800 generations: 4.71**;
* "Equality to two decimals remains unresolved" (authors' statement).
* Consequence: the paper-vs-reproduction drift is ~0.01-0.03; the
  observed ROCm gap (~-0.32) is ~10x larger and cannot be attributed to
  paper-version drift.

## 3. Judge-side findings on this host (RC7.2 live experiments)

### F1 — Audio truncation defect in the RC7.1/RC6.1 ROCm judge (CONFIRMED)

`scripts/rc5_q3o_judge.py` (used by BOTH RC6.1 and RC7.1) calls
`Qwen3OmniMoeProcessor` WITHOUT `truncation=False`. transformers'
WhisperFeatureExtractor then truncates to its default 30 s window
(`n_samples = chunk_length 30 s x 16 kHz`; the snapshot's
preprocessor_config.json intends n_samples=4.8M/300 s, but
`WhisperFeatureExtractor.n_samples` is a property computed from
`chunk_length`, which is absent from the config -> default 30 s).

Measured on wsb_112_r1 (355.0 s song):

| path | frames | audio tokens | heard |
|---|---:|---:|---|
| RC7.1 judge (no kwarg) | 3,000 | 390 | first 30 s |
| `truncation=False` (vLLM parity) | 35,496 | 4,614 | full song |

Official MP3s run 154-355 s (full songs). **The ROCm judge only ever
heard the first 30 seconds — typically an intro without vocals.**
Corroborating evidence: 13/192 selected candidates received
vocal score 0 with the reason "the audio contains no vocals" while the
ASR transcripts of the SAME audio are near-perfect (e.g. wsb_112_r1
PER 0.004; wsb_042_r1 PER 0.023) — impossible if the judge heard the
vocals. wsb_120_r0 (ASR-empty 4/4) was scored vocal 5/5 by the same
30 s judge, proving the audio HAS vocals and the ASR failure is
engine-side (see M4).

### F2 — Parser/aggregation parity (CPU replay, CONFIRMED IDENTICAL)

Replaying the official `score_judgement` arithmetic over all 192 stored
receipts: 0 aggregation errors; counterfactual missing-dim handling
(zero vs skip) identical (no missing active dims in the run);
traditional-key override = -0.028 on 12/192 prompts. The parser and
aggregation are NOT a source of the gap.

### F3 — Q3O judge dimensions on this protocol

Active-dimension rates (192 selected): genre 189, mood 191, inst 161,
tempo 139, vocal_gender 130, vocal_timbre 126, key 10. All active dims
were scored (0 invalid) — the "missing dimension" hypothesis (QH02) is
REFUTED for this run.

## 4. Engine matrix status

| Engine | Status |
|---|---|
| Q0 official CUDA vLLM 0.14.0 | **BLOCKED_EXTERNAL** (no CUDA host; handoff package prepared M7) |
| Q1 RC7.1 ROCm HF judge (34 GPU/14 CPU MoE) | complete 192/192 (legacy arm, 30 s truncation defect) |
| Q1-fixed = Q1 + vLLM-parity full-length audio | **running** (diagnostic subset first, then full-192 gate M3.13) |
| Q2 same transformers version full load | same code path as Q1 (thinker-only); full-model load not feasible in 48 GB; Q1 IS the transformers arm |
| Q3 high-precision reference path | bounded MoE numerics probes (M3.8) |
| Q4 vLLM-native Qwen3-Omni on ROCm | vLLM 0.19.1 ROCm: Qwen3OmniMoe registered, but audio-understanding path + 48 GB placement unproven; source-level assessment in 03_Q3O_ENGINE_MATRIX.json |

## 5. Hypothesis matrix verdicts (running; updated by 03_Q3O_*.json)

* QH04 audio encoding/chunking/truncation: **CONFIRMED** (F1) — the
  single largest identified judge-side defect.
* QH02 missing dims: REFUTED (F3).
* QH15/QH16 parser/aggregation: REFUTED as gap source (F2).
* QH01 metric definition: REFUTED (official code replayed exactly;
  paper number is the same protocol).
* QH03 candidate set: same selected-192 contract, seed/target binding
  enforced by the scorer — REFUTED.
* QH05 prompts/template: byte-identical official prompt file used
  (sha-pinned in judge identity) — REFUTED.
* QH07 weights/revision: pinned 26291f79, all 15 shard hashes verified —
  REFUTED.
* QH09 greedy/stop: identical sampling params + EOS 151645, all 192
  outputs finish_reason=stop — REFUTED as gap driver.
* QH08 thinker-only semantics: partially addressed — the official vLLM
  judge also generates text from the thinker; talker/vision unused for
  text judgement. Residual engine difference remains (Q1 vs Q0).
* QH17 audio quality: quantified via the paired worst-20 analysis
  (78% of the deficit concentrated in 20 candidates) and the F1 fix
  experiment — pending final numbers.
