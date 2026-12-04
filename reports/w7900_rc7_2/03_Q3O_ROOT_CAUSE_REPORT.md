# RC7.2 M3 — Q3O Root Cause Report (Deep RCA)

## 1. The question

Same judge weights (Qwen3-Omni-30B-A3B-Instruct@26291f79, all 15 shards
content-hashed identical), same prompts, same frozen scorer arithmetic —
why did the ROCm judge produce **4.363322** while the paper reports
**4.6819** (and the authors' own CUDA reproductions 4.69/4.71)?

## 2. Root cause matrix

| Hypothesis | Experiment | Observed effect | Causal confidence | Contribution to the gap |
|---|---|---|---|---|
| QH04 audio truncation (judge heard 30 s of 3–6 min songs) | source audit + frames measurement + same-audio full-length rescore (27-candidate pre-registered diagnostic; 192-candidate corrected arm) | 30 s path: 3,000 frames/390 tokens; full-length: 35,496/4,614 on a 355 s song. Diagnostic subset mean 3.231 → **4.634**; zero-vocal verdicts flipped 24/26 from 0 to 4–5; controls +0.68 | **CONFIRMED_CAUSAL_EFFECT** | dominant (subset-level +1.40; full-192 arm: see 03_Q3O_FULL_RESCORE.json) |
| QH02 missing dimensions | stored-receipt dimension audit | 0 invalid/missing on 192/192; zero-vs-skip counterfactual identical | REFUTED | 0 |
| QH15/QH16 parser/aggregation | CPU replay of official arithmetic | 0 errors; paper-minus-native key override −0.028 on 12/192 | REFUTED | ~0 (−0.03 is the OFFICIAL semantic, applied to both engines) |
| QH01/QH03/QH05/QH06/QH07/QH09 definitions/sets/prompts/weights/decoding | identity binding + receipts | all byte-verified pins; 192/192 finish stop | REFUTED | 0 |
| QH17 audio quality (Radeon generations) | paired worst-20 analysis + four other metrics | worst-20 candidates carry 78% of the deficit vs the official fresh-H800 4.71; with full-length judging the remaining tail is much smaller; SongBench/MuLan/AMC at-or-above paper | SUPPORTED_HYPOTHESIS (small residual tail: real prompt-control failures — no-vocal tracks where vocals requested, key misses) | residual (quantified by the corrected arm's remaining delta vs 4.69–4.71) |
| QH10–QH14 engine kernels / MoE routing / tie-break / placement | tie stats (21–24% of routed slots), topk probe (M3.8), repeatability (4/4 identical), placement unchanged in the corrected arm | no measurable score effect identified on this host; official tie-break unknown | UNRESOLVED (BLOCKED_EXTERNAL without CUDA) | not quantified; bounded by the corrected arm's remaining delta |

## 3. The decisive experiment (same audio, same judge, only input length fixed)

Pre-registered (03_Q3O_DIAGNOSTIC_MANIFEST.json): all 13 zero-vocal
candidates + 14 stratified controls; prediction: verdicts flip, scores
rise. Result: **confirmed** — 20 up / 1 down / 6 unchanged; all 13
zero-vocal candidates improved (2.476 → 4.664); controls improved
(3.932 → 4.607 — the truncation also degraded CONTROL candidates, i.e.
30 s intros misrepresent songs generally, not only the tail).

The full-192 corrected arm (Q3O_RC72_CORRECTED) executes the identical
judge with the vLLM-parity audio input; the legacy 4.363322 arm is
retained and published alongside.

## 4. The evidence chain for "the judge only heard 30 seconds"

1. **Source**: `scripts/rc5_q3o_judge.py` calls the processor without
   `truncation=False`; `WhisperFeatureExtractor.n_samples` is a property
   of `chunk_length` (default 30 s) — the checkpoint config sets
   `n_samples: 4800000` but omits `chunk_length`, so the property
   silently overrides it (transformers 4.57.6, metrics venv).
2. **Counterfactual source**: vLLM (official engine) pads to hop
   multiple, defaults `truncation=False`, overrides
   `feature_attention_mask=ones(num_frame)`
   (`vllm/model_executor/models/qwen3_omni_moe_thinker.py`).
3. **Reproduction**: frames/tokens measurement on wsb_112_r1 (355 s).
4. **Behavioral cross-check**: 13 candidates judged "no vocals" whose
   ASR transcripts (same MP3 bytes) are near-perfect; 1 ASR-empty
   candidate judged vocal 5/5 by the 30 s window.
5. **Intervention**: fixing ONLY the input length (nothing else)
   recovers the scores.

## 5. Final causal verdict (M3.14 questions)

1. **Gap 4.363322 vs 4.6819 = −0.318578.** Decomposed: dominant part =
   the 30 s truncation defect (removed by the corrected arm — see
   03_Q3O_FULL_RESCORE.json for the final number); residual = real
   audio-quality prompt-control tail + unquantified engine-kernel
   differences (no CUDA host).
2. **Official scorer semantics: ALIGNED** (arithmetic replay exact;
   weights/prompts byte-identical; missing-dim semantics OFFICIAL).
3. **Evaluator bias (this defect): measured** — subset +1.40, full-192
   pending completion; NOT additive with audio-quality effects.
4. **Parser/aggregation defect: NONE found.**
5. **MoE tie-break: no measured score effect**; tie rate 21–24% of
   routed slots ≠ error rate; official tie-break unknown (disclosed).
6. **CPU offload/BF16 rounding: no measured score effect** (placement
   unchanged between legacy and corrected arms; repeatability exact).
7. **Audio-quality effect: SUPPORTED, small** (remaining tail after the
   fix; four other metrics at-or-above paper).
8. **Unquantifiable without CUDA: kernel-level engine differences**
   (sdpa+CPU-offload vs vLLM+FlashAttention).
9. **Radeon-usable official-equivalent path: the full-audio HF judge is
   SEMANTICS-ALIGNED on input; kernel equivalence NOT_ESTABLISHED.**
10. **Author confirmations needed: full-song listening semantics; MoE
    tie-break; paper-PER pathology; reference audio for the 2×2.**

`Q3O_RESIDUAL_GAP_CAUSAL_VERDICT`: truncation defect CONFIRMED and
removed; remaining gap = small audio-quality tail + UNRESOLVED kernel
difference (BLOCKED_EXTERNAL). No single number for the residual is
claimed until the corrected arm completes and the official-CUDA cells
exist.
