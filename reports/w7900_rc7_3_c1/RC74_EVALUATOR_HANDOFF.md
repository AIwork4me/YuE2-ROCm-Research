# RC7.4 evaluator handoff (RC7.3-C.1 → RC7.4)

Frozen evaluator baseline for RC7.4 research (performance experiments may
NOT silently swap evaluators):

1. **Q3O official metric**: the frozen 4.57.6-pinned WSB evaluator arm with
   the CORRECTED (full-length audio) input path — the arm whose receipts
   produced Q3O = 4.699324 (RC7.2). Identity: pinned processor snapshot
   26291f79…, transformers 4.57.6 venv (per-asr-vllm), corrected
   pad-to-hop + truncation=False + feature_attention_mask override.
2. **PER official metric**: vLLM-native Qwen3-ASR engine (per-asr-vllm
   venv) + official phoneme scorer, official 4 repeats, best-of-2 by the
   official selection key. The ROCm-transformers ASR path remains a PROVEN
   PER inflator (RC5.1 RCA) — do not use it for official numbers.
3. **Current-version Q3O candidate (C15 verdict)**: Transformers 5.24.0
   retains full audio length at runtime (historical 30 s truncation fixed;
   fix already present in 5.17.0). API change: audio placeholder string is
   `<|audio_pad|>` in 5.24 (token id unchanged). A 5.24-based Q3 arm is
   eligible for an EXPLORATORY comparison arm only, after B05-style
   physical requalification on a small paired roster; it must be reported
   as a separate arm identity and never merged into the frozen official
   receipts.
4. **Statistical contract for any RC7.4 quality pilot**: paired analyses at
   per-prompt selected-candidate granularity; >= 20,000 bootstrap
   resamples; seed fixed and disclosed; two-sided 95% percentile interval
   (0.025/0.975); direction convention documented per metric; ties
   disclosed, never dropped; negative results reported as negative.
5. **Known evaluator sensitivities (from RC7.3-B, unchanged)**: PER is
   audio-level attractor/batch-context sensitive — keep official batch
   windows; Q3O is sensitive to input-length handling (hence the arm
   definitions above); wsb_120 stays in the official main results.
