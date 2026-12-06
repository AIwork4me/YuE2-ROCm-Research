# RC7.5 F01 — Empty-transcription and repetition-loop RCA

## The two abnormal candidates (same audio, three engines)

| candidate | transformers batch1 | transformers batch8 | **vLLM 0.19.1 ROCm (this run)** | RC5.1 full-384 role |
|---|---|---|---|---|
| wsb_120_r1_s831139 | `language None<asr_text>` EOS at token 3 → empty, 4/4 | identical, EOS at 3, 4/4 | **empty 4/4** | genuine both-engine failure (1 of 2/384) |
| wsb_101_r1_s831120 | `Hey yeah oh oh…` loop to 4096, no EOS, 4/4 | identical loop | **full transcript, 2118 chars, 4/4, no cap** | transformer-engine failure escaped by vLLM |

Replay evidence: `ASR_MINIMAL_REPRODUCERS/asr_batch1_tokens.json`,
`asr_batch8_tokens.json`, and
`/workspace/rc75/evaluation/per_vllm/transcripts_vllm.jsonl` (+ rep2).

## Empty mode is an early language-header stop, not a silent crash

`wsb_120_r1` emits exactly `language None<asr_text>` then EOS (`151645`) at
continuation position 3, four repeats out of four, on both engines. The
official `parse_asr_output` yields an empty hypothesis and PER=1.0. The audio
is intelligible: Q3O gives 5.0 on the same candidate and Whisper hears the
lyrics (RC5.1 independent control); the official reference for prompt 120 is
5.63% selected. This is **genuine model behaviour on this audio**, retained
unfiltered per protocol.

## The repetition loop is engine-family specific

On identical audio bytes and weights, the transformers path enters a
whitespace/template-echo repetition loop for `wsb_101_r1` and reaches 4096
with no EOS; the vLLM native model produces a complete 2118-character
transcript with natural stop. RC5.1's pre-registered 16-candidate matrix
showed the same on three other historical empties (identical features,
invariant to bf16/fp16/fp32, eager/SDPA, batch1/batch8 and GPU/CPU; escaped
by vLLM). Across the full 384 candidates only 2/384 loop under both engines
(`wsb_085_r1`, `wsb_120_r1`).

First divergence (RC5.1 `07_ASR_FIRST_DIVERGENCE.json`, wsb_086_r0): audio
features are bit-identical across bf16/fp32/eager/CPU; decode steps 1–3 agree
on the language header; at step 8 the top-5 set is identical with EOS
probability ~2e-5, and the transformers path chooses a whitespace token while
the vLLM-family path reaches EOS/valid text. The exact kernel arithmetic that
flips this knife-edge is **OPEN** (H10); the engine-family attribution is
**CONFIRMED** (H6).

## Verdict

`EMPTY_AND_LOOP_MODES_DECOMPOSED`: one genuine both-engine failure
(wsb_120_r1), one transformer-engine attractor escaped by vLLM
(wsb_101_r1), plus the historical 2/384 both-engine residual. No sample was
excluded, split, prompt-injected or manually corrected.

## Minimal reproducers

```
cd /data/yue2/evaluators/wsb_eval_rocm
LD_LIBRARY_PATH=/data/yue2/eval_downloads/python-3.12.11/lib \
  .venvs/metrics/bin/python <repo>/scripts/rc75_asr_batch_repro.py \
  --batch 1 --one-by-one --songs <8 persisted candidate dirs> --out out.json
```
