# RC7.5 F01 — Batch-8 "truncation" RCA (source-level)

## Verdict

`BATCH8_TRUNCATION_IS_RECEIPT_INSTRUMENTATION_ARTIFACT_NOT_FORCED_MODEL_TRUNCATION`

The RC7.4-Y statement "Transformers Batch=8: 32/32 repeats reached the 4096
token cap" is **not a model-truncation event**. It is caused by the receipt
wrapper in `src/mot_infer/eval_worker.py` (frozen bundle), which measured the
padded batch tensor width and then labelled every row of the batch as capped:

```python
# eval_worker.py, PERScorer.__init__ record() (frozen RC7.4-Y bundle)
sequences = outputs.sequences
continuations = sequences[:, prompt_len:]
for text, row in zip(texts, continuations):
    n = int(row.shape[0])                      # <-- padded width, not row EOS
    self.raw.append({...,
        'finish_reason': 'length' if n >= cap else 'stop'})
```

With a heterogeneous batch, one looping row forces the tensor width to the cap
for **all** rows; every row is then recorded as `truncated=True`. The decoded
text is unaffected (pad/EOS tokens are skipped), so PER did not change
materially.

## Same-audio replay (physical gfx1100, frozen Qwen3-ASR-1.7B)

Script: `scripts/rc75_asr_batch_repro.py`; raw outputs in
`ASR_MINIMAL_REPRODUCERS/`. Same eight persisted S3 candidates, official
`qwen_asr` wrapper, greedy, `max_new_tokens=4096`.

| candidate | batch1 first EOS | batch8 first EOS | batch1 PER | batch8 PER | Δ pp | receipt-flagged batch1/batch8 |
|---|---:|---:|---:|---:|---:|---|
| wsb_022_r0 | 386 | 383 | 29.250% | 29.461% | +0.211 | stop / length |
| wsb_022_r1 | 393 | 393 | 29.884% | 30.306% | +0.422 | stop / length |
| wsb_031_r0 | 227 | 226 | 26.623% | 26.623% | 0.000 | stop / length |
| wsb_031_r1 | 225 | 224 | 11.255% | 12.338% | +1.082 | stop / length |
| wsb_101_r0 | 422 | 422 | 43.035% | 43.382% | +0.347 | stop / length |
| **wsb_101_r1** | **none** | **none** | **99.653%** | **99.653%** | 0.000 | **length / length (true)** |
| wsb_120_r0 | 164 | 164 | 7.143% | 7.359% | +0.216 | stop / length |
| **wsb_120_r1** | **3** | **3** | **100%** | **100%** | 0.000 | **stop / length (FALSE)** |

* True non-EOS rows: **1/8 in both batch modes** (only `wsb_101_r1`, the
  repetition loop).
* Padded-width receipts: **8/8 in batch-8**, **1/8 in batch-1**.
* All-candidate micro PER: batch-8 49.879% vs batch-1 49.623% (+0.256 pp).
* Selected-4 mean: batch-8 23.135% vs batch-1 22.671% (+0.464 pp).
* Batch-8 wall time 477.6 s vs batch-1 219.6 s: batching to the longest padded
  row is also **slower** here.

## Token-level batch invariance

Texts are byte-identical only 2/8; first-EOS index identical 5/8. Differences
are 2–3 EOS tokens on four Chinese rows (bf16 batched-kernel numerics). The
largest per-candidate PER delta is **+1.08 pp**; the `wsb_120_r1` empty mode
and `wsb_101_r1` loop are identical in both modes. Therefore batch geometry
changes fine-grained tokens but is **not** the cause of the pilot's 22.67% PER.

Relevant source: `qwen_asr/inference/qwen3_asr.py:500-513` builds left-padded
batches via the processor; `modeling_qwen3_asr.py:1258-1288` drops
`input_features` after prefill and defers position ids to `rope_deltas`.

## Required fix (new evaluator identity, score-neutral)

Compute per-row first EOS over `{151645,151643}` and set `generated_tokens` to
`first_eos+1` (or padded width only when no EOS). Keep internal batch=1 as the
frozen production default until a new identity is qualified. The production
fix must be re-run through the official PER scorer; this report only claims
the **receipt semantics** defect, not a scoring change.
