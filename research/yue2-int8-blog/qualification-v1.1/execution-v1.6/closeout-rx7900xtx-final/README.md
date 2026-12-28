# RX 7900 XTX INT8 1.6 Final Closeout — sanitized numeric evidence package

> **联合评测更新**　[RX 7900 XTX 生成与 8060S 评分的五项结果](../blog-review/README.md)已覆盖 384 个候选和 192 个选优。下文的四项范围与 Q3O 取消状态仅指 RX 单机任务。
> The [joint review](../blog-review/README.md) adds Windows-native R3 Q3O scores. The original RX-only acceptance decisions below remain unchanged.
> Historical audit findings below refer to the checked snapshot. [Current verification](../blog-review/RX_NUMERIC_VERIFICATION.json) covers the rebuilt numeric release. The receipt for the main tree is [here](../rx7900xtx-blog-final/REMOTE_VERIFICATION.json).

This directory is the CPU-only closeout deliverable for the YuE2 INT8 1.6 RX 7900 XTX
campaign. It contains the main report, a strict numeric-only evidence package and a
one-command independent verification.

## Start here

- Main report: [`RX7900XTX_FINAL_CLOSEOUT.md`](RX7900XTX_FINAL_CLOSEOUT.md)
- Numeric evidence: `public_evidence/` (manifest: `public_evidence/MANIFEST.json`)
- One-command verification: `python3 verify_closeout.py`
- Strict exposure scanner: `python3 scripts/scan_strict.py public_evidence`
- Rebuilder: `python3 scripts/build_public_ledger.py` (requires the sibling frozen tree)
- Synthetic regression tests: `python3 -m unittest discover -s tests -p 'test_*.py'`

## One-command CPU-only verification

From this directory (or any clean copy of it):

```bash
python3 -m venv .venv && . .venv/bin/activate   # optional, only NumPy is required
pip install -r requirements.txt
python3 verify_closeout.py --receipt /tmp/yue2-closeout-receipt.json
```

The verifier reads only files beside itself. It verifies the package manifest, runs the
strict exposure scan, runs the synthetic unit tests, and recomputes the numeric results
from the sanitized CSV/JSON records. It exits 0 only when every check passes.

Tested with Python 3.12.3 and NumPy 2.3.5. No GPU, model weights, audio or private
workspace files are read.

## What is in the package

| file | content |
|---|---|
| `generation_384.csv` | all 384 formal candidates: audio frames, request wall time, stage times, stop/truncation flags |
| `candidates_384.csv` | candidate quality metrics, best-repeat edits/phonemes, 192 selection flags |
| `asr_repeats_1536.csv` | 384 candidates x 4 native ASR repeats, numeric only |
| `metrics_1536.csv` | 384 candidates x 4 metrics with numerator/denominator and numeric subscores |
| `f07_pairs_152.csv` | 76 paired R_legacy/B runs with timing, dispatch proof and device identity |
| `f07_replay_steps.csv` | 97,776 timed decode steps (8 trajectories x 2 arms, warmup excluded) |
| `f07_replay_trajectories.csv` | trajectory metadata and per-pair equality flags |
| `f07_instrumented_steps.csv` | 512 instrumented steps (quant/GEMV stage times, separate pass) |
| `graph_request_counts.csv`, `graph_summary.json` | 19 instrumented requests (1 warmup), AR/NAR/eager accounting |
| `vae_timing_raw.csv` | VAE steady/cold timing rows; speed uses the 48 real latents only |
| `vae_numerics_51.csv`, `vae_thresholds.json` | 51 numeric inputs (48 real + 3 boundary) and inherited thresholds |
| `vae_quality_arms_96.csv` | 24 prompts x 4 VAE arms, native and fallback selection inputs |
| `vae_repeatability.json` | V0/V1 repeatability counts |
| `isa_summary.json` | static target-kernel disassembly summary |
| `hardware_identity.json` | GPU, runtime, model and campaign identity |
| `results_expected.json` | expected recomputed values checked by the verifier |
| `SOURCES.json` | source evidence paths and whole-file SHA-256 for reproducibility |

Removed by construction: raw transcripts/text, lyrics, prompts, prompt titles, token IDs,
reversible token sequences, text-derived digests, private paths and duplicate copies.
Stable anonymous candidate/slot IDs (`B_pNNN_cX`), prompt indices and repeat indices keep
the pairing, clustering, repeated-measurement and selection relationships.

## What the package does not establish

- It is a ledger recomputation, not a re-evaluation from audio or a new GPU experiment.
- The 24 natural-length F07 pairs are a different sample from the 384 formal candidates
  and are never pooled with them.
- The natural-length weighted-RTF ratio is exploratory and post hoc; the pre-registered
  elapsed-time interval includes 1.0.
- Q3O is absent (0/384, cancelled by the user); only four metrics are present.
- The frozen remote tree and Git history still contain residual raw text, token sequences
  and text-derived digests not covered by the old guard; see the main report and
  `audit/RESIDUAL_LEAK_INVENTORY.json`. This package excludes all of them.

## Remote delivery

The closeout directory was fast-forwarded to PR #58 branch `validation/yue2-int8-v16-blog-final` for review on 2026-12-28 via the GitHub API (content commits `1e567f30`, `7945b056`, `fba25347`; branch head at closeout push `fba25347` before the documentation-sync commit). Only this closeout directory was published; local-only risk notes and private scanning patterns remain outside the repository. PR #58 remains open and draft.
