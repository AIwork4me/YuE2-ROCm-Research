# RC7.4-Y — Five-Metric Evaluator Recovery RCA

## Verdict

The official frozen evaluator bundle was recovered **exactly** (R0) from
`m-a-p/WildSongBench@e361b85a`:

```
evaluation/wsb_metrics.tar.gz
sha256 bd550b36f1fc43cad3254a9897dd3a078e50c4eb9e8d4f295ac4b5e81d1fc4fd
release 2026.09.09.2
```

That is the same tarball SHA the project recorded before the historical
environment loss. All 104 code files pass the bundle's own `verify_release()`
after the documented ROCm patch chain; all 175 locked assets pass size and
SHA-256 verification. Scoring math, metric model weights, candidate selection
and aggregation are unmodified.

## Root cause of the earlier "evaluator unavailable" blocker

1. Wrong Hugging Face API type (Model instead of Dataset), so the repository
   was reported 404.
2. Because the tarball was never fetched, all five metrics were marked
   `BLOCKED_MISSING_SOURCE`.
3. This mission re-verified the Dataset API, the full commit SHA, the LFS
   pointer/SHA of the tarball, and the dataset's own `SHA256SUMS`.

## Recovery level per artifact

| artifact | level | evidence |
|---|---|---|
| SongBench code + weights | R0 exact | bundled `vendor/songbench`, `models/songbench`, hash-verified |
| PER code + ASR | R0 exact code/weights, **R2** ASR engine on ROCm | Qwen3-ASR-1.7B @ `7278e1e7…`; vLLM path preserved; transformers `qwen_asr` engine under gate |
| MuQ-MuLan | R0 exact code/weights, R2 runtime | MuQ-MuLan-large @ `2e01c796…`, MuQ-large-msd-iter @ `0562a578…`, xlm-roberta @ `e73636d4…` |
| AllMusicCaps | R0 exact code/weights, R2 runtime | allmusiccaps @ `5a71a39a…`, omarrq @ `f01bbe5d…`, mpnet @ `e8c3b32e…` |
| Q3O | R0 exact scorer/weights/candidate weights, **R2 judge engine** | Qwen3-Omni-30B-A3B-Instruct @ `26291f7938…`; frozen flash-attn 2.8.3 admission passes; vLLM 0.14.0 has no gfx1100 engine; transformers thinker-only SDPA port |

## Known ROCm deviations (declared, hash-covered)

1. `wsb_eval.py` accepts a torch-family version substitution **only** when
   `WSB_ROCM_TORCH_OVERRIDE=1`; the receipt records the actual versions and
   every other package must match the frozen lock exactly. Python remains
   exactly 3.12.11 (built from python.org source because the uv GitHub asset
   endpoint is unreachable on this host).
2. `eval_worker.PerScorer` gains a transformers `qwen_asr` ASR path under the
   same gate; the vLLM branch is preserved verbatim. PER is therefore
   **not claimed bit-identical to CUDA vLLM**; repeatability and batch
   sensitivity are measured and disclosed.
3. `wsb_eval.py` accepts the actual `torch-eager` backend label emitted by the
   SGLang YuE2 runtime. This is a label allowlist only; no arithmetic.
4. Q3O replaces only the judge engine with a transformers/SDPA thinker-only
   port that reproduces vLLM 0.14.0's audio preprocessing (pad-to-hop,
   Whisper mel, full-song feature mask), greedy decoding, EOS and M-RoPE
   positions. The frozen `PaperQ3OScorer`, score parsing, traditional-key
   MIREX override and aggregation run unchanged.

## Patch chain (every stage SHA-gated)

| stage | wsb_eval.py | eval_worker.py |
|---|---|---|
| pristine | `29310259…` | `8c6ffe39…` |
| 0006+0007 | `6a4a53ed…` | `569404c7…` |
| 0009 | `729fd597…` | `569404c7…` |
| 0010 | `efb89042…` | `569404c7…` |

Rebuild command: `scripts/rc74y_build_evaluator.sh <pristine> <dest>`.

## Environment

* Python 3.12.11 (source build; exact patch level)
* torch / torchaudio 2.10.0+rocm7.14.1, torchvision 0.25.0+rocm7.14.1
* HIP 7.14.60850, AMD Radeon PRO W7900D 48 GB, gfx1100, unique ID
  `0xb06d0be3ca5604d6`
* flash-attn 2.8.3 ROCm/Triton-AMD fork (bundled wheel), import admitted
* vLLM 0.14.0 is installed to satisfy the frozen lock receipt but its CUDA
  engine is unusable on gfx1100; no metric uses it in this campaign.

## What remains unproven

* Cross-backend (CUDA vLLM) numerical equivalence for PER and Q3O.
* Population-level equivalence of the evaluator: the pilot uses four prompts.
* Q3O judge equivalence to the paper's NVIDIA run beyond protocol parity and
  deterministic-routing evidence.
