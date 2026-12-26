# YuE2 INT8 1.2 — B-only Campaign Scope (`execution-v1.2/int8-only`)

## Objective

Evaluate only the publication candidate **B** = YuE2-3B base weights + published
INT8 H128 delta (`039ec60a`) + fused HIP activation quantization
(`quantize_act_h128`, `SGLANG_YUE2_INT8_FUSED_QUANT=1`), with the frozen
WildSongBench protocol and legacy VAE V1. This campaign does not generate, warm
up, score, or wait for any new BF16 baseline (A), reference (R), or paired A/B
result.

## Frozen Roster and Denominators

| Item | Value |
|---|---:|
| Frozen roster source | `protocol/wsb_slots.csv` (768 rows) |
| Frozen roster SHA-256 | `83c9fc709e5b4b45e7db51b0427efb94f9f0b15374b1e0ec18ce8fa8220d7c37` |
| B-only projection | `protocol/wsb_slots_B_384.csv` (original relative order preserved) |
| B-only projection SHA-256 | `aa3603050e596f64d2b64d7f7442da44386bee9cae2b814812689b7487567eda` |
| Prompts × candidates | 192 × 2 = 384 unique B slots |
| Languages | Chinese 94 prompts (188 candidates), English 98 prompts (196 candidates) |
| Seeds | candidate 0 = `831001+i`, candidate 1 = `831019+i`; never deduplicated |
| ASR repeats | 384 × 4 = 1,536 real repeats |
| Candidate metric values | 384 × 5 = 1,920 (`PER, SongBench, MuQ-MuLan, AllMusicCaps, Q3O`) |
| Selected prompts | 192 (`*_c0`, `*_c1` both scored for PER, then deterministic best-of-2) |
| Selected metric values | 192 × 5 = 960 |
| New A/R/mechanism jobs | 0 |

## Generation and Evaluation Contract

- Frozen parameters: `cot=full`, effective CFG 1.0, ODE32 midpoint, context
  24576, ABC max 4096, semantic max 9000, natural EOS, legacy VAE FP32
  core/halo 1024/16, 48 kHz stereo FLOAT WAV source → clamp(-1,1) PCM24 sample
  hash → lossless FLAC → 48 kHz stereo PCM24 FLAC hash.
- B identity: base `8f24312f`, INT8 delta `039ec60a`, SGLang `5a105f03`,
  Flash Float `ce4bdb51`, legacy VAE `b54118f0`; 165 INT8 H128 modules with
  330 weight/scale tensors; LM head, prefill, NAR, VAE and evaluator keep their
  prescribed precision.
- No hidden A data is required. Historical A/R rows remain in Q as historical
  two-arm material only and are excluded from all denominators, ETA, decisions
  and claims here.
- Historical public B rows without preserved local audio and without Q3O
  (four-metric rows) are retained in history but are **not** final acceptable
  formal B records until the same slot/seed is recovered or regenerated under
  the frozen B configuration and all five metrics exist.
- An old 16-bit PCM armB archive from a prior model/campaign is not equivalent
  to this frozen 24-bit PCM B protocol and is not used.
- Missing values are `PENDING` or `BLOCKED`; they are never filled with zero.

## Gates (independent, never implied by one another)

- `GEN_FULL`: 384/384 unique valid B generation records.
- `ASR_FULL`: 1,536/1,536 real ASR repeats (no copied repeats, backend bound).
- `EXTENDED_EVAL`: 1,920/1,920 valid B candidate metric values.
- `STANDARD_EVAL`: 192/192 selected B rows and 960/960 selected metric values.
- `NUMERICS`: separately reported against the frozen tolerance file; failure
  cancels any lossless claim.
- `NATIVE_PER`: separately reported; the Transformers ROCm fallback is a
  disclosed diagnostic backend, not native vLLM.
- `ACCELERATION_AUDIT`: current-container evidence for INT8 instructions,
  B4-Safe applicability, VAE V1 and graph/attention/NAR paths.
- `REMOTE_VERIFIED`: strict B-only readback + clean-checkout recompute receipt.
- `BLOG_READY`: requires all applicable gates; full scoring alone never
  certifies losslessness or Blog approval.

## Entry Points

- Resume (after sourcing `env.sh`, mode is fixed to B-only):
  `bash scripts/resume_full_campaign.sh`
- Status: `bash scripts/full_campaign_status.sh`
- Public-only B acceptance:
  `python3 scripts/validate_public_B.py --root research/yue2-int8-blog/qualification-v1.1/execution-v1.2/int8-only --mode PARTIAL`
  (use `--mode FINAL` only when all B denominators are complete).
