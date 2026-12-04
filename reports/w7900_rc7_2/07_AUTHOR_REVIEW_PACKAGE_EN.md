# RC7.2 — YuE2 Author Review Package (Q3O/PER Root Cause + W7900 Evidence)

**For:** YuE2 authors (map-yue2). **From:** AIwork4me YuE2-SGLang-ROCm
maintainers. **Repo:** https://github.com/AIwork4me/YuE2-SGLang-ROCm (PR #22).
**Date:** 2026-12-02. Everything below is reproducible from the repo's
pinned scripts and frozen evidence manifests.

## 1. What we run on Radeon

YuE2-3B + YuE2-Vae-legacy, official WildSongBench 192-prompt protocol,
2 candidates per prompt with the official seeds (831001+i / 831019+i),
cot=full, ODE 32 steps, real ABC planning, frozen sampling parameters, on
an AMD Radeon PRO W7900D (gfx1100, 48 GB) via a 7-patch SGLang PR#42106
runtime (tree-hash-gated: `a6bfc249…` from frozen upstream `c67d541a`).

Headline (RC7.1 campaign, 384/384 fresh candidates, all five metrics on
the same round's audio):

| Metric | Paper | RC7.1 ROCm | RC7.2 corrected Q3O arm |
|---|---:|---:|---:|
| SongBench | 6.7316 | 6.74099 | unchanged |
| PER (selected micro) | 8.44% | 8.702155% | unchanged (see §3) |
| MuLan | 0.5068 | 0.507012 | unchanged |
| AllMusicCaps | 0.4054 | 0.407567 | unchanged |
| Q3O | 4.6819 | 4.363322 | **see §2 — full-audio rescoring running; diagnostic 27-candidate subset rose 3.231 → 4.634** |

## 2. Q3O: we found (and fixed) a judge-side audio truncation defect

**Finding.** The ROCm HF port of the Q3O judge (RC6.1/RC7.1) called
`Qwen3OmniMoeProcessor` without `truncation=False`. transformers'
`WhisperFeatureExtractor` then truncated every input to its default
30 s window (`n_samples = chunk_length(30 s) × 16 kHz`; the checkpoint's
preprocessor_config intends 300 s but `chunk_length` is absent so the
property falls back to 30 s). Our songs are 154–355 s. **The judge only
ever heard the first 30 seconds** — typically an intro without vocals.

Measured (wsb_112_r1, 355.0 s): 3,000 frames / 390 audio tokens (30 s)
vs 35,496 frames / 4,614 tokens with `truncation=False`.

vLLM (the official engine) does not truncate:
`vllm/model_executor/models/qwen3_omni_moe_thinker.py::_call_hf_processor`
pads the waveform to a hop multiple, defaults `truncation=False`, and
overrides `feature_attention_mask` with `ones(num_frame)`.

**Consequences observed (RC7.1 receipts):** 13/192 selected songs scored
vocal 0 with reasons like "the audio contains no vocals … the track is
entirely instrumental" while the Qwen3-ASR transcripts of the same audio
are near-perfect (e.g. PER 0.004 / 0.023). One ASR-empty candidate
(wsb_120_r0) was scored vocal 5/5 by the same 30 s window — proving the
audio has clear vocals and the ASR failure is engine-side.

**Fix (same audio, no regeneration):** re-run the identical judge
(weights/prompts/decoding/placement unchanged) with vLLM-parity audio
input. Pre-registered 27-candidate diagnostic: mean 3.231 → 4.634;
24/26 zero-vocal verdicts flipped to 4–5; controls improved +0.68;
inter-process repeatability 4/4 identical token streams. The full
192-song corrected arm is executing now; results will be published as
`Q3O_RC72_CORRECTED` alongside the legacy 4.363322 (both retained).

**Ask 1 (semantic confirmation).** Is the official judge intended to
hear the FULL song (vLLM behavior), or is a windowed/first-30 s listen
intended? Our reading of your code says full song; the paper's 4.69/4.71
CUDA reproductions also imply full-song listening.

## 3. PER: 8.70% vs 8.44% is one prompt, not a distribution shift

Paired analysis (same vLLM engine family, two audio campaigns):
RC5.1 audio 8.4488% vs RC7.1 audio 8.7022% — the entire net delta is
prompt 120 (both RC7.1 candidates ASR-empty 4/4; per-prompt delta
+0.978; paired 95% CI [-0.0132, +0.0155] includes 0; excluding prompt
120 our audio is slightly better). wsb_085_r1 and wsb_120_r1 loop/empty
under both engines on both campaigns (model-level attractor);
wsb_120_r0 flipped from transcribable (0.022 on RC5.1 audio) to empty on
RC7.1 audio.

**Ask 2.** Did the paper's 192-prompt run contain any ASR-empty
candidates (best-of-2 unrescuable prompts)? If yes, the 8.44% paper
number includes the same pathology class and our 8.70% is same-caliber.

## 4. Questions requiring author decisions

1. Q3O full-song listening semantics (§2, Ask 1).
2. Paper PER per-candidate behavior on pathological prompts (§3, Ask 2).
3. Official MoE top-k tie-break on CUDA vLLM (we use deterministic
   lowest-expert-index; tie rate 21–24% of routed slots). Any documented
   choice we should mirror?
4. Availability of the official reference audio set (or a subset) for a
   same-audio CUDA↔ROCm judge comparison — our 2×2 factorial design is
   ready; the CUDA cells are BLOCKED without a host.
5. Permission to submit the audio-truncation caveat to the WSB evaluator
   README (it affects any HF-transformers re-implementation of the Q3O
   judge, not the official vLLM path).

## 5. Minimal reproduction (W7900, gfx1100, ROCm 7.x)

```bash
git clone https://github.com/AIwork4me/YuE2-SGLang-ROCm && cd YuE2-SGLang-ROCm
python3 scripts/reference_cli.py doctor
python3 scripts/reference_cli.py install --profile performance-rc7 \
    --workspace $WS
python3 scripts/reference_cli.py generate --workspace $WS --prompt-index 0
python3 scripts/gpu_identity.py verify
# five metrics: see README "WildSongBench evaluation" (frozen wsb_metrics
# bundle; PER 384×4, SongBench/MuLan/AMC/Q3O on the selected-192)
```

Pins: upstream SGLang PR #42106 `c67d541a` + 7-patch series (tree
`a6bfc249…`), YuE2-3B sha256 `1d55c42c…`, YuE2-Vae-legacy `b6d28362…`,
evaluator bundle `2026.09.09.2` (release.json sha `383bcbfa…`).

## 6. What we'd like upstream to consider merging

* The Q3O audio-truncation disclosure (HF processors without
  `truncation=False` truncate at 30 s) — affects any transformers-based
  re-implementation of your judge.
* SGLang-side (separate package): gfx1100 GEMV dispatch, TopK span>255
  guard, HIP capability gates (see 07_SGLANG_UPSTREAM_PACKAGE_EN.md).

## 7. Evidence integrity (what you can trust)

384/384 candidates identity-bound (frozen generation identity
`7b931087…`, runtime tree, model hash, live GPU UUID), all audio
re-hashed and decoded, all receipts recomputed independently — all five
RC7.1 published values reproduced exactly from raw receipts. The RC7.1
mutation-assurance claim was withdrawn and re-established with a
repaired harness (31/31 killed with expected violation codes; pristine
control passes). Full details: `reports/w7900_rc7_2/`.
