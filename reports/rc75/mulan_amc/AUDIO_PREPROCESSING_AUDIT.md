# RC7.5 F02.2 — MuLan / AllMusicCaps audio-preprocessing audit

## Identity

Code path is the frozen official `wsb_eval.py` release `2026.09.09.2`
(`release.json` 104-file hash gate PASS, `assets.lock.json` 175-asset hash
gate PASS). The only declared substitution is the torch-family ROCm wheels
(`WSB_ROCM_TORCH_OVERRIDE=1`), recorded in every environment receipt. The
model files are pin-verified:

| component | repo | revision |
|---|---|---|
| MuQ-MuLan audio+text | OpenMuQ/MuQ-MuLan-large | `2e01c796b71dca71b45251384c04cd7b237c9020` |
| MuQ backbone | OpenMuQ/MuQ-large-msd-iter | `0562a57814f6f8bbd9fdea0a25921a2fce1a841a` |
| MuLan text encoder | xlm-roberta-base | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` |
| AMC text encoder | mtg-upf/allmusiccaps_te_trained_sigreg | `5a71a39a603718993181504c76d56d733bc8e8c4` |
| AMC audio (Omarrq) | mtg-upf/clap_omarrq_mp_small_music | `f01bbe5d4a30f02bc4bdb9145c54e204176f29a6` |
| AMC sentence encoder | all-mpnet-base-v2 | `e8c3b32edf5434bc2275fc9bab85f82640a19130` |

## MuLan

* decode: `librosa.load(audio, sr=24000, mono=True)`, float32, full duration;
* no truncation: `input_samples_24k` is recorded per receipt and equals the
  full decoded length (e.g. 5,276,128 samples = 219.84 s);
* the MuQ-MuLan wrapper (`muq/muq_mulan/muq_mulan.py:258 _get_all_clips`)
  splits the full waveform into 10 s clips and wraps the final clip
  circularly; it does not discard the tail;
* text input is the official `style_target`; cosine similarity is computed by
  the model's own `calc_similarity`; no text replacement or normalization is
  applied outside the official model;
* dtype float32, model on `cuda`; `parallel_processing=False` for
  deterministic per-song inference.

## AllMusicCaps

* decode: same `load_audio` (24 kHz mono float32), full duration recorded;
* official clip rule: 10 s non-overlapping clips; songs shorter than 10 s are
  zero-padded; the final partial clip is discarded (`tail: discard`, official
  config); `clips` is recorded per receipt;
* batch size 4; each clip is L2-normalized, clip embeddings are mean-pooled,
  the mean is L2-normalized, then cosine-scored against the normalized text
  embedding;
* all 611 inference tensors are weight-verified at load time (missing=[],
  mismatches=[]); the fine-tuned text encoder is required to load.

## Repeatability (physical gfx1100)

An independent second process re-scored the same 8 persisted candidates:
16/16 metric values (8 MuLan + 8 AMC) are **bit-identical** (max absolute
delta 0.0). See `SAME_AUDIO_SCORE_COMPARISON.csv` and
`EMBEDDING_EQUIVALENCE_RESULTS.json`.

## Limits

* CUDA reference outputs on the same audio are not available (no NVIDIA host);
  cross-vendor numerical equivalence is **not** claimed.
* Batch-size invariance was not varied because the frozen config hash binds
  the official batch geometry; the score is per-song deterministic.
