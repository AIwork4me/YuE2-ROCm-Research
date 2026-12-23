# Methodology and reproducibility

Normative protocol: `protocol/PREREGISTRATION.json` (sha256
`ec8c5902d7738d6f2bb1d7496815df1d8de4882a3423364d170e98685305cf39`), `protocol/PREREGISTRATION.md`,
`protocol/data_dictionary.md`, `protocol/inclusion_failure_rules.md`.
Frozen 768-slot plan sha256: `83c9fc709e5b4b45e7db51b0427efb94f9f0b15374b1e0ec18ce8fa8220d7c37`.

- Arms: A=BF16; R=published INT8 H128 delta + Python activation quantization
  (`SGLANG_YUE2_INT8_FUSED_QUANT=0`); B=same delta + fused HIP quant (`=1`).
- Mechanism: 31 specs x 3 arms = 93 formal slots, default VAE, batch=1, CFG=1,
  core/halo=1024/16; warmups/diagnostics/failures recorded separately.
- WildSongBench: 192 inputs x 2 candidates x 2 arms = 768 fresh slots, legacy
  VAE, official seeds/budgets, native FP32 clamp -> PCM24 FLAC 48 kHz stereo.
- Scoring: 4 real ASR repeats/candidate (3072); independent best-of-2 per arm
  (2x192); five metrics x 768 extended (3840) and 1920 selected; micro PER =
  100 x sum(edits) / sum(reference_phonemes); prompt-stratified paired bootstrap
  20,000 resamples, seed 74074, frozen language strata.
- Frontier limits: PER +3 pp; SongBench 0.30; Q3O 0.25; MuQ-MuLan 0.03;
  AllMusicCaps 0.03 (research engineering references, not certified by authors/AMD);
  joint reference requires Bonferroni one-sided 99% bounds and 192/192 coverage.
- Recompute: `python3 analysis/recompute_from_public.py --mode PARTIAL|FINAL`;
  validate: `python3 scripts/validate_public.py --mode PARTIAL|FINAL`;
  tests: `python3 -m pytest tests -q` (Q) and repo tests.
