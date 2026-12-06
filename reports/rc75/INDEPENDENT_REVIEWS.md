# RC7.5 — Independent Evidence Review (INTERNAL)

No third-party reviewer was available. The following are **INTERNAL_REVIEW**
role-separated checks, not independent external review.

## Reviewer A — Evaluator scientific correctness

* PER: batch-8 receipt artifact reproduced; true non-EOS 1/8; vLLM rescues
  `wsb_101_r1`; `wsb_120_r1` empty under both engines; official scorer used.
* MuLan/AMC: official code/weights; 128/128 exact across 64 audios and two
  processes; full-192 historical values near official.
* SongBench: 64/64 values exact across two processes; full-192 historical
  Global Avg 6.736891 vs official 6.7316.
* Q3O: full audio frames verified; exact repeat; invalid scores 0; peak
  44.42 GiB < 48 GiB.
* Finding: official-selection-specific MuLan/AMC rescore is missing; CUDA
  reference absent. Claims limited accordingly.

## Reviewer B — Evidence integrity

* armA state archive SHA-256 verified on NFS; armB 384 WAV→FLAC receipts with
  PCM equality; dataset and evaluator tarball SHA-256 verified.
* Qualification outputs, receipts and audio fixtures on NFS; caches removed
  as regenerable.
* Candidate identities and mutation rejection qualified (corrupt audio,
  identity/seed/config tamper, truncated audio).
* Finding: 768 fresh slots have no evidence because they were not generated.

## Reviewer C — Scientific statistics

* Matched S0/S3 comparison: 8/8 byte-identical → zero delta by identity.
* MuLan/AMC/SongBench repeatability exact; no random missingness.
* PER paired attribution uses same audio, same scorer, four extreme prompts;
  the full-192 historical comparison is population-level.
* Finding: no 768 paired campaign, no prompt-clustered bootstrap on a fresh
  population; no multiplicity claim possible beyond declared scope.

## Reviewer D — ROCm engineering

* Physical GPU identity: W7900D gfx1100, unique ID 0xb06d0be3ca5604d6.
* vLLM 0.19.1 ROCm source build and native Qwen3-ASR execution verified.
* Q3O hybrid placement executes full audio on 48 GB.
* No kernel/graph/duration work performed; runtime frozen.
* Finding: GPU time underused due to NFS capacity, not compute.
