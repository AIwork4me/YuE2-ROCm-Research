# RC7.4-Y Executive Summary (EN)

Mission RC7.4-Y was executed on a real AMD Radeon PRO W7900D 48 GB
(gfx1100). All quality, Q3O, performance and stability numbers below are new
measurements from this campaign; no historical score is substituted.

## Headline results

* WildSongBench recovered byte-exactly at
  `m-a-p/WildSongBench@e361b85a8d7365d3079fa9647641a87ce3c8c5b5`. The
  historical "dataset unavailable" blocker was a wrong Model-vs-Dataset API
  query.
* The official evaluator tarball `bd550b36…` (release 2026.09.09.2) was
  recovered R0-exact and rebuilt for ROCm (R2, declared). 104/104 code files
  and 175/175 assets verify. Scoring math/weights/selection/aggregation are
  untouched.
* 16/16 fresh matched pilot songs generated (4 prompts x 2 candidates x 2
  arms). Natural dual EOS 16/16, truncation 0/16, and 8/8 S0/S3 FLAC pairs
  are byte-identical.
* B4-Safe full-song HTTP client E2E: **0.97799 RTF = 1.022x realtime**
  (S0 B3 rebuilt: 1.1116 RTF); matched speedup **1.1366x**.
* Five-metric selected pilot (B4-Safe; S0 identical by audio identity):
  SongBench **6.8436** (paper 6.7316), Q3O **4.5833** (4.6819),
  MuLan **0.3853** (0.5068), AllMusicCaps **0.3459** (0.4054),
  PER **22.67%** (paper 8.44%; official same-prompt reference 14.32%).
* Q3O runs on 48 GB: 30B-A3B thinker with hybrid expert streaming, full-song
  audio, peak 44.26 GiB, selected mean 4.5833/5.
* Production worker is integrated into `run_wsb.py` with slot leases,
  quarantine-not-delete, hash-verified atomic publication. The target NFSv4.1
  does not implement `renameat2(RENAME_NOREPLACE)`; a receipted two-phase
  commit was implemented and qualified on that filesystem.
* Root causes found and fixed: unsupported `cfg_scale` HTTP argument; NFS
  rename limitation; silent verifier path bug; SIGTERM port race; official
  verifier identity-tamper gap (wrapper enforced); qwen_asr batch-8 ROCm
  truncation (batch 1 patch).
* Duration research: ABC bar/BPM predicts realized duration with R²=0.9949 and
  MAE 1.86 s; inference-time plan selection only marginally improves 180 s hit
  rate (11.4% → 14.8%) and cannot reach 30/40/60/120 s. The 95% product target
  is not achieved.

## Admission

**RC75_ADMISSION_NOT_GRANTED_MULTIPLE_BLOCKERS.** Blockers: extended 100-request
soak, cancellation/timeout matrix, second physical host, external independent
review, CUDA/vLLM numeric equivalence, and absolute MuLan/AllMusicCaps/PER
gaps requiring the full 768-song campaign. B4-Safe itself is numerically
neutral and sample-preserving; the three optimizations are not the cause of the
remaining quality gap.
