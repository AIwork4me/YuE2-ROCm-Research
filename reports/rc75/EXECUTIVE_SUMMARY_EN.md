# RC7.5 Executive Summary (EN)

**Verdict: `RC75_SCIENTIFIC_QUALIFICATION_NOT_MET__CAPACITY_BLOCKED`.**
All historical assets are protected on NFS; the evaluator and ASR science is
substantially closed; the 768-song fresh campaign was not admissible under the
25 GiB NFS quota (3.0 GiB free; ~15.4 GiB needed for fresh FLAC plus receipts).

## Key results

* **Assets rescued:** armA state archive SHA-verified on NFS; 384 armB WAVs
  losslessly re-encoded to FLAC with per-file PCM equality; 762 MiB legacy
  experiment evidence copied.
* **PER RCA:** the "batch-8 32/32 truncation" was a receipt instrumentation
  bug (padded width vs per-row EOS). True non-EOS rows: 1/8 in both batch
  modes. `wsb_120_r1` is genuinely empty under both engines; `wsb_101_r1` is
  a transformer-engine loop escaped by vLLM.
* **Native ROCm vLLM ASR recovered:** vLLM 0.19.1 built from source for
  gfx1100. On identical official MP3s, selected 4-prompt PER is **14.921%**
  vs official same-prompt 14.323% (+0.60 pp) and transformers 22.671%
  (+7.75 pp engine effect). Historical full-192 vLLM PER **8.4488%** vs
  official **8.44%**.
* **MuLan/AMC:** 128/128 values bit-identical across two process runs on 64
  audios. Historical full-192: MuLan 0.509395 vs official 0.5068; AMC
  0.405181 vs official 0.4054.
* **SongBench:** 64/64 dimension values exact across two processes; historical
  full-192 6.736891 vs official 6.7316.
* **Q3O:** full songs on 48 GB (21,984–25,416 frames), 4/4 natural stop, zero
  invalid scores, peak 44.42 GiB; same-audio repeat exact 4.833333.
* **B4-Safe:** 8/8 pilot FLAC pairs byte-identical; every pilot metric delta
  is zero by audio identity. Historical performance remains 1.022× realtime.
* **No CUDA host:** `CUDA_CROSS_VENDOR_EQUIVALENCE_NOT_ESTABLISHED`.

## Not done / limits

* 0/768 fresh songs; 0 fresh five-metric evaluations; no new selected-192.
* No NVIDIA reference; vLLM 0.19.1 ≠ official 0.14.0.
* Official-selection-specific MuLan/AMC rescore missing.
* Q3O corrected full-192 not executed.
* Internal review only; Gate C not attempted; product release not eligible.
