# RC7.2 — AMD Engineering Acceptance Package (EN)

**For:** AMD engineering (ROCm / Radeon enablement). **From:** AIwork4me
YuE2-SGLang-ROCm maintainers. **Status: prepared; NOT an AMD acceptance
record** — no AMD personnel have reviewed or approved anything here.

## 1. Validated hardware & stack

* AMD Radeon PRO W7900D 48 GB (gfx1100, DID 0x744b, UUID
  GPU-14588db1c8f9ccba, BDF 0000:03:00.0) — single-GPU lifecycle under a
  BDF-keyed flock; identity probed live in every run.
* Host ROCm 7.2.4 (JIT toolchain); serving runtime venv-local ROCm
  7.14.1 (torch 2.12.0+rocm7.14.1 for generation; 2.10.0+rocm7.14.1 for
  evaluators). Linux, 128 threads, 503 GB RAM.

## 2. What is proven on this hardware (RC7.1 + RC7.2)

* **Real-time-class full-song generation:** 384/384 fresh WSB
  candidates, single frozen identity, 0 failures, 26.26 h wall;
  per-candidate RTF mean 1.007 (P50 0.99); VAE full-song decode 78.37 s
  → 3.04 s (−96.1%); +15.7% candidates/hour vs the unoptimized baseline
  at identical denominators.
* **Official-model five-metric evaluation on-Radeon:** all five metrics
  computed on-host on the same round's audio with the frozen official
  evaluator code (ROCm substitutions receipt-recorded); SongBench
  6.74099 (paper 6.7316), MuLan 0.507012 (0.5068), AMC 0.407567
  (0.4054), PER 8.702155% (8.44%), Q3O legacy 4.363322 → RC7.2
  full-audio corrected arm (running; diagnostic subset 4.634).
* **Evidence integrity:** every receipt identity-bound and recomputed
  (0 problems across 384 FLAC decodes + 384 MP3 re-hashes + all metric
  receipts); mutation assurance re-established (31/31 with expected
  violation codes).
* **Developer reproducibility:** patch series tree-hash gated, fresh
  workspace double-install idempotent, JIT bit-reproducible, one real
  song generated from the fresh clone.

## 3. Known boundaries (explicit, not hidden)

* The Q3O/ASR evaluator engines are ROCm-adapted equivalents (HF
  thinker / vLLM 0.19.1 source build), not the official CUDA vLLM 0.14.0
  stack: numerical equivalence NOT_ESTABLISHED (no CUDA host). The RC7.2
  full-audio fix removed the largest known semantic difference
  (30 s truncation); kernel-level differences remain unquantified.
* Fresh-clone five-metric journey: generation leg PASS from the fresh
  workspace; evaluator legs validated at full scale on this host; a
  bounded fresh-workspace evaluator pilot is queued.
* Third-party-host reproduction: NOT_RUN (single-host evidence).
* Historical git objects carry 5 pre-redaction lyric blobs (documented
  in 14_SECURITY_HISTORY_SCAN.md; rewrite pending owner authorization).

## 4. What AMD engineering is asked to review (when a channel exists)

1. GEMV JIT (gfx1100) + MIOpen FAST findings and the TopK span>255
   guard (07_SGLANG / 07_MIOPEN packages).
2. The Qwen3-Omni HF-processor 30 s truncation finding
   (07_EVALUATOR_UPSTREAM_FINDINGS_EN.md) — likely affects many AMD
   HF-transformers audio workloads, not just this benchmark.
3. The performance envelope & compatibility matrix
   (06_PERFORMANCE_RECONCILIATION.json; W7900/gfx1100 only — gfx1151
   historical validation is NOT inherited by this release).

## 5. Separation of concerns

Engineering readiness (this repo's evidence) ≠ author acceptance ≠ AMD
engineering acceptance ≠ AMD publication approval. Only real acceptance
records update external gates; none exist yet.
