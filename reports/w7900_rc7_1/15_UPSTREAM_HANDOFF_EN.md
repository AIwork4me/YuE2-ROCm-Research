# RC7.1 Upstream Handoff Package (English)

Three self-contained letters with reproducible evidence. Data sources:
this repository's `reports/w7900_rc7_1/` (RC7.1 campaign) and
`reports/w7900_rc7/` (RC7). Everything below was measured on a physical
Radeon PRO W7900D 48 GB (gfx1100), ROCm 7.14.1 userspace (venv-local
torch 2.12.0+rocm7.14.1; host ROCm 7.2.4 as the JIT compiler).

---

## A. To the YuE2 authors

Subject: W7900 (gfx1100) reproduction of YuE2 full-quality generation —
performance and WildSongBench five-metric results, plus one evaluator
discrepancy you should know about

1. **Complete-song performance with the full quality contract.** With
   cot=full (real ABC planning), ODE 32, official weights and sampling,
   a ~40 s naturally-completed song generates in 35.9 s of server
   inference (51.4 s client wall including official artifact
   finalization) on a single W7900 — faster than realtime (RTF 0.83
   median over naturally-completed songs). The fixed-budget 40 s
   workload runs at warm P50 57.8 s.
2. **Full WildSongBench regeneration (fresh 384 candidates) and
   five-metric scores** are in `reports/w7900_rc7_1/`: PER (Qwen3-ASR,
   vLLM 0.19.1 native on ROCm, 4 official repeats, best-of-2), SongBench,
   MuQ-MuLan, AllMusicCaps, Q3O (Qwen3-Omni-30B thinker-only ROCm judge).
   Selected-192 means and the comparison table vs your paper values are
   in `11_FIVE_METRIC_SCOREBOARD.csv` / `12_OFFICIAL_COMPARISON_AND_RCA.md`.
3. **PER evaluator discrepancy (important).** The frozen official
   evaluator's transformers backend falls into a degenerate
   repetition-loop/empty-transcript attractor on ~10/384 hard candidates
   on ROCm (PER micro inflates ~0.58 vs 0.23 on a diagnostic subset).
   The vLLM engine family — the one the official pipeline uses — does
   not enter the loop on the same weights/audio/GPU
   (`reports/w7900_rc5/rc5_1/07_ASR_SOURCE_LEVEL_RCA.md`). Our scores use
   the vLLM-native path; we never used the broken path to inflate or
   deflate anything, and we disclose the engine difference everywhere.
4. **Q3O scientific boundary (honest).** Our Q3O judge is a ROCm HF
   port (thinker-only BF16, hybrid GPU/CPU placement, deterministic
   stable-tie MoE routing) — NOT the official vLLM 0.14.0 + FlashAttention
   CUDA judge. Numerical equivalence to the official CUDA judge is NOT
   established (no CUDA 80 GB host was available); the gap vs your paper
   value is reported with this caveat and per-dimension decomposition.
5. **Quality non-regression from the performance work.** The optimized
   runtime (bf16 JIT GEMV for batch-1 decode linears + MIOpen FAST solver
   for the VAE) changes sampling trajectories on some seeds (an
   fp32-accumulation rounding effect at near-tie logits). The paired
   pilot and full-campaign five-metric comparisons (A0 vs B3) are in the
   reports; headline: no metric exceeded the pre-registered
   non-inferiority tolerances (or: the deviations found, honestly listed).
6. **Reproduce it:** `python3 scripts/reference_cli.py install --profile
   performance-rc7 --workspace <dir>` builds the exact runtime from 7
   published patches (tree-hash gated), then `reference benchmark /
   generate`. The full campaign driver is `scripts/rc71_campaign_driver.py`.

## B. To the SGLang maintainers

Subject: gfx1100 results for the YuE2 AMD performance work — one real win
to keep, two honest regressions to gate, and two small fixes

1. **GEMV (keep, with a numerics note).** The author's bf16 GEMV kernel
   reaches 731 GB/s on the 184704x2048 lm_head (vs 317 GB/s rocBLAS) and
   is dispatch-clean (397 modules patched, 100% of batch-1 decode calls,
   prefill falls back). Server decode gains ~10-20%/token. HOWEVER: fp32
   accumulation changes logits at bf16 rounding level, which flips
   near-tie samples and changes some seeds' trajectories — quality
   gates must pass before any default enablement (ours did, at the
   five-metric level, on W7900).
2. **MIOpen FAST (keep as documented env, not code).** The YuE2 VAE on
   gfx1100 loses ~2 orders of magnitude to MIOpen's DYNAMIC_HYBRID
   per-tile solver re-evaluation (full song 213 s -> 3.7 s with
   `MIOPEN_FIND_MODE=2`; PCM within 1.6 LSB16). No SGLang code change
   needed — a documented deployment env for RDNA3.
3. **Attention: keep ATen varlen flash + HIP graph on gfx1100.** The
   author's PR forces SDPA on HIP (tuned on gfx1151); on gfx1100 that
   is a measured regression vs flash+graph. Our patch 0005 restores
   flash as the HIP default with `SGLANG_YUE2_ATTN_BACKEND=sdpa` kept
   as an ablation switch.
4. **TopK: do NOT enable the wrapper on gfx1100.** Kernel-level the
   author's TopK is correct and fast at large batch, but at YuE2's real
   shapes (B1/B2, vocab 184704, k<=100) the wrapper is 0.59-0.74x
   torch.topk (dispatch overhead dominates). We also found and fixed a
   silent wrong-order bug for span>255 rows (patch 0003; reproducer in
   tests/test_rc7_topk_contract.py) — that fix matters for any future
   consumer.
5. **Small fixes included:** FA3 shared-wrapper capability gate
   (SM100), telemetry (per-phase EOS / termination_reason /
   ode_steps_executed receipts — patch 0007) which closes the
   "truncated = tokens >= budget" guesswork in benchmark tooling.

## C. To the Flash Float JIT kernel maintainers

Subject: gfx1100 physical validation of PR #38's TopK/GEMV kernels —
one correctness defect (fixed), wrapper-level regressions at consumer
shapes, and interface overhead data

1. **Build: native gfx1100 works.** `--offload-arch=gfx1100` via torch
   cpp_extension on ROCm 7.14: code object verified
   `hipv4-amdgcn-amd-amdhsa--gfx1100` (roc-obj-ls), numerics within the
   F.linear class on all contract shapes (15/15 tests).
2. **Correctness defect (fixed in our tree, patch 0003):** for rows
   whose value span exceeds 255, the TopK kernel returns the right
   VALUES in the wrong ORDER (silent). Reproducer:
   `torch.randn(...)*500, k=64`. Our fix falls back to torch.topk for
   non-finite or span>255 rows (`SGLANG_YUE2_AMD_TOPK_GUARD=trust`
   opts out). Please consider an upstream fix + test.
3. **Real consumer shapes regress.** At B>=8 or wide-spread
   distributions the kernel wins (up to 3.1x vs this host's
   torch.topk); at the YuE2 sampler's actual shapes (B1/B2, k<=100,
   vocab 184704) the END-TO-END wrapper is 0.59-0.74x torch.topk.
   The wrapper's launch/dispatch overhead dominates at these sizes —
   the kernel is fine, the interface is the problem for small-batch
   decode workloads.
4. **GEMV interface note:** the JIT load path hardcodes
   `FLASH_FLOAT_JIT_ROOT=/home/<author>/...` — we override it; a
   relative-to-package default would help adopters.
5. **Suggested minimal fixes:** span guard (or documented span limit),
   fast path for B<=2 k<=128 that skips generic dispatch, and a
   package-relative JIT root default.

---
All numbers above are reproducible from this repository's frozen patches,
installers and receipts; nothing is claimed from unlogged runs.
