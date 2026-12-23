# Technical Brief (EN) — YuE2 INT8 H128 on AMD Radeon PRO W7900 (gfx1100)

**Prepared for AMD technical blog readiness. Research-only, not a product
release.** All numbers below are linked to a fixed evidence commit
`bda1543647f9e0aa5627c508afabadb2cbb0e663` through `blog/CLAIMS.csv` and
`blog/CITATIONS.md`.

## 1. What was tested

- Hardware: AMD Radeon PRO W7900D, `gfx1100`, 48 GB, single GPU, batch size 1.
- Software: ROCm 10.1.0 userspace / HIP 7.16.26385, PyTorch
  `2.14.0+rocm10.1.0`, pinned author SGLang fork commit
  `5a105f03787dd0e6cea184fcff3353afa9857534`, Flash Float JIT commit
  `ce4bdb51fa4361591cbd7c6a3552cfe352c2d5e0`.
- Models: `m-a-p/YuE2-3B@8f24312f...`, `m-a-p/YuE2-Vae@9a63959a...`, and
  `yiakwy-xpu-team/YuE2-3B-INT8-H128@039ec60a...`.
- Design: pre-registered 31 paired request specs × BF16/INT8 = **62 formal
  requests** (`[C001]`, `[C003]`), all successful (`[C004]`, `[C005]`, 0 formal
  retries `[C006]`). Warmups, pilots and excluded records are recorded
  separately (`[C011]`, `[C012]`) and do not count toward the 62.

## 2. Does W7900 support YuE2 INT8 H128 end-to-end?

**Yes.** The published delta loaded cleanly with 165 `Int8H128Linear` modules
and 330 weight/scale tensors (`[C030–C034]`), `lm_head` stayed BF16 (`[C035]`),
keep-BF16 layers were preserved (`[C036]`, `[C037]`), and both BF16 and INT8
completed the full 62-request HTTP protocol.

## 3. Is the INT8 GPU kernel really executing?

**Yes — verified with correctness tests and two independent GPU tracers.**

- Correctness: INT8 block GEMV vs dequantized BF16 reference has relative L2
  ≤ 0.0033 across AR shapes (`[C044]`); `test_gemv.py` PASS; the fused H128
  rotation+quantization kernel reproduces the Python reference int8 elements
  100% at K=2048 and 99.97% at K=6144 (`[C047]`, `[C048]`).
- `torch.profiler` of 4 real INT8 decode steps (`[C057]`) records **660**
  `gemv_int8_block_kernel` launches (165 × 4, `[C052]`), **436**
  `quantize_act_h128_kernel` launches (109 × 4, `[C053]`), and **128**
  BF16 GEMV launches (keep-list + lm_head). The matched BF16 trace records
  **788** `gemv_bf16_kernel` launches (`[C054]`) and **0** INT8 GEMV / **0**
  fused-quant launches (`[C055]`, `[C056]`).
- `rocprofv3 --kernel-trace` independently records **10,286** kernel dispatches
  (`[C058]`), **660** `gemv_int8_block_kernel` (`[C059]`) and **437**
  `quantize_act_h128_kernel` (`[C060]`, includes one load-time prewarm launch).
  Raw traces are archived on NFS; kernel summaries and timelines are committed.

## 4. Performance — 40.96 s request (paired full-budget subset)

All rows below are actual 40.96 s WAVs (`semantic_output_tokens == 1024`,
duration 40.9587 s). `n` counts successful full-budget requests; one BF16
Chinese ODE2 seed early-EOS'd and is excluded from this subset (reported in
§6).

| Metric | BF16 | INT8 | BF16/INT8 | Claims |
|---|---:|---:|---:|---|
| ODE2 server inference (s, mean) | 22.075 (n=11) | 19.749 (n=12) | **1.118×** | C100–C104 |
| ODE2 client wall (s, mean) | 22.085 | 19.758 | 1.118× | C105, C106 |
| ODE2 AR total (s, mean) | 21.020 | 18.628 | 1.128× | C107, C108 |
| ODE2 ABC / semantic (s) | 2.223 / 18.759 | 1.961 / 16.634 | 1.134× / 1.128× | C115–C118 |
| ODE2 NAR / VAE (s) | 0.468 / 0.552 | 0.464 / 0.559 | ≈1.00× | C109–C112 |
| ODE2 server RTF | 0.539 | 0.482 | 1.118× | C113, C114 |
| ODE32 server inference (s, mean) | 28.544 (n=11) | 26.075 (n=11) | **1.095×** | C120–C122 |
| ODE32 AR / NAR / VAE (s) | 21.016 / 6.844 / 0.579 | 18.629 / 6.831 / 0.554 | 1.128× / 1.004× / 1.014× | C125–C130 |
| ODE32 server RTF | 0.697 | 0.637 | 1.095× | C131, C132 |

Paired median ratios across all 22 full-40.96 s pairs: server `1.104×`
(`[C133]`), AR `1.128×` (`[C134]`), semantic `1.128×` (`[C135]`), ABC `1.134×`
(`[C136]`), NAR `1.004×` (`[C137]`), VAE `1.014×` (`[C138]`), RTF `1.104×`
(`[C139]`), client wall `1.104×` (`[C140]`). Across all 31 paired specs the
per-token AR ratio median is `1.128×` (`[C170]`).

**Answer to “how long for 40.96 s?”:** on this W7900D, BF16/INT8 take
**22.075 / 19.749 s** for ODE2 and **28.544 / 26.075 s** for ODE32 (server-side
mean). Client wall adds only ~10 ms over loopback.

## 5. Long songs, full songs, RTF and early EOS

- **2048-token ODE32** completed 81.92 s of audio in all 4 formal pairs:
  BF16/INT8 server mean **59.430 / 55.103 s** (EN, `[C150]`, `[C151]`) and
  **59.656 / 55.037 s** (ZH, `[C152]`, `[C153]`), RTF ≈0.67–0.73.
- **Full-song (4096-token budget) formal requests all hit early EOS** (2/2 per
  language and variant; `[C008–C010]`, `[C235]`), producing different lengths:
  EN BF16/INT8 audio mean **49.44 / 125.90 s** (`[C156]`, `[C157]`) with RTF
  **0.881 / 0.770** (`[C158]`, `[C159]`); ZH BF16/INT8 **53.84 / 144.34 s**
  (`[C160]`, `[C161]`) with RTF **0.856 / 0.772** (`[C162]`, `[C163]`). Thus
  all-spec RTF means are not a like-for-like speed ratio.
- Longest diagnostic full-song runs (outside the 62 formal count): INT8 ZH
  **159.60 s** audio at RTF **0.789** (`[C164]`, `[C165]`); BF16 EN **144.36 s**
  at RTF **0.834** (`[C166]`, `[C167]`).
- **Early EOS remains unresolved:** 9/62 formal requests early-EOS'd (BF16 5,
  INT8 4), concentrated in full-song budgets and one BF16 short ZH seed.

## 6. Memory

- Fresh idle board VRAM after model load: BF16 **8.278 GiB**, INT8 **9.494
  GiB** — INT8 *adds* **1.216 GiB (+14.7%)** (`[C180–C183]`). The BF16 base
  model remains resident for prefill/keep-list and the INT8 delta is additive.
- Formal PyTorch peak reserved median: BF16 **22,736 MB**, INT8 **23,078 MB**
  (`[C184]`, `[C185]`); full-40.96 s mean **22,574 / 23,080 MB** (`[C141]`,
  `[C142]`). Board VRAM medians are **23.822 / 24.040 GiB** (`[C186]`, `[C187]`);
  occasional higher board spikes (up to ~38 GiB) occur on first-seen convolution
  lengths due to MIOpen workspace/graph transients, not model weights.

## 7. Quality and lyric coverage (usable, not final)

- Reference-free diagnostics show no gross collapse: RMS mean **0.142 → 0.150**
  (`[C220]`, `[C221]`, paired median ratio `[C234]`), spectral centroid **3390 →
  3340 Hz** (`[C222]`, `[C223]`), spectral flatness **0.000702 → 0.000719**
  (`[C224]`, `[C225]`), onset density **4.210 → 4.199 /s** (`[C226]`, `[C227]`).
- Whisper-small lyric diagnostics are noisy on singing: median word/char error
  **0.693 → 0.707** (`[C228]`, `[C229]`), median coverage **0.307 → 0.293**
  (`[C230]`, `[C231]`), median token recall **0.360 → 0.378** (`[C232]`,
  `[C233]`). This is an objective diagnostic, **not** MOS or a parity proof.
- Paired listening excerpts (12 MP3s) are in `blog/listening/`; **human
  listening/MOS is pending**.

## 8. Ablations and performance attribution

- **Author INT8 Python activation quant vs our fused kernel:** server mean
  **25.232 → 19.762 s**, **1.277×** speedup (`[C200–C202]`); AR **24.16 → 18.62 s**
  — explaining why the unmodified author INT8 path would be ~14% *slower* than
  BF16 on W7900, while fused INT8 is ~10–12% faster.
- **Kernel microbench:** INT8 GEMV vs BF16 JIT GEMV: q/o `2.314×` (`[C040]`),
  lm_head `1.517×` (`[C042]`); fused quant kernel `11.91×` over Python path at
  K=2048 (`[C045]`, `[C046]`), average device time `3.66 µs` (`[C049]`);
  Flash Float sorted topk adapter `2.47×` vs `torch.topk` with exact match
  (`[C050]`, `[C051]`).
- **BF16 JIT GEMV ablation:** no-JIT vs JIT server mean **21.998 vs 22.085 s**
  (ratio `0.996×`, `[C207–C209]`): the author's JIT GEMV is neutral/slightly
  slower end-to-end on W7900 despite per-shape microbenchmark wins — reported as
  a negative result.
- **VAE MIOpen configuration:** default vs `MIOPEN_FIND_MODE=FAST` at 1024
  frames: first call **106.433 → 2.288 s** (`[C210]`, `[C212]`), steady
  **8.129 → 0.469 s** (`[C211]`, `[C213]`); at 256 frames first call
  **23.353 → 1.771 s** (`[C214]`, `[C215]`); `cudnn.benchmark=True` was slower
  (**38.959 s** first, `[C216]`, `[C217]`). Without this fix, the VAE would
  dominate short-request time and hide AR gains.
- **Source fixes:** optional AITER import guards; ROCm tool discovery/C++20 for
  Flash Float; YuE2 VAE platform hook; fused H128 activation quantization with
  `SGLANG_YUE2_INT8_FUSED_QUANT=0` fallback; documented `yue2-3b` symlink for
  the delta checkpoint registry.

## 9. What can be written into an AMD blog now vs what needs more evidence

**Ready with claim citations:** W7900 supports YuE2 INT8 H128 end-to-end;
165-module/330-tensor checkpoint load; real INT8 kernel execution with two GPU
tracers; 40.96 s BF16/INT8 timings and stage attribution; RTF; memory overhead
caveat; MIOpen FAST configuration win; fused activation quantization speedup;
long-song early EOS limitation; objective audio diagnostics and ASR diagnostic
caveat; paired listening available.

**Still insufficient / pending:** human MOS/listening verdict; official
WildSongBench/MuQ/PER/Q3O scoring for INT8; quality equivalence at scale;
cross-GPU (gfx1151) confirmation of these W7900 timings; multi-GPU/batched
serving; a long-song EOS fix. Do not claim “INT8 improves quality”, “memory
reduction”, “2× end-to-end speedup”, or cross-platform generality from this
package.

## 10. Evidence map

`blog/CITATIONS.md` contains the complete fixed-commit evidence index and 156
claim rows. Key files: `evidence/formal/performance_summary.json`,
`evidence/formal/formal_requests_public.jsonl`,
`evidence/kernel/{int8_load_verification,kernel_microbench,trace_summary_int8,
trace_summary_bf16,rocprof_summary_int8}.json`, `evidence/quality/quality_summary.json`,
`evidence/ablations/ablation_summary.json`, `evidence/phase0/memory_baseline.json`,
`blog/FIGURES/data/*.csv`, and `evidence/manifests/NFS_RAW_ARCHIVE.json`.
