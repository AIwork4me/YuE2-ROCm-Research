# PERFORMANCE_ABLATION_R_B — F10: HIP fused activation quantization attribution (RX 7900 XTX, v1.5)

**Campaign:** YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION · **Item:** F10
**Hardware:** AMD Radeon RX 7900 XTX 24 GB (gfx1100), Windows 11 + WSL2, ROCm 10.1.0, PyTorch 2.14.0+rocm10.1.0, HIP 7.16.26385
**Preregistration (frozen before execution):** `analysis/f10/ABLATION_PREREGISTRATION.json` (sha256 a04cb6a3a2bf2e48b886b6e00a4ce36b82815cbea576a0c24d6b3b9e060ec279), recorded 2026-12-26T22:18:36Z
**Data:** `PERFORMANCE_PAIRS.csv` (23 rows), `PERFORMANCE_RAW.jsonl` (46 primary rows), `PERFORMANCE_CI.json`; supporting `analysis/f10/`, `logs/f10/`

## 0. Result in one paragraph

Under identical settings (INT8 H128, ODE32, graph + flash attention + deepselect sampler, NAR, VAE, warmup, same prompt/seed/budget), the only change between arms is the activation-quantization implementation: R = author original Python activation quantization (pre-F04 reference: bf16 Hadamard matmul rotation + torch scalar division), B = HIP fused activation quantization (quantize_act_h128, B0 kernel). 1024 group n=10: speedup 1.1863x (95% CI [1.1845, 1.1883]), time reduction 15.71%, saved 40.66 s; 2048 group n=5: speedup 1.1491x (95% CI [0.9995, 1.2861]), time reduction 12.98%, saved 30.41 s; natural group n=8: speedup 1.0955x (95% CI [1.0152, 1.1879]), time reduction 8.72%, saved 124.04 s.

**Overall (23 pairs, stratified bootstrap): speedup 1.1134x, 95% CI [1.0497, 1.1858], time reduction 10.18%, saved 195.11 s; paired median ratio 1.1846 (CI [1.1820, 1.1876]).**

CI reading (pre-registered rule): fixed-1024 CI excludes 1.0 -> clear speedup; fixed-2048 CI includes 1.0 -> **no clear speedup demonstrated at 2048** (n=5, 4/5 pairs >1, wide CI from R/B token-length divergence); natural CI excludes 1.0 (7/8 pairs >1); overall stratified CI excludes 1.0. The overall ratio-of-sums (1.1134x) is time-weighted and dominated by the long natural and 2048 requests, whereas the overall paired median (1.1846) weights all 23 pairs equally and is dominated by the short fixed-1024 pairs; the pre-registered primary endpoint is the ratio of sums.

This is a small supplementary R/B ablation only — the formal B-only quality evaluation is unchanged and no quality claim is drawn from these timings. All numbers below come from new v1.5 RX 7900 XTX runs; the historical W7900D figures are reference only and are not used as v1.5 numbers.

## 1. Arms and controlled settings

| arm | activation quantization (the only changed implementation) | server env | per-row quant_dispatch proof | role |
|---|---|---|---|---|
| **R_legacy** | author original Python reference: bf16 matmul Hadamard rotation + torch scalar division (pre-F04 semantics) | `SGLANG_YUE2_INT8_FUSED_QUANT=0`, `SGLANG_YUE2_INT8_QUANT_REF=legacy` | mode=reference, fused=false, quant_ref=legacy, symbol=null | **PRIMARY baseline** |
| **B** | HIP fused activation quantization kernel `quantize_act_h128` (B0 kernel, unchanged) | `SGLANG_YUE2_INT8_FUSED_QUANT=1` | mode=fused, fused=true, quant_ref=exact, symbol=quantize_act_h128, extver=12c4e7fc6b19df56 | primary comparison arm |
| R_exact (secondary) | v1.5 F04 corrected exact Python reference (fp64 rotation, correctly-rounded fp32 scale) | `FUSED_QUANT=0`, `QUANT_REF=exact` | mode=reference, fused=false, quant_ref=exact | secondary exploratory only (not in primary tables) |

**Why R_legacy is primary.** Lead decision (2026-12-26): primary F10 R = the author's original Python activation quantization (pre-F04), matching the historical W7900D R definition. F04's reference correction changed Python-reference semantics (fp64 rotation, correctly rounded scale); the code exposes `SGLANG_YUE2_INT8_QUANT_REF=exact|legacy` for the reference path only. R_legacy = legacy + FUSED_QUANT=0; R_exact = exact + FUSED_QUANT=0; B stays FUSED_QUANT=1. The F04-corrected reference is *not* mixed into the primary table. The fused B path and the B0 kernel were untouched by the F04 reference edit (block_int8_gemv.cu sha256 07270eb5…, extension 12c4e7fc6b19df56).

**Held constant between arms** (frozen v1.4 B flags; verified from the server identity of every session): INT8 H128 scope=all, keep-BF16 *.v,17.down,9.down,16.down, LM head bf16, JIT GEMV=1, fast sampler, step graph, eager decode auto, fast NAR, session=1, NAR query chunk auto, velocity graph, capacity-24GB flags, MIOPEN FIND_MODE=FAST, benchmark 0; flash attention; cuda_graph execution; deepselect_step_graph sampler; ODE32; cfg_scale=1.0; cot=full; abc=null; vae_core_frames=1024; vae_halo_frames=16; same model/delta/VAE weights (hashes), prompt, seed, budgets; same server launcher and warmup.

## 2. Preregistered design

Frozen at 2026-12-26T22:18:36Z before any F10 run. 23 pairs = 10 fixed-1024 + 5 fixed-2048 + 8 natural, 46 measured requests, 15 server sessions.

| group | pairs | semantic budget | ABC budget | prompt | seeds |
|---|---:|---:|---:|---|---|
| fixed 1024 | 10 | 1024 | 128 | upstream_song (en, restricted) | 831001 (same prompt/seed as H-era M01–M10; identical repeated workload) |
| fixed 2048 | 5 | 2048 | 128 | upstream_song (en, restricted) | 831001, 831002, 831003 (H-era M21–M23) + NEW 831004, 831005 (2 added to reach 5 pairs) |
| natural | 8 | 9000 (natural EOS) | 4096 | zh short/full, en short/full | 831001/831002 per prompt (H-era M24–M31) |

**Interleaving.** Pairs are grouped in blocks (1024: five blocks of 2; 2048: 2,2,1; natural: four blocks of 2). Within a block the first arm alternates R_legacy-first / B-first across blocks (block 1 R-first, block 2 B-first, ...). Consecutive same-arm requests are merged into one fresh server session. Execution order (46 measured members) and session membership are recorded in `analysis/f10/slot_plan.json` and `analysis/f10/ABLATION_PREREGISTRATION.json`.

| session | arm | pairs (in order) |
|---|---|---|
| 1 | R_legacy | 1024-01, 1024-02 |
| 2 | B | 1024-01, 1024-02, 1024-03, 1024-04 |
| 3 | R_legacy | 1024-03, 1024-04, 1024-05, 1024-06 |
| 4 | B | 1024-05, 1024-06, 1024-07, 1024-08 |
| 5 | R_legacy | 1024-07, 1024-08, 1024-09, 1024-10 |
| 6 | B | 1024-09, 1024-10 |
| 7 | R_legacy | 2048-01, 2048-02 |
| 8 | B | 2048-01, 2048-02, 2048-03, 2048-04 |
| 9 | R_legacy | 2048-03, 2048-04, 2048-05 |
| 10 | B | 2048-05 |
| 11 | R_legacy | NAT-01, NAT-02 |
| 12 | B | NAT-01, NAT-02, NAT-03, NAT-04 |
| 13 | R_legacy | NAT-03, NAT-04, NAT-05, NAT-06 |
| 14 | B | NAT-05, NAT-06, NAT-07, NAT-08 |
| 15 | R_legacy | NAT-07, NAT-08 |

Every server session: fresh process, new campaign id `YUE2-INT8-1.5-PERF-RB`, port 39100, dedicated state dir `state-v15/perf`; one GPU job at a time under the v15 flock; one short 1024-shape warmup (upstream_song, seed 999001, ODE32 ABC128 SEM1024) after every server start before formal requests (v1.4 parity; not counted); failures retried max 2; a row is valid only if all gates pass.

**Endpoints (frozen).** PRIMARY: `client_wall_s` — wall of POST /v1/audio/generations measured with time.perf_counter() around the HTTP call (includes HTTP transport; excludes server start, warmup, load). SECONDARY: server_inference_s; AR ABC seconds; AR Semantic seconds; transition; prefill_seconds (interface reports 0.0 for both arms: prefill is not separately instrumented); NAR; VAE decode/write; audio_seconds; RTF; peak_memory_mb; Windows dedicated/shared memory; token counts and stop reasons.

**Statistics (frozen).** speedup = sum(T_R)/sum(T_B); time_reduction = 1 − sum(T_B)/sum(T_R); saved_seconds = sum(T_R) − sum(T_B); paired median = median over pairs of T_R,i/T_B,i. Bootstrap: 20000 resamples, seed 74074 (numpy SeedSequence(74074).spawn(4): three per-group integer index draws; overall = stratified by group; child 3 = pooled-unstratified sensitivity). CI = two-sided 95% percentile [2.5, 97.5]. Acceptance: F10 PASS = design executed with valid per-row dispatch proof and complete deliverables; the sign of any speedup is a result, not a pass criterion. If the CI includes 1.0, say no clear speedup was demonstrated; negative results are reported verbatim.

**Divergence disclosure.** R and B may diverge in generated tokens (different quantization arithmetic); token counts, token-sequence equality, audio duration and RTF are recorded per pair. The primary timing ratio is not token-matched by construction; fixed-trajectory replay (same token sequence forced through both arms) isolates timing from length/sampling divergence.

## 3. Identity and dispatch proof (all rows)

- Primary rows with SUCCESS: **46**; every row's per-response quant_dispatch equals its session worker quant_dispatch: **True**.
- Dispatch variants observed (count): B|mode=fused|fused=True|quant_ref=exact|symbol=quantize_act_h128|requested=1|extver=12c4e7fc6b19df56 ×23; R_legacy|mode=reference|fused=False|quant_ref=legacy|symbol=None|requested=0|extver=12c4e7fc6b19df56 ×23
- identity gates required/passed for every session: device AMD Radeon RX 7900 XTX/gfx1100, total memory 25728102400, torch 2.14.0+rocm10.1.0, HIP 7.16.*, model/delta/VAE sha256, patched_modules=165, model_path_is_symlink, all frozen env flags, per-arm quant_dispatch; no identity error in any session.
- source pins: int8_h128.py sha256 27b2da842329cc33b8e18e499c9b922e3913e54b04d5730db68938015fb764e5 (v1.5 final incl. QUANT_REF switch); block_int8_gemv.cu sha256 07270eb53e9748ca61272629e8f9ffc977b8bd1d35502ac017bdfd872427638a; extension_version 12c4e7fc6b19df56.

## 4. Primary paired timing results (client_wall_s)

| group | n pairs | sum T_R (s) | sum T_B (s) | speedup (ratio of sums) | 95% CI | time reduction | 95% CI | saved (s) | 95% CI | paired median ratio | 95% CI |
|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|---|
| fixed 1024 | 10 | 258.83 | 218.17 | **1.1863** | [1.1845, 1.1883] | 15.71% | [15.5788, 15.8477] | 40.66 | [40.3290, 41.0214] | 1.1856 | [1.1839, 1.1887] |
| fixed 2048 | 5 | 234.40 | 203.99 | **1.1491** | [0.9995, 1.2861] | 12.98% | [-0.0502, 22.2439] | 30.41 | [-0.1123, 57.1988] | 1.1808 | [0.9069, 1.3751] |
| natural | 8 | 1,422.60 | 1,298.56 | **1.0955** | [1.0152, 1.1879] | 8.72% | [1.4949, 15.8165] | 124.04 | [20.4384, 225.4525] | 1.1036 | [1.0077, 1.2011] |
| **overall (stratified)** | 23 | 1,915.83 | 1,720.72 | **1.1134** | [1.0497, 1.1858] | 10.18% | [4.7310, 15.6718] | 195.11 | [88.9791, 300.9144] | 1.1846 | [1.1820, 1.1876] |

- **1024:** 10 pairs, all valid; per-pair ratio range 1.1820–1.1924; 10/10 pairs ratio>1; bootstrap P(ratio≤1)=0.0000; paired median saved 4.051 s.
- **2048:** 5 pairs, all valid; per-pair ratio range 0.9069–1.3751; 4/5 pairs ratio>1; bootstrap P(ratio≤1)=0.0254; paired median saved 6.420 s.
- **natural:** 8 pairs, all valid; per-pair ratio range 0.9035–1.3700; 7/8 pairs ratio>1; bootstrap P(ratio≤1)=0.0091; paired median saved 17.083 s.
- **overall:** stratified across the three groups (n=23); pooled-unstratified sensitivity speedup 1.1134x, CI [1.0507, 1.1879].

CI interpretation (pre-registered rule): fixed-1024 CI excludes 1.0 (clear speedup); fixed-2048 CI includes 1.0 -> no clear speedup demonstrated at 2048 (n=5, 4/5 pairs >1, wide CI from R/B token/length divergence); natural CI excludes 1.0 (n=8, 7/8 pairs >1); overall stratified CI excludes 1.0. Point estimates: 1024 1.1863x, 2048 1.1491x, natural 1.0955x, overall 1.1134x. The overall paired median (1.1846) weights all 23 pairs equally (dominated by the short fixed-1024 pairs); the ratio-of-sums (1.1134x) is time-weighted; the primary endpoint is the ratio of sums.

Per-pair detail (all columns incl. stage seconds, tokens, memory, dispatch: `PERFORMANCE_PAIRS.csv`):

| pair | group | order | seed | T_R (s) | T_B (s) | ratio R/B | saved (s) | tokens R (abc+sem) | tokens B | token seq equal |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1024-01 | 1024 | R_legacy-first | 831001 | 25.904 | 21.896 | 1.1831 | 4.009 | 128+1024 | 128+1024 | False |
| 1024-02 | 1024 | R_legacy-first | 831001 | 25.873 | 21.810 | 1.1863 | 4.063 | 128+1024 | 128+1024 | False |
| 1024-03 | 1024 | B-first | 831001 | 25.881 | 21.793 | 1.1876 | 4.087 | 128+1024 | 128+1024 | False |
| 1024-04 | 1024 | B-first | 831001 | 25.905 | 21.725 | 1.1924 | 4.181 | 128+1024 | 128+1024 | False |
| 1024-05 | 1024 | R_legacy-first | 831001 | 25.901 | 21.912 | 1.1820 | 3.989 | 128+1024 | 128+1024 | False |
| 1024-06 | 1024 | R_legacy-first | 831001 | 25.884 | 21.856 | 1.1843 | 4.029 | 128+1024 | 128+1024 | False |
| 1024-07 | 1024 | B-first | 831001 | 25.852 | 21.816 | 1.1850 | 4.036 | 128+1024 | 128+1024 | False |
| 1024-08 | 1024 | B-first | 831001 | 25.912 | 21.873 | 1.1846 | 4.039 | 128+1024 | 128+1024 | False |
| 1024-09 | 1024 | R_legacy-first | 831001 | 25.891 | 21.759 | 1.1899 | 4.132 | 128+1024 | 128+1024 | False |
| 1024-10 | 1024 | R_legacy-first | 831001 | 25.825 | 21.734 | 1.1882 | 4.091 | 128+1024 | 128+1024 | False |
| 2048-01 | 2048 | R_legacy-first | 831001 | 56.167 | 47.568 | 1.1808 | 8.600 | 128+2048 | 128+1994 | False |
| 2048-02 | 2048 | R_legacy-first | 831002 | 42.460 | 46.819 | 0.9069 | -4.359 | 128+1624 | 128+2048 | False |
| 2048-03 | 2048 | B-first | 831003 | 56.421 | 41.032 | 1.3751 | 15.389 | 128+2048 | 128+1794 | False |
| 2048-04 | 2048 | B-first | 831004 | 38.945 | 32.525 | 1.1974 | 6.420 | 128+1469 | 128+1450 | False |
| 2048-05 | 2048 | R_legacy-first | 831005 | 40.406 | 36.042 | 1.1211 | 4.364 | 128+1531 | 128+1536 | False |
| NAT-01 | natural | R_legacy-first | 831001 | 161.704 | 118.028 | 1.3700 | 43.676 | 1630+4281 | 1353+3770 | False |
| NAT-02 | natural | R_legacy-first | 831002 | 159.938 | 133.165 | 1.2011 | 26.773 | 1798+4090 | 1663+4031 | False |
| NAT-03 | natural | B-first | 831001 | 150.049 | 142.657 | 1.0518 | 7.392 | 1523+3994 | 1818+4184 | False |
| NAT-04 | natural | B-first | 831002 | 182.466 | 153.798 | 1.1864 | 28.668 | 1969+4551 | 1937+4438 | False |
| NAT-05 | natural | R_legacy-first | 831001 | 147.365 | 163.110 | 0.9035 | -15.745 | 1715+3826 | 1835+4780 | False |
| NAT-06 | natural | R_legacy-first | 831002 | 206.485 | 204.796 | 1.0082 | 1.689 | 2036+5124 | 2399+5562 | False |
| NAT-07 | natural | B-first | 831001 | 223.947 | 193.814 | 1.1555 | 30.132 | 2193+5430 | 2203+5363 | False |
| NAT-08 | natural | B-first | 831002 | 190.650 | 189.191 | 1.0077 | 1.459 | 2111+4661 | 2153+5268 | False |

## 5. Stage decomposition (ratio of sums, R/B)

| endpoint | 1024 | 2048 | natural | overall |
|---|---:|---:|---:|---:|
| client_wall_s | 1.1863 | 1.1491 | 1.0955 | 1.1134 |
| server_inference_s | 1.1865 | 1.1492 | 1.0955 | 1.1134 |
| abc_seconds | 1.2713 | 1.2789 | 1.2234 | 1.2286 |
| semantic_seconds | 1.2631 | 1.2435 | 1.1404 | 1.1716 |
| ar_seconds | 1.2639 | 1.2457 | 1.1603 | 1.1832 |
| nar_seconds | 0.9971 | 0.9951 | 0.9434 | 0.9570 |
| vae_decode_seconds | 0.9436 | 0.8256 | 0.9559 | 0.9348 |
| vae_seconds | 0.9748 | 0.8364 | 0.9557 | 0.9385 |
| audio_seconds | 1.0000 | 0.9884 | 0.9615 | 0.9727 |

Reading (three qualifications matter):
- **fixed 1024 (token/length-matched):** audio 40.9587 s and token counts 128+1024 are identical in both arms. The difference is concentrated in the AR decode stages: ABC 1.2713x, Semantic 1.2631x, AR 1.2639x; NAR 0.9971x and VAE decode 0.9436x are ~unchanged (noise, VAE slightly favours R). This matches the mechanism: only AR activation quantization changed and the same number of AR steps was executed (fixed budget).
- **2048 / natural (not token-matched):** R/B token counts and audio lengths diverge. 2048: R total tokens 9360 vs B 9462 (+1.1% B), mean audio 69.76 vs 70.57 s (+1.2% B); natural: R 50932 vs B 52757 tokens (+3.6% B), mean audio 179.78 vs 186.98 s (+4.0% B). Because B did more work its NAR/VAE stage seconds look faster (natural NAR 0.9434x, VAE decode 0.9559x; audio_seconds 0.9615x) without any change to those implementations; stage ratios at those budgets are length-confounded and are NOT pure per-token speedups.
- The clean length-controlled per-step isolation is the fixed-trajectory replay (section 7): R_legacy/B step-time median ratio 1.1912x on the exact same 9435-token sequence. The AR-only gain at 1024 (1.2639x) is larger than that per-step figure because the AR stage includes prefill plus the ABC->semantic transitions and the reference overhead repeats per activation-quantization call; both agree in direction and magnitude.

ABC / semantic / AR stage sums are in PERFORMANCE_CI.json by_endpoint_ratio_of_sums; prefill_seconds is reported as 0.0 for both arms (not separately instrumented).
Component-level timing notes: the serving interface exposes no per-kernel quantization-kernel or INT8 GEMV timers (no profiler was used inside the timed path, to keep instrumentation separate). The finest-grained timing available is the forced-replay per-step median (19.11 ms B vs 22.77 ms R_legacy = 1.1912x), which covers the full AR decode step including activation quantization and the INT8 GEMV; the quantize_act_h128 dispatch is proven per row. AR prefill is reported as 0.0 (not separately instrumented).

## 6. Token divergence and output equality

| group | pairs | tokens_equal pairs | abc tokens equal | semantic tokens equal | R total tokens | B total tokens | mean R audio s | mean B audio s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 10 | 0 | 10 | 0 | 11520 | 11520 | 40.959 | 40.959 |
| 2048 | 5 | 0 | 0 | 0 | 9360 | 9462 | 69.759 | 70.575 |
| natural | 8 | 0 | 0 | 0 | 50932 | 52757 | 179.784 | 186.979 |

As preregistered, R and B can diverge in sampled tokens. In the fixed-1024 group the token counts are the same (128+1024 in all 20 rows; ABC token sequence equal in 10/10, semantic sequence differs in 10/10): the budget caps the counts but the sampled semantic tokens differ because the quantization arithmetic differs (legacy reference vs fused kernel), so a top-1 flip can occur at some steps. At 2048 and natural both ABC and semantic tokens differ, and so do token counts and audio duration (2048: R 9360 vs B 9462 tokens; natural: R 50932 vs B 52757). That is disclosed per pair. Timing conclusions are therefore not token-matched; the fixed-trajectory replay below is.

## 7. Fixed-trajectory replay (timing isolated from length/sampling divergence)

Method: the exact selected token sequence of the v1.4 natural candidate `B_p187_c0` (2435 abc + 2 transition + 6998 semantic = 9435 steps) was forced through each arm in a single worker (same kernel path as serving), step times recorded per step. Source: `analysis/f04/forced_replay` (numerics F04 run; F10 reuses its worker_result/comparison).

| comparison (ref → cand) | ref step median ms | cand step median ms | ratio ref/cand | top1 match | rel-L2 max | first top1 divergence |
|---|---:|---:|---:|---:|---:|---|
| R_legacy → B | 22.767 | 19.112 | 1.1912 | 0.9613 | 0.1253 | abc @ 135 |
| R_exact → B | 26.970 | 19.112 | 1.4111 | 0.9617 | 0.0597 | abc @ 210 |
| R_legacy → R_exact | 22.767 | 26.970 | 0.8442 | 0.9580 | 0.0746 | abc @ 135 |

The primary fixed-trajectory timing ratio (R_legacy/B, same 9435-step sequence) is 1.1912x. This confirms the direction/magnitude seen in the fixed-1024 group under an exactly token-matched workload: the timing gain is not an artefact of R generating longer or shorter audio. For the corrected exact reference (R_exact), the step ratio is 1.4111x.

Numeric side (context only; F04 owns this gate): same trajectory R_exact vs B top1 agreement 0.9617, relative_l2_max 0.0597. The pre-existing thresholds (top1>=0.99, relL2<=0.01) are not met; reported here only to disclose the forced-replay divergence.

## 8. Memory, temperature/frequency

- Server-reported `peak_memory_mb` (torch peak allocated): R mean 20,373 MB (max 24,920), B mean 20,214 MB (max 24,954).
- Windows memory sampler coverage: 14/23 pairs have at least one arm covered (all 1024; NAT-01..NAT-04 both arms; NAT-05 R only). The 1 s PowerShell sampler ran 22:20:50Z -> 01:21:03Z (3 h cap) and stopped mid-NAT-05; NAT-06..NAT-08 and all 2048 rows have no Windows counter value -> null (no zero fill). Server-reported peak_memory_mb is available for all 46 rows.
- Windows GPU Adapter Memory counters (1 s external sampler; per-request max inside [started_utc, finished_utc]): dedicated peak range R 13.65–24.92 GB, B 13.58–23.79 GB; shared peak max ~4.80 GB. The 1 s sampler catches allocation spikes only coarsely (values vary run-to-run); treat as indicative. WDDM shared memory is never counted as dedicated VRAM.
- WSL2 sysfs VRAM is unavailable (no mem_info_vram_used) → not used; value null, not zero.
- **Temperature / frequency: NOT AVAILABLE.** WSL2 has no hwmon, no rocm-smi; Windows GPU performance counters expose no temperature or clock counters; no thermal-zone instance. Recorded null (probe: `analysis/f10/TEMP_FREQ_AVAILABILITY.json`). Never fabricated.

## 9. Instrumentation separation and wall accounting

- Timing instrumentation is outside the measured path: client_wall_s is a perf_counter around the HTTP call in the driver; server_inference_s and stage seconds are the server's own counters already present in v1.4 responses. The only extra concurrent instrumentation is a read-only external PowerShell GPU-memory sampler (1 s, not used for timing) and the identity/hash checks before/after requests. Warmups, startup and identity fetch are excluded from paired timing; they are disclosed here.
- Paired timing total: sum of successful `client_wall_s` = 3,636.6 s (all primary rows); sum of session wall (server ready + warmup + requests, excludes shutdown) = 4,591.5 s; sum of warmups = 429.3 s; sessions completed = 15; attempts = 46 (failed attempts: 0).
- Successful-request timing is NOT total wall: over the whole F10 execution the lock-holding wall includes server startups (~34–48 s per session), warmups (~26–31 s), shutdown and the queue wait. Driver invocation windows: 1024 23:17:36Z->23:32:13Z (877 s), natural 00:56:03Z->01:46:45Z (3043 s), 2048 01:46:45Z->01:58:02Z (677 s); lock-queue waiting before those windows is not included. Full windows are in PERFORMANCE_CI.json wall_accounting.driver_invocations.
- Context — v1.4 formal B 384 (already in PERFORMANCE_BREAKDOWN.md, independently re-verified here): weighted RTF 0.93815195, P50 0.910882, P95 1.106166, RTF<1 308/384; sum client_wall 81364.5 s vs supervised campaign window 43.68 h (35.92 h excluding a 7.24 h manual pause), 35 supervisor process starts, 248 batches / 245 starts, 384 attempts with 2 quarantined retried partial runs. Successful-request timing ≠ total wall. These v1.4 numbers are B-only (fused) offline generation RTF — not full-duplex/streaming, and not a v1.5 R measurement.

## 10. Caveats and limitations

1. Only activation quantization differs: R is the pre-F04 Python reference; B is the fused HIP kernel. Both use the same INT8 H128 weights; the fused path is numerically not equal to the legacy reference (disclosed).
2. Fixed 1024/2048 pairs reuse the same upstream_song prompt and seed (repeated identical workloads, timing variance only), following the H-era mechanism design; they are not independent prompts. Natural pairs cover zh/en short/full prompts and do end naturally.
3. R and B may sample different token sequences: semantic tokens differed in all pairs; ABC tokens were equal only at 1024; token counts matched only at 1024; natural B produced +4.0% longer audio. The primary ratio is therefore token-matched only at 1024; fixed-trajectory replay is the length-controlled supplement.
4. client_wall_s includes HTTP transport; server_inference_s is server-side. Both lead to the same conclusion (ratios differ <0.1%).
5. prefill_seconds is reported 0.0 by the serving interface for both arms (not separately instrumented); its time is inside abc/semantic seconds.
6. Temperature/frequency are not exposed in this WSL2 environment and are null.
7. Memory: server peak_memory_mb is torch peak; Windows dedicated/shared peaks come from a coarse 1 s external sampler and are indicative only.
8. Single GPU, single host, one measurement campaign; block-interleaved with alternating first arm controls order/drift but does not eliminate it. No multi-GPU/throughput claim; offline RTF only.
9. R_exact (corrected reference) was secondary/optional and never mixed into primary tables; if not run it is marked not measured.
10. 7.2+ h of the v1.4 campaign window includes pauses and restarts; not a steady-state throughput claim.

## 11. Files

- `PERFORMANCE_ABLATION_R_B.md` — this report
- `PERFORMANCE_PAIRS.csv` — one row per pair (timings, ratio, saved_s, tokens, audio, stage seconds, memory, dispatch proof)
- `PERFORMANCE_RAW.jsonl` — one row per generation (request settings, client/server/stage seconds, tokens, stop, audio, RTF, memory, quant_dispatch, identity, timestamps)
- `PERFORMANCE_CI.json` — bootstrap statistics per group and overall, by-endpoint ratios, token equality, dispatch proof, wall accounting, forced replay
- `analysis/f10/ABLATION_PREREGISTRATION.json`, `analysis/f10/slot_plan.json`, `analysis/f10/TEMP_FREQ_AVAILABILITY.json`, `analysis/f10/rtf_recompute_verify.json`
- `logs/f10/` — driver logs (f10_smoke_1024.log = 1024 run; f10_natural_2048.log = natural + 2048 run)
- code: `scripts/f10_serve_yue2_perf.sh`, `scripts/f10_ablation_driver.py`, `scripts/f10_analysis.py`, `scripts/f10_report.py`; state ledger local: `state-v15/perf/ledger/*.jsonl`, `state-v15/perf/members/`.

Reproduce: run the driver under the v15 GPU flock (see analysis/f10/slot_plan.json + prereg), then `f10_analysis.py` and `f10_report.py`. The analysis is pure CPU; bootstrap is deterministic (seed 74074).

