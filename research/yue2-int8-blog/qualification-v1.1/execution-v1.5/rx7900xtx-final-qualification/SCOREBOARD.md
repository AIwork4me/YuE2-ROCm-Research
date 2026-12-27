# YuE2 INT8 1.5 — SCOREBOARD (living snapshot)

**Updated UTC:** 2026-12-27T03:00:00Z · **Campaign:** YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION
**Branch:** validation/yue2-int8-v15-final-qualification (base 2e3b348; PR #57 draft) · **Evidence root:** E
**Status:** native-PER snapshot; F02 PASS (hook-level); F05 NATIVE PER PASS (1536/1536); F10 PERFORMANCE_ATTRIBUTION_COMPLETE PASS (with caveats); **Q3O_FULL_PASS=CANCELLED_BY_USER** (user decision, insufficient VRAM; evidence archived, no zero-fill, no further Q3O work); **F03 VAE: numeric thresholds PASS but VAE_NUMERICS_PASS=FAIL (strict; supplementary fixed-evaluator paired validation executed, no-winner-flip clause NOT cleanly satisfied: 1/7 prompts p105 c1→c0), VAE_PERFORMANCE_MEASURED=PASS (14.83× steady-state)**; **no PENDING gates remain**; F12 last remote verification (072621e1) is pre-native/pre-F10 and superseded.

## Coverage (v1.5; native-vLLM PER; inherited v1.4 B0 generation ledger)

| quantity | v1.4 ledger | v1.5 target | v1.5 verified | gate |
|---|---:|---:|---:|---|
| Generation B | 384 | 384 | **384** (inherited B0, re-audited) | — (covered) |
| ASR repeats | 1536 fallback | 1536 | **1536 native** (`native-vllm-rocm101-0.36.0`; 0 errors; all-4-identical 384/384) | `NATIVE_PER_PASS` = **PASS** |
| Candidate metric values | 1536 | 1920 | **1536** | `WSB_1920_PASS` = **FAIL** |
| Selected prompts | 192 | 192 | **192** (native-PER four-metric selection) | — (covered) |
| Selected metric values | 768 | 960 | **768** | `SELECTED_960_PASS` = **FAIL** |
| Q3O values | 0 | 384 | **0 — CANCELLED_BY_USER, not zero-filled** | `Q3O_FULL_PASS` = **CANCELLED_BY_USER** (user decision, insufficient VRAM; evidence archived; no further Q3O work) |

No fake zeros: not-yet-evaluated is PENDING; Q3O is CANCELLED_BY_USER (0/384, not zero-filled). Inherited v1.4 fallback PER dataset preserved at `v14_fallback_inherited/` (reference only).
**EOS correction:** 376/384 ABC EOS, 378/384 semantic EOS; 10 candidates hit at least one generation cap (2 selected after native re-selection; 3 under fallback).

## Gate snapshot (18 gates)

| status | gates |
|---|---|
| **PASS (11)** | ENVIRONMENT_PASS, DATA_INTEGRITY_PASS, INT8_HARDWARE_PASS, HIP_GRAPH_PASS, DEEPSELECT_PASS (hook-level), NATIVE_PER_PASS (vLLM 0.36.0+rocm101), PERFORMANCE_ATTRIBUTION_COMPLETE (F10, with caveats), VAE_PERFORMANCE_MEASURED (F03, 14.83×), BLOG_CLAIMS_AUDITED, GITHUB_PUBLISHED (interim, pre-native/pre-F10), REMOTE_VERIFIED (interim, pre-native/pre-F10) |
| **PASS_WITH_SCOPE (1)** | ASR_REPRODUCIBILITY_RESOLVED (inherited fallback ledger; attribution + D1/D2 reproduction; NOT remediated) |
| **FAIL (5)** | INT8_NUMERICS_PASS, FORCED_REPLAY_PASS, VAE_NUMERICS_PASS, WSB_1920_PASS, SELECTED_960_PASS |
| **CANCELLED_BY_USER (1)** | Q3O_FULL_PASS — user decision, insufficient VRAM; evidence archived; no zero-fill; no further Q3O work |

**Gate counts:** 11 PASS / 1 PASS_WITH_SCOPE / 5 FAIL / 1 CANCELLED_BY_USER / 0 PENDING (18). `VAE_NUMERICS_PASS=FAIL` is a strict gate FAIL after the executed supplementary rule; numeric thresholds themselves PASS.

Judgements (details `FINAL_ACCEPTANCE.json`): ENGINEERING_BLOG_READY = YES_WITH_SCOPE; FULL_SCIENTIFIC_QUALIFICATION = NO; AMD_PUBLICATION_REVIEW_READY = NO.

**Q3O status mapping:** the 2026-12-27 user decision cancelled all Q3O-related work (insufficient VRAM); this snapshot writes **CANCELLED_BY_USER**. `FINAL_ACCEPTANCE.gate_status.Q3O_FULL_PASS` records the same decision as `CANCELLED` with `user_cancellation`; Q3O remains 0/384 and evidence is archived (no zero-fill, no further Q3O work). `WSB_1920_PASS` and `SELECTED_960_PASS` remain FAIL.

## F10 R/B ablation — PASS (gate reading: design + dispatch + deliverables; not significance at every group)

| group | n | sum T_R / T_B (s) | speedup (ratio of sums) | 95% CI | note |
|---|---:|---:|---:|---|---|
| fixed 1024 | 10 | 258.83 / 218.17 | **1.1863×** | [1.1845, 1.1883] | clear speedup, 10/10>1 |
| fixed 2048 | 5 | 234.40 / 203.99 | **1.1491×** | [0.9995, 1.2861] | **includes 1.0 → no clear speedup**, 4/5>1 |
| natural | 8 | 1,422.60 / 1,298.56 | **1.0955×** | [1.0152, 1.1879] | CI excludes 1.0 but **length-confounded** (B tokens +3.6%, audio +4.0%), 7/8>1 |
| overall stratified | 23 | 1,915.83 / 1,720.72 | **1.1134×** | [1.0497, 1.1858] | 21/23>1; ratio-of-sums is time-weighted |

- 23 pairs / 46 members / 15 sessions / 0 failed attempts; dispatch proof 46/46 (R_legacy reference/legacy vs B fused/quantize_act_h128).
- Token divergence: counts equal only at 1024 (11,520 both; ABC equal 10/10; semantic seq differs 10/10); 2048 R 9,360 vs B 9,462; natural R 50,932 vs B 52,757. No pair identical output tokens.
- Forced-trajectory replay 9,435 steps: R_legacy/B step median 22.7675/19.1125 ms = 1.1912×; R_exact/B 26.9695/19.1125 = 1.4111× (supporting only; F04 numeric gate still FAIL). R_exact extra arm NOT measured.
- Wall: sum client_wall 3,636.55 s; session wall 4,591.54 s; warmups 429.28 s.
- Do not claim "whole-song universally faster", "2048 clear speedup", "natural length-matched speedup", or quality neutrality.

## F03 VAE — numeric thresholds PASS but gate FAIL (strict); performance PASS

- 44 V1×V0 start pairs, 11 inputs (8 real zh/en latents + boundary 1023/1024/1025), 2 independent processes per variant, 5 steady decodes/input/variant.
- All 8 frozen numeric thresholds PASS: worst max_abs 2.4244e-5, NRMSE 2.0729e-6, SNR min 113.67 dB, multires_logmag_nrmse 1.4946e-6, peak_rel 9.5439e-7, rms_rel 6.1642e-9, silence 5.3778e-7, clip 0.0; finite/shape/SR/channels/length OK.
- V0 and V1 repeatability 11/11; V1 outputs == v1.4 formal candidate hashes for 8 real latents.
- **V0↔V1 PCM24 NOT bit-identical (0/11; FLAC 0/11) → the `vae_tolerance.json` supplementary fixed-evaluator paired validation was EXECUTED** (frozen WSB PER; 8 slots × 4 repeats; 275.3 s): 3/8 slots PER exactly equal; 4/8 shift +0.13..+1.95 pp; 0/8 new ASR truncation; **1/7 prompts winner FLIP — prompt 105 c1→c0 — driven by the pre-existing v1.4 4/4-truncation outlier B_p105_c0 (formal PER 6.355 → 0.198 on V0 audio)**; fully paired prompt 115 no flip. The frozen no-winner-flip clause is NOT cleanly satisfied → **`VAE_NUMERICS_PASS` = FAIL (strict gate; numeric thresholds PASS)**; no bit-identical or quality non-inferiority claim.
- **Performance PASS**: steady-state GPU-synced **14.83× combined** (V0 473.47 s vs V1 31.92 s over 11 inputs; starts 14.78×/14.89×); V1 0.01050 s/audio-s (1.05% of audio) vs V0 0.15551 (15.55%); cold first-latent 133.64 → 4.55 s; peak torch reserved 11.87 GiB; WDDM dedicated peak 12.773 GiB, shared 0.403 GiB (not dedicated).
- Whole-song: v1.4 weighted RTF 0.9382; VAE decode 3,067.98 s = 3.54% of audio; RTF excluding VAE 0.9021; VAE contribution 0.0360 (read-only projection; no 384 re-run). [V15-VAE-01..05]

## Headline numbers (native-vLLM PER; RX 7900 XTX only)

- Offline weighted RTF **0.93815195**, P50 0.910882, P95 1.106166, mean 0.921264; RTF<1 308/384; Σwall 81,364.538 s / Σaudio 86,728.528 s. Not streaming.
- All-384 (native PER): micro PER **17.755349%** (55,081/310,222), SongBench 6.709830, MuQ-MuLan 0.501164, AllMusicCaps 0.405755, Q3O CANCELLED_BY_USER (0/384).
- Selected-192 (native-PER four-metric selection): micro PER **8.410751%** (13,046/155,111), SongBench 6.720979, MuQ-MuLan 0.503760, AllMusicCaps 0.409897, Q3O CANCELLED_BY_USER (0/192).
- Fallback reference only: all-384 37.616932%; selected-192 17.406889% / 6.716364 / 0.504464 / 0.410076.
- INT8 numeric gate: dequant rel L2 max **0.00151846 > 1e-4 (FAIL)**; corrected reference 0/6,164,480 mismatch; forced replay top-1 **0.961738** < 0.99, rel-L2 max **0.059733** > 0.01 (FAIL).
- Native vs fallback: text exact 4/384; per exact 7/384; native better 360, worse 17, equal 7 → new independent PER protocol, not a quality gain.
- Q3O 0/384 — CANCELLED_BY_USER (user decision, insufficient VRAM; evidence archived; no zero-fill; no further Q3O work); WSB_1920_PASS / SELECTED_960_PASS remain FAIL.
- F02 PASS (hook-level): 19/19 instrumented requests reconciled; AR 43,701/43,701; NAR 1,216/1,216; 51/51 topk calls; 8 AR captures; 0 eager fallback; digest c090b684….
- F12: last remote verification PASS at 072621e1… (401 entries, 0 mismatch) is **pre-native/pre-F10**; final snapshot needs re-commit/re-manifest/re-verify.
