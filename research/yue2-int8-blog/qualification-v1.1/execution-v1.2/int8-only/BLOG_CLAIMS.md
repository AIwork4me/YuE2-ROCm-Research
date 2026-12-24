# Blog Claims Ledger — B-only (`execution-v1.2/int8-only`)

Status legend: **ALLOWED** (bound to published evidence and applicable gates),
**BLOCKED/PENDING** (do not write as a completed claim), **FORBIDDEN** (contradicted
by evidence). Coverage completion is reported separately from losslessness and
editorial approval.

| ID | Claim | Status | Bound evidence |
|---|---|---|---|
| C1 | This campaign evaluates only arm B (YuE2-3B + published INT8 H128 delta + fused HIP activation quantization); no new A/R jobs were run. | ALLOWED (scope/mode) | `campaign_mode.json`, `protocol/roster_projection.json`, `STATUS.json` (`new_A_jobs=0`) |
| C2 | All 384 B slots, 1,536 ASR repeats, 1,920 candidate metric values, 192 selected rows and 960 selected values are complete. | BLOCKED until FINAL | `STATUS.json`, `SCOREBOARD.md`, `analysis/recomputed_public_B.json`, `REMOTE_VERIFICATION_B.json` |
| C3 | B uses INT8 DOT4 hardware dot-product instructions for the dispatched INT8 GEMV; the formal B path does not use WMMA. | ALLOWED (current static + real dispatch; exact current opcode spelling `v_dot4_i32_iu8` with `neg_lo:[1,1,0]`, no WMMA) | `ACCELERATION_AUDIT.md`, `evidence/isa_current/static_isa.json`, `evidence/current/trace_B_summary.json` (16,335 INT8 GEMV launches in 96 steps) |
| C4 | Fused HIP activation quantization (`quantize_act_h128`) is active for all 165 INT8 modules (330 weight/scale tensors). | ALLOWED (current live identity `mode=fused`, 165 patched modules; 10,791 fused-quant launches in trace) | `runtime_manifest.json`, `evidence/current/trace_B_summary.json`, `trace_B_identity.json` |
| C5 | INT8/fused quantization is numerically **lossless** versus the reference path. | **FORBIDDEN** — current recheck fails: activation dequant relative L2 max 1.6755e-3 > 1e-4 (736/6,164,480 codes differ by 1); current R/B top-1 0.96939 < 0.99 and L2 max 0.05745 > 0.01; historical full 1,154-step also fails. | `evidence/current/activation_numerics_current.json`, `forced_replay_R_B_current*.json`; historical Q evidence |
| C6 | Old B4-Safe rows=1 and fused BF16 projections are active in B. | **FORBIDDEN / NOT CLAIMED** — env names are not read by the current fork, and BF16 `.weight` fusion would bypass INT8 `_qw/_sw`; mixed Q/K INT8 + V kept BF16 cannot be concatenated as a naive BF16 QKV. | `ACCELERATION_AUDIT.md`, source audit |
| C7 | Legacy VAE V1 (`MIOPEN_FIND_MODE=FAST`, benchmark off, FP32, core/halo 1024/16) is the selected decoder implementation. | ALLOWED (historical selection + current bit-exact PCM24 replay on B_p187_c1 latent) | `evidence/current/vae_v1_current.json`, `../../evidence/vae/vae_selection.json`, candidate `config.json` |
| C8 | PER primary results are from native ROCm vLLM 0.19.1. | **BLOCKED** while only Transformers ROCm fallback is available; any fallback table must be labeled `transformers-rocm-fallback` and never called native. | `asr_repeats_B.jsonl`, `STATUS.json` (`NATIVE_PER`), evaluator receipts |
| C9 | Absolute full-song generation efficiency (RTF, × realtime, P50/P95, stage split, VRAM) is reportable from this B run. | ALLOWED for measured B records only (n=5 locally; partial coverage, not extrapolated); no A/B speedup claim. | `EFFICIENCY_B.md`, `EFFICIENCY_B.json`, `ACCELERATION_AUDIT.md` |
| C10 | A/B or INT8 lossless non-inferiority is established by this campaign. | **FORBIDDEN** — A was not run and full coverage is not yet complete. | `SCOPE.md`, `STATUS.json` |
| C11 | GitHub public data are independently recomputable from a fixed commit SHA with exact B coverage and selection. | BLOCKED until `REMOTE_VERIFICATION_B.json` passes FINAL at the fixed data commit. | `REMOTE_VERIFICATION_B.json`, `analysis/recomputed_public_B.json` |

## Permanent-link rule

Any URL used in the Blog or PR must point to a fixed commit SHA (not `main`,
`master`, or a moving branch head). The commit SHA, data SHA-256 and receipt
SHA-256 are recorded in `REMOTE_VERIFICATION_B.json` and `EVIDENCE_INDEX.md`
once verification passes.
