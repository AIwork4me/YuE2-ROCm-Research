# EVIDENCE_INDEX — v1.5 claim → experiment → raw data → recompute → fixed SHA

**Campaign:** `YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION` · **Snapshot:** 2026-12-26T23:31Z (F02/F05/F12 addenda; draft cut 23:00Z) · **Evidence root:** `qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification/` (E).

This index maps every claim family in `BLOG_CLAIMS.md` and every headline number to (a) an experiment ID from `PREREGISTRATION_V15.json::experiment_order`, (b) the raw data file, (c) the recompute/verify script, and (d) a fixed GitHub reference. Paths below are relative to E unless prefixed `D/` or `H/`.

## 0. Fixed GitHub references

| tag | fixed reference |
|---|---|
| **v1.4 anchor** | `2e3b34817af7a717ad1c84b81440eb70cf425c8a` — PR #56 head, branch `validation/yue2-int8-blog-rx7900xtx-wsl2-v14` |
| **v1.3 anchor** | `d09fc2a2fa4bee129b5c9b1243ccd59e6dd6204f` — PR #55 head, branch `validation/yue2-int8-blog-w7900` |
| **v1.5 remote-verified interim commit** | `072621e1bbd0e9052c74d68fc9cdf415906d9da2` — remote-verified 2026-12-26T23:27:12Z by `REMOTE_VERIFICATION.json` (clean clone `/tmp/v15_remote_clone`; 401 manifest entries, 0 mismatch/missing/extra; recompute PASS_4_OF_5_NO_Q3O; doc links 0 broken). **Interim snapshot**; superseded after F05/VAE/F10 updates. |
| **v1.5 URL template (interim)** | `https://github.com/AIwork4me/YuE2-ROCm-Research/blob/072621e1bbd0e9052c74d68fc9cdf415906d9da2/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification/<rel>` — the interim remote-verified commit; final commit set by lead after F05/VAE/F10 updates |
| **v1.4 URL template** | `https://github.com/AIwork4me/YuE2-ROCm-Research/blob/2e3b34817af7a717ad1c84b81440eb70cf425c8a/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/<rel>` |
| **v1.3 URL template** | `https://github.com/AIwork4me/YuE2-ROCm-Research/blob/d09fc2a2fa4bee129b5c9b1243ccd59e6dd6204f/research/yue2-int8-blog/qualification-v1.1/execution-v1.3/rocm101-int8-only/<rel>` |

In the tables below, `V15:<rel>` = the v1.5 URL template applied to `<rel>` (interim verified 072621e1; final commit set by lead); `V14:<rel>` and `V13:<rel>` use the fixed anchor SHAs above. `D/<rel>` = `execution-v1.4/rx7900xtx-wsl2-int8-only/<rel>`; `H/<rel>` = `execution-v1.3/rocm101-int8-only/<rel>`.

**Manifest:** the lead builds `MANIFEST_SHA256.txt` and `PUBLICATION_MANIFEST.json` with `scripts/v15_build_publication_manifest.py` (files >8 MiB excluded and recorded in the manifest; >40 MiB cannot be inline). Verification from the repo root: `sha256sum -c research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification/MANIFEST_SHA256.txt`. The publication manifest also records the lead's commit and the remote verification receipt (`REMOTE_VERIFICATION.json`).

**F12 interim (2026-12-26T23:27:12Z):** clean-clone remote verification PASS at `072621e1bbd0e9052c74d68fc9cdf415906d9da2` — 401 manifest entries, 0 mismatch/missing/extra, path depth OK, independent CPU recompute PASS_4_OF_5_NO_Q3O (n_errors 0, aggregates equal), denominator checks true, doc links 0 broken (`REMOTE_VERIFICATION.json`). This is an **interim snapshot**; after the F05/VAE/F10 updates the lead must re-commit, re-manifest and re-verify.

## 1. Claim → experiment → raw data → recompute

| claim IDs | experiment | raw data (E unless prefixed) | recompute / verify | fixed path |
|---|---|---|---|---|
| V15-ENV-01/02 | E01 (F01) | `evidence/v15_environment_verification.json`; `audit/PHASE0_SNAPSHOT.json`; `F01_ENVIRONMENT_HISTORY_AUDIT.md` | D `scripts/verify_rocm101_runtime_v14.py` (8/8 checks); `scripts/verify_int8_isa_v15.py` | V15:evidence/v15_environment_verification.json; V14:evidence/ENVIRONMENT_VERIFICATION.json |
| V15-ENV-03 | E00 | `F01_ENVIRONMENT_HISTORY_AUDIT.md`; `audit/PHASE0_SNAPSHOT.json`; `PREREGISTRATION_V15.json::anchor` | `audit/PHASE0_SNAPSHOT.json` git evidence; PR state recorded in F01 | V15:F01_ENVIRONMENT_HISTORY_AUDIT.md |
| V15-ENV-04 | E00 | `generation_runs_B.jsonl` sha256 `5d2bfb54…`; `RESULT_APPLICABILITY.md` | `scripts/v15_independent_recompute.py` (input hashes); compare with `D/generation_runs_B.jsonl` | V15:RESULT_APPLICABILITY.md; V14:generation_runs_B.jsonl |
| V15-GEN-01 | E08 (F08/F09) | `generation_runs_B.jsonl` (384 rows); `INDEPENDENT_RECOMPUTE.json` | `scripts/v15_independent_recompute.py` | V15:generation_runs_B.jsonl |
| V15-GEN-02 | E08 audit | `generation_runs_B.jsonl::stop.{abc,semantic}.{eos,truncated,stop_reason}` | recount (this audit; see `TECHNICAL_BRIEF_EN.md` §3 / `WSB_FULL_RESULTS.md` §5.2) | V15:generation_runs_B.jsonl |
| V15-GEN-03/04/07 | E09 (F10 RTF part) | `RTF_FULL_384.csv`; `generation_runs_B.jsonl`; `PERFORMANCE_BREAKDOWN.md`; `analysis/f10/rtf_stats.json` | `scripts/v15_rtf_recompute.py` | V15:RTF_FULL_384.csv |
| V15-GEN-05 | E09 | `PERFORMANCE_BREAKDOWN.md` §3 (from D `RECOVERY_LOG.md` / state ledgers) | direct sum over D supervisor ledgers | V15:PERFORMANCE_BREAKDOWN.md |
| V15-WSB-01/02/03/04/05/06/07/09/10 | E08 (F08/F09) | `asr_repeats_B.jsonl`; `metric_results_B.jsonl`; `candidate_scores_B.csv`; `selected_192_B.csv`; `WSB_STATISTICS.json`; `WSB_BOOTSTRAP_CI.csv`; `bootstrap_rows.json`; `INDEPENDENT_RECOMPUTE.json`; `Q3O_COVERAGE.json` | `scripts/v15_independent_recompute.py` | V15:WSB_STATISTICS.json; V15:WSB_BOOTSTRAP_CI.csv; V15:WSB_FULL_RESULTS.md |
| V15-WSB-08 | E05 (F06) | `winner_changes.csv`; `analysis/f06/winner_flips.csv`; `ASR_CROSS_PLATFORM_AUDIT.csv` | `analysis/f06/f06_build_tables.py` | V15:winner_changes.csv |
| V15-ASR-01/02 | E05 | `ASR_CROSS_PLATFORM_AUDIT.csv`; `ASR_TRUNCATION_ANALYSIS.csv`; `ASR_DIFFERENCE_RCA.md`; `analysis/f06/F06_SUMMARY.json`; `analysis/f06/claim_checks.json` | `analysis/f06/f06_build_tables.py`; `analysis/f06/f06_compare_experiments.py` | V15:ASR_CROSS_PLATFORM_AUDIT.csv |
| V15-ASR-03/04 | E05 | `PER_REPRODUCIBILITY.md`; `analysis/f06/reproducibility_agreement.csv`; `analysis/f06/experiments/*.json` | `analysis/f06/f06_asr_probe.py`, `f06_compare_experiments.py` | V15:PER_REPRODUCIBILITY.md |
| V15-NUM-01/02/05/08 | E02 (F04) | `NUMERICAL_QUALIFICATION.md`; `INT8_NUMERICS_BEFORE_AFTER.json`; `INT8_LAYER_ERROR.csv`; `INT8_FIRST_DIVERGENCE.json`; `analysis/f04/corrected_reference_verify.json`; `analysis/f04/extended_verify_partial_from_log.json` | `analysis/f04/f04_build_before_after.py`; `f04_make_layer_csv.py`; `f04_isolated_corrected_verify.py`; `f04_extended_verify.py` | V15:NUMERICAL_QUALIFICATION.md; V15:INT8_NUMERICS_BEFORE_AFTER.json |
| V15-NUM-03 | E02 | `analysis/f04/extended_verify_partial_from_log.json` | `analysis/f04/f04_extended_verify.py` | V15:NUMERICAL_QUALIFICATION.md §4 |
| V15-NUM-04 | E02 | `FORCED_REPLAY_R_B.json`; `analysis/f04/forced_replay/compare_R_B.json`; `compare_Rold_B.json`; `compare_Rold_R.json` | `analysis/f04/f04_replay_compare.py`; `scripts/run_forced_replay.py` | V15:FORCED_REPLAY_R_B.json |
| V15-NUM-06 | E02 | `INT8_ISA_VERIFICATION.json`; `KERNEL_PATCH.diff` | `scripts/verify_int8_isa_v15.py` | V15:INT8_ISA_VERIFICATION.json |
| V15-NUM-07/09 | E02 | `RESULT_APPLICABILITY.md`; `NUMERICAL_QUALIFICATION.md` §6; `analysis/f04/B0_snapshot/SHA256SUMS.txt` | ISA/extension hash comparison; no B1 build | V15:RESULT_APPLICABILITY.md |
| V15-GRAPH-01/02/03, V15-DS-01 | E04 (F02) — PASS at 23:25Z | `HIP_GRAPH_VERIFICATION.json`; `HIP_GRAPH_VERIFICATION.md`; `DEEPSELECT_VERIFICATION.md`; `GRAPH_REQUEST_RECONCILIATION.csv`; `GRAPH_REPLAY_EVENTS.jsonl`; `analysis/f02/raw/f02_analysis_summary.json`; `analysis/f02/raw/topk_trace_analysis.json`; `patches/graph_audit_v15.patch` | `analysis/f02/f02_analyze.py`; `f02_graph_runner.py`; `f02_profile_analyze.py` | V15:HIP_GRAPH_VERIFICATION.json; V15:DEEPSELECT_VERIFICATION.md |
| V15-VAE-01 | E03 (F03) | in-flight: `analysis/f03/runs/smoke_v1_boundary1024/worker_result.json`, `analysis/f03/logs/smoke_v1.log`; deliverables `VAE_NUMERICS.json`, `VAE_QUALIFICATION.md`, `VAE_TIMING_RAW.csv`, `VAE_PCM24_COMPARISON.csv`, `VAE_BOUNDARY_TESTS.json` (to appear) | `scripts/v15_analyze_vae.py`; `scripts/v15_vae_worker.py`; `scripts/v15_vae_run_one.sh` | V15:analysis/f03/ (pending final files) |
| V15-PERF-01 | E09 (F10) — PARTIAL | `PERFORMANCE_CI.json`; `PERFORMANCE_PAIRS.csv`; `PERFORMANCE_RAW.jsonl`; `logs/f10/f10_smoke_1024.log`; `analysis/f10/ABLATION_PREREGISTRATION.json`; `analysis/f10/slot_plan.json` | `scripts/f10_ablation_driver.py`; `scripts/f10_analysis.py` | V15:PERFORMANCE_CI.json; V15:PERFORMANCE_PAIRS.csv |
| V15-VLLM-01/02/03 | E06 (F05) — PENDING | `VLLM_ROCM_BUILD.md`; `VLLM_RUNTIME_VERIFICATION.json`; `NATIVE_PER_QUALIFICATION.json`; `analysis/f05/runtime_verify.json`; `analysis/f05/probe_raw.jsonl`; `analysis/f05/probe_retry.jsonl`; `analysis/f05/probe_run.log`; `analysis/f05/NATIVE_VLLM_PREREG.md` | `analysis/f05/f05_runtime_verify.py`; `f05_engine_probe.py`; `scripts/run_native_per_v15.py` | V15:VLLM_RUNTIME_VERIFICATION.json; V15:NATIVE_PER_QUALIFICATION.json; V15:VLLM_ROCM_BUILD.md |
| V15-Q3O-01..04 | E07 (F07) | `Q3O_CAPACITY_RCA.md`; `Q3O_COVERAGE.json`; `Q3O_PLACEMENT_VERIFICATION.json`; `Q3O_EXECUTION_PLAN.json`; `Q3O_AUDIO_TRANSFER_MANIFEST.csv`; `analysis/q3o/q3o_bandwidth_probe.json`; `logs/q3o/*` | `scripts/q3o_rocm_engine_v15.py`; `scripts/q3o_single_v15.py`; `scripts/q3o_bandwidth_probe.py` | V15:Q3O_CAPACITY_RCA.md; V15:Q3O_COVERAGE.json |
| V15-CREDIT-01, V15-LIC-01 | E00/E10 | `AUTHOR_REVIEW.md`; `D/RUNTIME_FINGERPRINT.json::pins`; local model cards (not in repo); D `patches/*` | `AUTHOR_REVIEW.md` §2–3; hash list in `PREREGISTRATION_V15.json::source_pins` | V15:AUTHOR_REVIEW.md; V14:RUNTIME_FINGERPRINT.json |
| V15-DEMO-01, V15-ENDORSE-01 | E00/E10 | `MISSION.md` §0; `AUTHOR_REVIEW.md`; v1.4 `README.md` | — | V15:BLOG_CLAIMS.md §1.9 |
| V15-GEN-06 | E09 | `PERFORMANCE_BREAKDOWN.md` §1; `RTF_FULL_384.csv` | `scripts/v15_rtf_recompute.py` | V15:PERFORMANCE_BREAKDOWN.md |

## 2. Frozen protocol and input hashes

| item | sha256 | path |
|---|---|---|
| PREREGISTRATION_V15.json | sha256 in MANIFEST_SHA256.txt (not copied here) | V15:PREREGISTRATION_V15.json |
| kernel_tolerance.json | c5624b49… | V14:environment/kernel_tolerance.json |
| vae_tolerance.json | 87a29db3… | V14:environment/vae_tolerance.json |
| wsb_slots_B_384.csv | aa360305… | V14:protocol/wsb_slots_B_384.csv |
| generation_runs_B.jsonl | 5d2bfb54… | V15:generation_runs_B.jsonl = V14:generation_runs_B.jsonl |
| asr_repeats_B.jsonl | 6464c6fb… | V15:asr_repeats_B.jsonl = V14:asr_repeats_B.jsonl |
| metric_results_B.jsonl | e1e5f3b3… | V15:metric_results_B.jsonl = V14:metric_results_B.jsonl |
| candidate_scores_B.csv | 70aa3788… | V15:candidate_scores_B.csv = V14:candidate_scores_B.csv |
| selected_192_B.csv | aa38276f… | V15:selected_192_B.csv = V14:selected_192_B.csv |
| INT8 delta | 20a95c25… | model pin (local file) |
| base model | 1d55c42c… | model pin (local file) |
| legacy VAE | b6d28362… | model pin (local file) |
| source patch bundle | b1db5abe… | D/patches (+H/patches 0001/0002; 0001 sha 7c7de790…, 0002 c22aa711…, 0003 479a184f…) |
| evaluator bundle | bd550b36… | H/D RUNTIME_FINGERPRINT |
| INT8 B0 kernel source | 07270eb5… | `analysis/f04/B0_snapshot/int8_h128.py.B0`; source tree |
| INT8 device code | 62b4d39c… | `INT8_ISA_VERIFICATION.json` |
| INT8 .so | 37dacb4b… | `INT8_ISA_VERIFICATION.json` |

The exact per-file SHA-256 for every public v1.5 file is in `MANIFEST_SHA256.txt`; the lead's publication manifest is authoritative if any snapshot file changes after this index (a new snapshot must be re-hashed). This index references the anchor SHAs `2e3b348` (v1.4) and `d09fc2a` (v1.3); interim remote-verified commit is `072621e1bbd0e9052c74d68fc9cdf415906d9da2`; the final v1.5 commit is set by the lead after F05/VAE/F10 updates.

## 3. Experiment order and deliverables (current state)

| experiment | scope | status at snapshot | key evidence files |
|---|---|---|---|
| E00 | Phase 0 snapshot, anchors, audit | done | `audit/PHASE0_SNAPSHOT.json`, `F01_ENVIRONMENT_HISTORY_AUDIT.md` |
| E01 | environment re-verification (8/8) | done — PASS | `evidence/v15_environment_verification.json` |
| E02 | INT8 numerics RCA / corrected reference / forced replay (F04) | done — gate FAIL | `NUMERICAL_QUALIFICATION.md`, `INT8_NUMERICS_RCA.md`, `FORCED_REPLAY_R_B.json` |
| E03 | VAE V0/V1 numerics + timing (F03) | in-flight at snapshot | `analysis/f03/`; deliverables `VAE_*` |
| E04 | HIP Graph replay hooks + DeepSelect (F02) | **PASS (hook-level) at 23:25Z**: 19 requests, AR 43,701/43,701, NAR 1,216/1,216, topk 51/51, 15/15 hook sites, 0 eager fallback | `HIP_GRAPH_VERIFICATION.json/.md`, `DEEPSELECT_VERIFICATION.md`, `GRAPH_REQUEST_RECONCILIATION.csv`, `GRAPH_REPLAY_EVENTS.jsonl` |
| E05 | cross-platform ASR RCA + reproducibility (F06) | done at attribution level; remediation not done | `ASR_DIFFERENCE_RCA.md`, `PER_REPRODUCIBILITY.md` |
| E06 | native ROCm vLLM PER (F05) | **PENDING**: vLLM 0.36.0 load; single-audio native transcription proven after kv cap 2.5e9; formal 1536 pending (0/1536) | `VLLM_ROCM_BUILD.md`, `VLLM_RUNTIME_VERIFICATION.json`, `NATIVE_PER_QUALIFICATION.json` |
| E07 | Q3O capacity path (F07) | BLOCKED: 0/384; load + disk store verified | `Q3O_CAPACITY_RCA.md`, `Q3O_COVERAGE.json` |
| E08 | WSB recompute + bootstrap (F08/F09) | done for 4/5 metrics; 1920/960 gates FAIL | `WSB_STATISTICS.json`, `INDEPENDENT_RECOMPUTE.json`, `WSB_FULL_RESULTS.md` |
| E09 | R/B performance attribution + RTF (F10) | **PARTIAL**: RTF done; 1024-budget group 10 pairs complete (ratio 1.186345; CI [1.184537, 1.188321]); 2048 0/5 + natural 0/8 missing; gate PENDING | `PERFORMANCE_BREAKDOWN.md`, `RTF_FULL_384.csv`, `PERFORMANCE_CI.json`, `PERFORMANCE_PAIRS.csv`, `PERFORMANCE_RAW.jsonl` |
| E10 | blog claims audit (F11) | this deliverable set | `BLOG_CLAIMS.md`, `BLOG_EN.md`, `BLOG_ZH.md`, `AUTHOR_REVIEW.md`, `FINAL_ACCEPTANCE.json` |
| E11 | publication + remote verification (F12) | **PASS (interim)** at `072621e1…`; re-verify final snapshot after F05/VAE/F10 updates | `MANIFEST_SHA256.txt`, `PUBLICATION_MANIFEST.json`, `REMOTE_VERIFICATION.json` |

## 4. Raw-data locations that are not in the public repo

The following are kept locally and referenced by hash only; they are **not** eligible for the public bundle:

- `state-v14/wsb/candidates/B/<slot>/` — per-candidate FLAC/WAV, latent, token arrays, result JSON; `state-v14/wsb/scores/B/audio/<slot>/audio.mp3` (ASR inputs). Restricted audio and lyrics.
- `state-v14` / `state-v15` ledgers, supervisor logs, lock files, GPU job logs; `runtime-rocm101/` (13 GB venv), `runtime-vllm101/` (22 GB venv), local model weights (~8.6 GB models + evaluator assets), Triton/MIOpen caches.
- `analysis/f02/state/instrumented/requests/*` WAVs and artifact `.npy` files (large); `analysis/f03/latents/*.npy` (large); `analysis/f05/probe_wavs/*.npy`; `analysis/f05/native_wavs_manifest.json` (manifest stays public).

Public manifests and per-file SHA-256 live in the publication files produced by the lead; excluded large files are recorded in `PUBLICATION_MANIFEST.json` with size and SHA-256, and the exact reproduction commands live in `REPRODUCE.md`.

## 5. Where to push back

If any number above disagrees with the raw data, the raw data wins. Please report the claim ID, the file and the SHA. This index is a review document, not an AMD or author endorsement.
