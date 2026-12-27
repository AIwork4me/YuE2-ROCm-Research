# REPRODUCE (v1.6 DRAFT) — paths, commands, data availability, costs

**Status: DRAFT — F04 (VAE) and F06 (native anomaly audit) are integrated 2026-12-27; F05/F07 not delivered.** This guide covers the completed v1.6 evidence (F01/F02/F03/F04/F06/F08/F10/F11 figures) and the inherited v1.5 native-PER baseline. It is not a final publication guide.

- **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL` · **Branch:** `validation/yue2-int8-v16-blog-final` · **Base:** `452b5c3ce5d098576ff98f460c84f54272be03f5`
- **F (evidence root):** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
- **E (v1.5 read-only baseline):** `.../execution-v1.5/rx7900xtx-final-qualification` · **D (v1.4 history):** `.../execution-v1.4/rx7900xtx-wsl2-int8-only`
- **State / queue:** `/home/rocm/yue2-int8-blog-1.4/state-v16/bin/v16q`; queue logs `state-v16/queue/logs/<job_id>.log`
- **Draft cut:** 2026-12-27 ~11:45Z. **Gate sources:** F04 verdicts from `V16_F04_VAE_REPORT.md` §0; F06 verdict from `V16_F06_NATIVE_REPORT.md` §0 / `F06_V16_VERDICT.json`; other gates from `F/MISSION_STATUS.json` (`as_of_utc 2026-12-27T05:41:36Z`, still pre-F04/F06).

```bash
Q=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1
F=$Q/execution-v1.6/rx7900xtx-blog-final
E=$Q/execution-v1.5/rx7900xtx-final-qualification
D=$Q/execution-v1.4/rx7900xtx-wsl2-int8-only
STATE=/home/rocm/yue2-int8-blog-1.4/state-v16
```

D/E are read-only history — do not write there. All new outputs belong under F. All GPU work must go through the v16q single-GPU queue.

## 0. What is publicly reproducible, and what is local-only

- **In the branch (after the lead freezes it):** `PREREGISTRATION_V16.json`, `MISSION.md`, all delivered v1.6 reports and summary JSON/CSV, recompute and analysis scripts, v1.6 patches, and all evidence required to recompute the numbers in the F01/F02/F03/F04/F06/F08/F10 reports and F11 figures.
- **Local only (hash-referenced, not committed):** per-candidate audio (FLAC/WAV/MP3), latent/token `.npy`, state logs, model weights, evaluator assets, Triton/MIOpen caches, and the two runtime trees. Do not publish lyrics, audio, transcripts, weights or tokens.
- **CPU-only:** F10 repairs/validator/tests, F08 recompute, F01 oracle math (R_oracle/reference validation) on the saved captures, F02 compare scripts, F04 summary/quality analysis (after captures exist), F06 frozen-input audit/findings/report (after sensitivity jobs), F11 figures.
- **GPU required:** B1/B2 build/load/dispatch, quant capture, forced replay, repeatability/diag captures, microbenchmarks, F04 VAE V0/V1 decode + quality evaluation, F06 E0 replay + sensitivity arms, and all pending F05/F07 measurements.

## 1. Fast CPU checks (no GPU)

### 1.1 F10 repair + independent validator + tests (pure Python 3.12)

```bash
cd $F
python3 scripts/v16_f10_repair_winner_changes.py
python3 scripts/v16_f10_rtf_recompute.py
python3 scripts/v16_independent_recompute.py
python3 tests/test_v16_f10_metrics.py -v
python3 scripts/v16_f10_build_summary.py
# or: bash scripts/v16_f10_run_all.sh   (idempotent; uses pre-repair backups)
```

Expected: `winner_changes.csv` repaired (189 wrong fallback cells: 96 c0 + 93 c1; 55 flips unchanged; 110 selected-slot identifiers), `RTF_FULL_384.csv` rebuilt (all-384 weighted RTF 0.938151952953704; selected_v15_native 0.9274021938873768; P50 0.904756406; P95 1.061446744; RTF<1 164/192), second independent validator **PASS 100 checks / 0 errors**, **27/27 tests PASS**. Reference outputs: `analysis/f10_v16/INDEPENDENT_RECOMPUTE_V16.json`, `analysis/f10_v16/RTF_COHORTS.json`, `analysis/f10_v16/winner_changes_repair_audit.json`, `analysis/f10_v16/test_v16_f10_metrics.log`.

Inputs (hashes in `V16_F10_REPORT.md` §1): `candidate_scores_B.csv` 58b7a00c…, `v14_fallback_inherited/candidate_scores_B.csv` 70aa3788…, `selected_192_B.csv` 4a45a029…, `asr_repeats_native_B.jsonl` 51c00f91…, `v14_fallback_inherited/asr_repeats_B.jsonl` 6464c6fb…, `metric_results_B.jsonl` f466504b…, `generation_runs_B.jsonl` 5d2bfb54…. After repair: `winner_changes.csv` 8682739d…, `RTF_FULL_384.csv` 66f6e386….

### 1.2 F08 graph recompute (CPU)

```bash
cd $F
python3 analysis/f08_v16/f08_recompute.py     # -> analysis/f08_v16/GRAPH_RECOMPUTE_V16.json
```

Expected: warmup-excluded 18 requests / 42,547 AR / 1,152 NAR; all-events 19 / 43,701 / 1,216; topk 51/51; per-request reconciliation 19/19; 0 mismatch. Input `GRAPH_REPLAY_EVENTS.jsonl` sha256 fd94fa63… (45,284 lines), `GRAPH_REQUEST_RECONCILIATION.csv` sha256 d1cc04a3….

### 1.3 F01 oracle checks (CPU; saved captures)

```bash
cd $F/analysis/f01_ref_v16
python3 selftest_oracle.py
python3 semantics_audit.py
python3 validate_capture_2310.py
python3 run_matrix.py
python3 compare_b0_b1_oracle.py
```

Inputs: `E/analysis/f04/captured_x_u16.npy` (sha256 34a0cf8f…; 2,310 calls, 6,164,480 codes), `E/analysis/f04/per_activation2.jsonl` (d3a51197…), `E/analysis/f04/block_level.npz` (407d104b…), `analysis/f01_ref_v16/results/b0_b1_quant_2310.npz` (7a77d1a9…), `matrix_reference_outputs.npz` (7303b6ef…), and extended `extended_captured_*.npz` (4 files, ~49.3 MB). Expected: selftest/semantics PASS; R_oracle-vs-exact 25 code diffs on 2310 capture, 143 on extended; synthetic matrix 2; R_oracle is CPU-only and never calls a HIP kernel. Correctness of the oracle is evidenced in `V16_F01_REFERENCE_REPORT.md` §3/§5; `ORACLE_API.md` is the entry point.

### 1.4 F02 primary comparison recompute (CPU; saved logits)

```bash
cd $F/analysis/f02_v16
python3 compare_v16.py ...   # see args in report / compare_*.json provenance; outputs compare_R_B0.*, compare_R_B1.*, compare_B0_B1.*
```

Expected strict canonical `np.argmax`: R_exact vs B0 top1 **0.9774244833** (213/9,435), first strict mismatch **728**, relL2 max **0.059733**; R_exact vs B1 top1 1.0, relative L2 max 0.0. Tie audit: `analysis/f02_v16/top1_tie_audit.json` sha256 a7bb8d03…; per-step CSVs `compare_*.csv`; independent trajectory data `indep/<slot>/compare_R_B1.*`; repeat `repeat/compare_*`; diag `diag_step27/**`.

### 1.5 F11 figures and chart data (CPU; needs numpy + matplotlib)

```bash
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
cd $F
python3 analysis/f11_v16/figures/plot_f11_foundational.py
python3 analysis/f11_v16/figures/plot_f11_mechanistic.py
```

Expect fig01–fig08 and fig12 (PNG 300 dpi + SVG + chart_data CSV + manifest); source READMEs: `analysis/f11_v16/chart_data/README_DATA_SOURCES.md`, `README_MECHANISTIC_DATA.md`; manifest `analysis/f11_v16/figures/FIGURES_MANIFEST.json`. **fig09–fig11 are not delivered at draft cut** — do not claim 12/12.

### 1.6 F04 — VAE summary / identity / quality checks (CPU; after artifacts exist)

```bash
cd $F
python3 scripts/v16_vae_check_identity.py     # -> V1_IDENTITY_CHECK.json (pass true; 48/48 formal)
python3 scripts/v16_vae_analyze.py             # numerics / boundary / repeatability / timing
python3 scripts/v16_vae_quality_analyze.py     # -> V16_F04_QUALITY_ANALYSIS.json
python3 scripts/v16_vae_summarize.py           # -> V16_F04_SUMMARY.json
```

See `V16_F04_VAE_REPORT.md` §9 for the script list and generator args. Inputs: `latents_manifest.jsonl` sha `a46a1003…` (51 inputs), `selected_prompts_24.csv` sha `ca85c8ee…`, `reference_v1_arms.json`, `reference_v15_supp_v0_fallback.json`; hashes for all 13 files: `analysis/f04_vae_v16/F04_SHA256SUMS.txt` (report `8d588ccf…`, summary `a1905972…`, numerics `099ed7d2…`, repeatability `26a887ae…`, timing summary `5b648bb6…`, boundary `b8f5b37b…`, identity `efa7e73e…`, quality `a1fd5cea…`). Expected: 51/51 numeric PASS; boundary all PASS; V1 identity 48/48; PCM24 0/51; V0 two-process 17/51; native 1/24 flip; fallback 6/24; 14.60×; `VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`.

### 1.7 F06 — native anomaly audit (CPU, frozen inputs)

```bash
cd $F
METRICS_PY=/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/metrics/bin/python
$METRICS_PY scripts/v16_native_audit.py       # frozen-input / anomaly enumeration audits
$METRICS_PY scripts/v16_native_findings.py    # findings / verdict inputs
$METRICS_PY scripts/v16_native_report.py      # V16_F06_NATIVE_REPORT.md
```

See `V16_F06_NATIVE_REPORT.md` §9. Artifacts: `analysis/f06_v16/anomaly_enumeration.json`, `FROZEN_INPUT_AUDIT.json`, `FROZEN_PREPROCESS_RECHECK.json`, `ROOT_CAUSE_MATRIX.csv`, `F06_V16_SENSITIVITY_SUMMARY.csv`, `F06_V16_FINDINGS.json`, `F06_V16_VERDICT.json`; inputs `asr_repeats_native_B.jsonl` sha 51c00f91… etc (report §1). Expected: 12 anomaly slots (8 truncated + 4 empty), 384/384 input audit PASS, E0 48/48 fields equal, 48/48, exact=true; verdict `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`.

## 2. Environment (GPU)

```bash
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
# identity snapshot: F/HARDWARE_SNAPSHOT.json and F/ENVIRONMENT_LOCK.json
```

- ROCm 10.1.0 / HIP 7.16.26385 / torch 2.14.0+rocm10.1.0 / Triton 3.8.0+git669b31ac.rocm10.1.0 / Python 3.12.3; native vLLM 0.36.0+rocm101 (Python 3.14) in `runtime-vllm101`.
- `ENVIRONMENT_IDENTITY` is provisional PASS based on the inherited v1.5 8/8 recheck plus the v1.6 snapshot/lock. `ENVIRONMENT_LOCK.json` explicitly says it is **not a fresh v1.6 8/8 recheck**; do not claim one.
- Every GPU experiment must be submitted through `/home/rocm/yue2-int8-blog-1.4/state-v16/bin/v16q` (single-GPU queue). Never run a GPU command directly on the shared host.
- Do not use `/opt/rocm` 7.2.4 or old venvs; do not create `/dev/kfd`.

## 3. GPU reproduction entry points for completed v1.6 evidence

All jobs were submitted with `v16q submit --id <id> --priority <n> --script <job.sh> --timeout <s>`; inspect the done JSON and evaluate the science, never treat exit 0 as PASS. Job IDs / logs are in `state-v16/queue/logs/`.

### 3.1 F01 — B1 build / quant / matrix / GEMV / replay

```bash
# F01 scripts under analysis/f01_v16/ (build_b1.py, b1_quant_verify.py, b1_synthetic_matrix_verify.py, b1_gemv_verify.py, verify_b1_isa.py, forced replay worker f01_forced_replay_worker_b1_v16.py)
v16q submit --id f01_build_b1_r2       --priority 1000 --script $F/analysis/f01_v16/job_build_b1.sh --timeout 900
v16q submit --id f01_b1_quant_verify_r2 --priority 1000 --script $F/analysis/f01_v16/job_b1_quant_verify.sh --timeout 900
v16q submit --id f01_b1_matrix_r2       --priority 1000 --script $F/analysis/f01_v16/job_b1_matrix.sh --timeout 900
v16q submit --id f01_b1_gemv_r2         --priority 1000 --script $F/analysis/f01_v16/job_b1_gemv.sh --timeout 900
v16q submit --id f01_b1_replay_primary  --priority 1000 --script $F/analysis/f01_v16/job_b1_replay_primary.sh --timeout 3600
# extended capture and direct oracle capture jobs: analysis/f01_ref_v16/job_extended_capture.sh, job_b1_oracle_capture.sh
```

Expected artifacts: `analysis/f01_v16/B1_QUANT_VERIFY.json`, `B1_SYNTHETIC_MATRIX_VERIFY.json`, `B1_GEMV_VERIFY.json`, `B1_ISA_VERIFICATION.json`, `B1_BUILD_MANIFEST.json`, `F01_B1_SUMMARY.json`, `forced_replay/B1_audit/worker_result.json`; `analysis/f01_ref_v16/results/` (oracle reference, extended capture arrays, immediate GEMV effects). Expected counters: quant blocks 24,000,096, quant launches 1,028,306, GEMV blocks 317,586,176, GEMV launches 1,556,610. The earlier `*_r1` attempts failed and were re-run (`r2`); logs show them — do not hide them.

### 3.2 F02 — diag step 27, repeats, independent trajectories, interventions

Jobs (from F02 report run notes, priority 950): `f02_diag_step27_capture`, `f02_repeat_R`, `f02_repeat_B0`, `f02_repeat_B1`, `f02_indep_B_p185_c1_R`, `f02_indep_B_p185_c1_B1`, `f02_indep_B_p042_c0_R`, `f02_indep_B_p042_c0_B1`, `f02_indep_B_p090_c0_R`, `f02_indep_B_p090_c0_B1`, `f02_diag_728_capture`, `f02_diag_intervention`, `f02_diag_intervention_full`.

Artifacts: `analysis/f02_v16/diag_step27/` (out_R/B0/B1 caps, quant, trigger detail, tie audit), `repeat/` (repeat summary, logits sha), `indep/<slot>/` (compare files, logits sha). The two intervention jobs exited 1 after successful injection (post-run chunk-slice bug) — intact logits + `result_recovered.json` are the evidence; the fixed path was not rerun.

### 3.3 F03 — B2 build/validation/replay/microbench

```bash
v16q submit --id f03_b2_build --priority 1000 --script $F/analysis/f03_v16/job_build_b2.sh --timeout 600
v16q submit --id f03_b2_validation --priority 1000 --script $F/analysis/f03_v16/job_b2_validation.sh --timeout 900
v16q submit --id f03_b2_replay_primary --priority 1000 --script $F/analysis/f03_v16/job_b2_replay_primary.sh --timeout 900
v16q submit --id f03_b2_microbench_interleaved --priority 1000 --script $F/analysis/f03_v16/job_b2_microbench_interleaved.sh --timeout 300
# CPU compare: bash analysis/f03_v16/job_b2_compare_replay.sh
```

Artifacts: `analysis/f03_v16/B2_QUANT_VERIFY.json`, `B2_SYNTHETIC_MATRIX_VERIFY.json`, `B2_MICROBENCH_INTERLEAVED.json`, `B2_REPLAY_VS_REXACT.json`, `B2_DECISION_INPUT.json`, `forced_replay/B2_audit/`. Expected: R_oracle-vs-B2 0; R_exact-vs-B2 25 codes / scale 0.005319 / dequant 7.685e-4; replay top1 0.973079, relL2 max 0.061319. **B2 is NOT ADOPTED.**

### 3.4 F08 — graph recompute only (no new GPU job at draft cut)

The F08 numbers are a v1.6 CPU re-tally of the inherited v1.5 instrumented-worker evidence (hook digest c090b684…). No new v1.6 instrumented worker was run because no production path changed. If a production change is adopted, rerun the production regression. `python3 analysis/f08_v16/f08_recompute.py` → `GRAPH_RECOMPUTE_V16.json`; report `V16_F08_GRAPH_REPORT.md`.

### 3.5 F10 — no GPU

See §1.1. `scripts/v16_f10_run_all.sh` is the single driver. Repairs are reproducible from the pre-repair backups in `analysis/f10_v16/`.

### 3.6 F04 — VAE V0/V1 pairing, quality and timing (GPU; heavy)

Job ids from the F04 report (queue logs `state-v16/queue/logs/<id>.log`): `f04_probe_v0_cache` (pre-prereg probe), `f04_vae_v1_pair` (start1; interrupted after start1 during disk-full, start2 retried), `f04_vae_v0_s1` (40 new + boundary3; reps 5 under addendum1), `f04_vae_v0_s2` (repeat subset), `f04_vae_v1_s2_retry` (508 s, exit 0), `f04_vae_fallback_per` (hit 3600 s timeout at 24/48, `f04_vae_fallback_per_r2` resumed, timeout 7200), `f04_vae_native_per` (exit_code=1 only from the trailing `tail | cut` wrapper under pipefail; all 3 phases rc=0, 192 rows complete, 0 missing), `f04_vae_metrics_v0`.

Artifacts: `analysis/f04_vae_v16/runs/` (V0/V1 start1/start2 worker results, npy/flac, cache state), `quality/` (fallback_v0_per, native_v0_per_repeats, metrics_v0), `VAE_NUMERICS_V16.json`, `VAE_REPEATABILITY_V16.json`, `VAE_TIMING_SUMMARY_V16.json`, `VAE_TIMING_RAW_V16.csv`, `VAE_BOUNDARY_TESTS_V16.json`, `V1_IDENTITY_CHECK.json`, `V16_F04_QUALITY_ANALYSIS.json`, `V16_F04_SUMMARY.json`. Expected: 24 prompts / 48 real latents / 96 arms; 51/51 thresholds PASS; PCM24 0/51; native 1/24 flip (prompt 12); fallback 6/24; V0 two-process 17/51; V1 51/51; 14.60×; gates in report §0. Incidents/deviation are listed in report §8 and must be carried in conclusions.

### 3.7 F06 — native truncation/empty audit and sensitivity (GPU)

Job ids from the F06 report: `f06_v16_repro_frozen` (E0; 48 calls, 879.4 s), `f06_v16_cap` (S1+S1B; 16 calls, 1,203.1 s), `f06_v16_stop` (S4; 8 calls), `f06_v16_seg` (S2+S3; 277 calls), `f06_v16_emptylang` (S5; 4 calls). Priority note: after E0 the remaining jobs were queued at 650 behind 23 higher-priority jobs; the lead authorised cap at 950 and reverted the other three to 650; no running job interrupted (report §8).

Artifacts: `analysis/f06_v16/REPRODUCTION_FROZEN.json`, `SENSITIVITY_CAP8192.json`, `SENSITIVITY_CAP_CONTEXTFILL.json`, `SENSITIVITY_SEGMENTATION.json`, `SENSITIVITY_REPETITION_STOP.json`, `SENSITIVITY_EMPTY_FORCE_LANGUAGE.json`, `F06_V16_FINDINGS.json`, `F06_V16_VERDICT.json`, `anomaly_enumeration.json`. Expected: 8 loops + 4 empties; E0 48/48 equal; cap 8/8 length; sensitivity micro as report §5; verdict `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`; no rerun performed.

## 4. Pending F05/F07 — no reproduction commands yet

- F05 (ASR) and F07 (R/B ablation) reports and their final analysis scripts are not delivered. Do not infer commands or numbers. Fill `[[PENDING-F0x: ...]]` after their reports land (see `v16_pending_inputs.md`).
- Interim files in `analysis/f05_v16/`, `analysis/f07_v16/` are not reported evidence and must not be cited. F04 (§1.6, §3.6) and F06 (§1.7, §3.7) are delivered and reported; their artifacts may be cited.

## 5. Costs and resource notes (completed evidence)

- F01: `f01_oracle_b1_quant` ~2.6 s; `f01_oracle_extended_capture` 31.594 s wall (timeout 3600). F02 repeat runs (full 9,435 steps): R 292 s, B0 217 s, B1 221 s.
- F02: diag capture 66 s; independent trajectory runs per report notes: B_p185_c1 R 111 s, B_p042_c0 R 418 s, B_p090_c0 R 437 s (B1 arms see logs); 728 capture 73 s; intervention runs exit 1 (recovered offline).
- F03: B2 build 27.4 s clean / 21.7 s audit; validation 19.6 s; primary replay 215.5 s; microbench short.
- F04: 51-input V0/V1 decode (48 real + boundary3), 48 V0 arms newly evaluated by both evaluators (4 ASR repeats each) + 3 metrics; V0 start1 reps 1→5 addendum cost +94 min (report §8). Measured timing: V0 median sum 1644.7 s vs V1 112.6 s; V0 cold sum 3529.3 s vs V1 156.2 s.
- F06: E0 48 calls / 879.4 s; S1+S1B 16 calls / 1,203.1 s; S2+S3 277 calls; S4 8; S5 4. Conditional full 384×4 estimates (not run): seg30 2.36 h, seg60 1.60 h, force-language 0.87 h, repetition stop 1.05 h, cap8192 1.51 h. F05/F07 costs are pending and must be taken from their reports (do not estimate).
- RAM/WDDM: v1.5 baseline shows `peak_memory_mb` (torch max reserved) median 23,919, P95 25,686, max 26,406 MiB; 157/384 exceed 24,576 MiB. WDDM shared spill in sampled v1.4 pair reaches 5.88 GiB; this is not dedicated VRAM. No new v1.6 memory claim is made.

## 6. Data availability and privacy

- Do not publish raw transcripts, lyrics, audio, weights, tokens, or secrets. Store transcript hash/length and counts; the per-candidate quality values are aggregate numbers only.
- Public package: reports, summary JSON/CSV, scripts, manifests and sha256 lists. Local-only data is referenced by hash/size, not redistributed.
- `F/MANIFEST_SHA256.txt` and `F/PUBLICATION_MANIFEST.json` are inherited v1.5-path manifests and do not cover the new v1.6 files; F12 must rebuild them. Do not claim a remote-verified v1.6 commit — `REMOTE_VERIFIED` is PENDING.

## 7. Known gotchas from the completed work

1. `F/FINAL_ACCEPTANCE.json` is v1.5; use `MISSION_STATUS.json` provisional only and state so. It is still the 05:41:36Z pre-F04/F06 snapshot: use F04 report §0 for the four VAE gate verdicts and the F06 verdict for `NATIVE_PER_ANOMALY_AUDIT`. There is no v1.6 FINAL_ACCEPTANCE yet.
2. v1.6 gate names differ from v1.5; do not mix `INT8_NUMERICS_PASS` with `INT8_ACTIVATION_NUMERICS`.
3. `INT8_FORCED_REPLAY=PASS_WITH_SCOPE` is only R_exact-vs-B1. B0 vs R_exact remains FAIL (0.977424 / 0.059733).
4. Strict top1 uses canonical `np.argmax` (first index). 0.961738 / step 210 is the legacy `top_rows` value — do not quote it as the gate number.
5. Graph “19 / 43,701 / 1,216” includes one warmup; headline is 18 / 42,547 / 1,152. Hook-level only, not rocprof/hardware counters.
6. F10 `selected_v16_final` equals v15-native (derived); cohort RTF change is not a speed gain. Do not use the old `selected` column or old fallback PER cells.
7. VAE wording: decode 3.54% audio, 3.77% client wall; decode+write 3.84% client wall. v1.6 F04 timing is **14.60×** (48 real latents); v1.5 14.83× is an 11-input historical value; neither is an independent decoder or whole-song acceleration.
8. `ENVIRONMENT_IDENTITY=PASS` is provisional/inherited; `ENVIRONMENT_LOCK` says no fresh v1.6 8/8 check.
9. v1.5 `V15-NUM-07` (B1 never ran), old residual wording, old tie values, old WSB docs and old VAE 11-input 14.83× are superseded; see `v16_blog_claims_draft.md` §4.
10. F04: numeric thresholds PASS 51/51 but **PCM24 0/51**; `VAE_WINNER_STABILITY=NOT_CLEAN` (native 1/24 flip prompt 12; fallback 6/24); **`VAE_NUMERICAL_QUALIFICATION=NOT_CLEAN`**; V0 two-process only 17/51 (34/51 single-process); never write a clean VAE PASS/lossless. `MISSION_STATUS.json` is still the pre-F04 snapshot — use F04 report §0 verdicts.
12. F06: use exact verdict **`F06_V16_COMPLETE_NO_EVALUATOR_DEFECT`** (not a generic PASS); `evaluator_engineering_defect_found=false`; `formal_results_rerun_required=false`; 8 loops + 4 empties retained; no rerun; sensitivity arms exploratory only (cap8192 worse; seg30/force-language/repetition-stop are new evaluator designs, not adopted).
11. Manifests and remote verification are pending; no final commit SHA is claimed.

## 8. Reviewer-facing minimum checklist before final F11/F12

- [ ] F05/F07 reports delivered, placeholders filled from reports only, all claims audited; F04/F06 integrated and their gate verdicts propagated to MISSION_STATUS/FINAL_ACCEPTANCE.
- [ ] v1.6 FINAL_ACCEPTANCE (23 gates) + 6 judgements written; top-level v1.5 docs replaced (via lead).
- [ ] Figures 9–11 delivered; 12/12 figure manifest and chart data complete.
- [ ] Manifest rebuild and clean-clone remote verification done; commit SHA quoted.
- [ ] Recheck `ENVIRONMENT_IDENTITY` basis and status-text staleness (see `v16_pending_inputs.md` §7).
- [ ] Confirm no production change was adopted (B0 kept); otherwise F08 and RTF cohorts re-run/re-derived.

*This is an F11 reproduction draft (F04+F06 integrated); the v1.5 REPRODUCE.md remains the baseline-style template until final F11 replaces it.*
