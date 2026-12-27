# REPRODUCE (v1.6 DRAFT) — paths, commands, data availability, costs

**Status: DRAFT — F04–F07 not delivered.** This guide covers only the completed v1.6 evidence (F01/F02/F03/F08/F10/F11 figures) and the inherited v1.5 native-PER baseline. It is not a final publication guide.

- **Campaign:** `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL` · **Branch:** `validation/yue2-int8-v16-blog-final` · **Base:** `452b5c3ce5d098576ff98f460c84f54272be03f5`
- **F (evidence root):** `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
- **E (v1.5 read-only baseline):** `.../execution-v1.5/rx7900xtx-final-qualification` · **D (v1.4 history):** `.../execution-v1.4/rx7900xtx-wsl2-int8-only`
- **State / queue:** `/home/rocm/yue2-int8-blog-1.4/state-v16/bin/v16q`; queue logs `state-v16/queue/logs/<job_id>.log`
- **Draft cut:** 2026-12-27 ~06:30Z. **Provisional gate source:** `F/MISSION_STATUS.json` (`as_of_utc 2026-12-27T05:41:36Z`).

```bash
Q=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1
F=$Q/execution-v1.6/rx7900xtx-blog-final
E=$Q/execution-v1.5/rx7900xtx-final-qualification
D=$Q/execution-v1.4/rx7900xtx-wsl2-int8-only
STATE=/home/rocm/yue2-int8-blog-1.4/state-v16
```

D/E are read-only history — do not write there. All new outputs belong under F. All GPU work must go through the v16q single-GPU queue.

## 0. What is publicly reproducible, and what is local-only

- **In the branch (after the lead freezes it):** `PREREGISTRATION_V16.json`, `MISSION.md`, all delivered v1.6 reports and summary JSON/CSV, recompute and analysis scripts, v1.6 patches, and all evidence required to recompute the numbers in the F01/F02/F03/F08/F10 reports and F11 figures.
- **Local only (hash-referenced, not committed):** per-candidate audio (FLAC/WAV/MP3), latent/token `.npy`, state logs, model weights, evaluator assets, Triton/MIOpen caches, and the two runtime trees. Do not publish lyrics, audio, transcripts, weights or tokens.
- **CPU-only:** F10 repairs/validator/tests, F08 recompute, F01 oracle math (R_oracle/reference validation) on the saved captures, F02 compare scripts, F11 figures.
- **GPU required:** B1/B2 build/load/dispatch, quant capture, forced replay, repeatability/diag captures, microbenchmarks, and all pending F04–F07 measurements.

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

## 4. Pending F04–F07 — no reproduction commands yet

- F04 (VAE), F05 (ASR), F06 (native anomaly), F07 (R/B ablation) reports and their final analysis scripts are not delivered. Do not infer commands or numbers. Fill `[[PENDING-F0x: ...]]` after their reports land (see `v16_pending_inputs.md`).
- A few interim files exist in `analysis/f04_vae_v16/`, `analysis/f05_v16/`, `analysis/f06_v16/`, `analysis/f07_v16/`; they are not reported evidence and must not be cited.

## 5. Costs and resource notes (completed evidence)

- F01: `f01_oracle_b1_quant` ~2.6 s; `f01_oracle_extended_capture` 31.594 s wall (timeout 3600). F02 repeat runs (full 9,435 steps): R 292 s, B0 217 s, B1 221 s.
- F02: diag capture 66 s; independent trajectory runs per report notes: B_p185_c1 R 111 s, B_p042_c0 R 418 s, B_p090_c0 R 437 s (B1 arms see logs); 728 capture 73 s; intervention runs exit 1 (recovered offline).
- F03: B2 build 27.4 s clean / 21.7 s audit; validation 19.6 s; primary replay 215.5 s; microbench short.
- F04–F07 costs are pending and must be taken from their reports (do not estimate).
- RAM/WDDM: v1.5 baseline shows `peak_memory_mb` (torch max reserved) median 23,919, P95 25,686, max 26,406 MiB; 157/384 exceed 24,576 MiB. WDDM shared spill in sampled v1.4 pair reaches 5.88 GiB; this is not dedicated VRAM. No new v1.6 memory claim is made.

## 6. Data availability and privacy

- Do not publish raw transcripts, lyrics, audio, weights, tokens, or secrets. Store transcript hash/length and counts; the per-candidate quality values are aggregate numbers only.
- Public package: reports, summary JSON/CSV, scripts, manifests and sha256 lists. Local-only data is referenced by hash/size, not redistributed.
- `F/MANIFEST_SHA256.txt` and `F/PUBLICATION_MANIFEST.json` are inherited v1.5-path manifests and do not cover the new v1.6 files; F12 must rebuild them. Do not claim a remote-verified v1.6 commit — `REMOTE_VERIFIED` is PENDING.

## 7. Known gotchas from the completed work

1. `F/FINAL_ACCEPTANCE.json` is v1.5; use `MISSION_STATUS.json` provisional only and state so. There is no v1.6 FINAL_ACCEPTANCE yet.
2. v1.6 gate names differ from v1.5; do not mix `INT8_NUMERICS_PASS` with `INT8_ACTIVATION_NUMERICS`.
3. `INT8_FORCED_REPLAY=PASS_WITH_SCOPE` is only R_exact-vs-B1. B0 vs R_exact remains FAIL (0.977424 / 0.059733).
4. Strict top1 uses canonical `np.argmax` (first index). 0.961738 / step 210 is the legacy `top_rows` value — do not quote it as the gate number.
5. Graph “19 / 43,701 / 1,216” includes one warmup; headline is 18 / 42,547 / 1,152. Hook-level only, not rocprof/hardware counters.
6. F10 `selected_v16_final` equals v15-native (derived); cohort RTF change is not a speed gain. Do not use the old `selected` column or old fallback PER cells.
7. VAE denominator wording (C1): decode 3.54% audio, 3.77% client wall; decode+write 3.84% client wall. 14.83× is not an independent decoder or whole-song acceleration.
8. `ENVIRONMENT_IDENTITY=PASS` is provisional/inherited; `ENVIRONMENT_LOCK` says no fresh v1.6 8/8 check.
9. v1.5 `V15-NUM-07` (B1 never ran), old residual wording, old tie values and old WSB docs are superseded; see `v16_blog_claims_draft.md` §4.
10. Manifests and remote verification are pending; no final commit SHA is claimed.

## 8. Reviewer-facing minimum checklist before final F11/F12

- [ ] F04–F07 reports delivered, placeholders filled from reports only, all claims audited.
- [ ] v1.6 FINAL_ACCEPTANCE (23 gates) + 6 judgements written; top-level v1.5 docs replaced (via lead).
- [ ] Figures 9–11 delivered; 12/12 figure manifest and chart data complete.
- [ ] Manifest rebuild and clean-clone remote verification done; commit SHA quoted.
- [ ] Recheck `ENVIRONMENT_IDENTITY` basis and status-text staleness (see `v16_pending_inputs.md` §7).
- [ ] Confirm no production change was adopted (B0 kept); otherwise F08 and RTF cohorts re-run/re-derived.

*This is an F11 reproduction draft; the v1.5 REPRODUCE.md remains the baseline-style template until final F11 replaces it.*
