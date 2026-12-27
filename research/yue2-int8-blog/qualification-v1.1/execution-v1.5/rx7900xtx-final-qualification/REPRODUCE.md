# REPRODUCE — v1.5 evidence: paths, commands, data availability, costs

**Campaign:** `YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION` · **Snapshot:** 2026-12-27T03:00Z (F03 VAE supplementary executed: VAE_NUMERICS_PASS=FAIL; Q3O cancelled by user; F10 complete; native-PER switch; F02/F05/F12 retained).

This is a reviewer-facing reproduction guide. All commands are for WSL2 Ubuntu 24.04 on the RX 7900 XTX host. Paths use:

```bash
Q=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1
E=$Q/execution-v1.5/rx7900xtx-final-qualification
D=$Q/execution-v1.4/rx7900xtx-wsl2-int8-only
H=$Q/execution-v1.3/rocm101-int8-only
STATE=/home/rocm/yue2-int8-blog-1.4/state-v15
```

`D` and `H` are read-only history — do not write there. All new outputs go under `E`.

## 0. What is publicly reproducible, and what is local-only

**In the repository (once the lead publishes the branch):** PREREGISTRATION_V15, MISSION, all reports, all summary JSON/CSV ledgers, recompute and analysis scripts, patches, the environment verification JSON, the numeric and ASR audit tables, and the v1.5 code paths needed to recompute every table in `WSB_FULL_RESULTS.md`.

**Local only (not committed; referenced by SHA-256):** per-candidate audio (FLAC/WAV/MP3), latent/token `.npy`, state-v14/state-v15 logs and supervisor ledgers, model weights, evaluator assets, Triton/MIOpen caches, and the two runtime trees (`runtime-rocm101` 13 GB; `runtime-vllm101` 22 GB). Their hashes and sizes are recorded in `PUBLICATION_MANIFEST.json` by the lead; they are reproducible from the public model/dataset pins but not re-distributed here (restricted lyrics/audio and giant caches).

**Hardware needed for recompute-only checks:** CPU only (the independent recompute, RTF recompute and manifest check are CPU). Environment re-verification, numeric and graph probes need the actual RX 7900 XTX; no other GPU configuration was qualified.

## 1. Fast CPU verification (no GPU needed)

```bash
cd $E
# 1) manifest (lead builds MANIFEST_SHA256.txt at publication; run from repo root)
cd /home/rocm/yue2-int8-blog-1.4/repo
sha256sum -c "$E/MANIFEST_SHA256.txt" | tail -3
cd $E

# 2) independent CPU recompute from the FINAL NATIVE-vLLM ledgers at E root
#    (needs numpy; use runtime-rocm101 venv python if system python lacks numpy)
/home/rocm/yue2-int8-blog-1.4/runtime-rocm101/venv/bin/python3 scripts/v15_independent_recompute.py \
  --root "$E" --outdir "$E/analysis/f11/recompute_check" \
  --languages "$D/protocol/targets_languages.json" --slots "$D/protocol/wsb_slots_B_384.csv" \
  --boot 20000 --seed 74074 --tag v15 --allow-partial
  # -> check the copy, compare with root INDEPENDENT_RECOMPUTE.json / WSB_STATISTICS.json / WSB_BOOTSTRAP_CI.csv
  # expected: verdict PASS_4_OF_5_NO_Q3O, n_errors 0, metric_rows 1536, PER rows 384,
  #           asr_backends ["native-vllm-rocm101-0.36.0"]
# fallback reference only: use --root "$E/v14_fallback_inherited" (same expected verdict; PER 384)

# 3) RTF recompute from raw generation rows
python3 scripts/v15_rtf_recompute.py --d-dir "$D" \
  --out "$E/RTF_FULL_384.csv" --out-stats "$E/analysis/f10/rtf_stats.json"
# expected: weighted RTF 0.93815195; P50 0.910882; P95 1.106166; RTF<1 308/384
```

The root `INDEPENDENT_RECOMPUTE.json` was produced by the lead on the fixed native dataset at 00:57:46Z: verdict PASS_4_OF_5_NO_Q3O, n_errors 0, counts 384 / 1536 / 1536 / 192 / 0, `asr_backends` = `native-vllm-rocm101-0.36.0`. An intermediate root `metric_results_B.jsonl` briefly had 4 copies of each PER row (2688 rows; recompute FAIL, 1153 duplicate errors); it was fixed to 1536 rows (384 PER), sha256 `f466504b…` == `native_v15/metric_results_B.jsonl`. If your recompute shows metric_rows=2688, you have a pre-fix copy. My clean rerun is `analysis/f11/native_recompute_clean/`; its WSB_STATISTICS.json and WSB_BOOTSTRAP_CI.csv are byte-identical to root.

## 2. Environment: activate and re-verify (GPU)

```bash
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
source "$D/env_v14.sh"        # frozen v1.4 env (capacity gate etc.)
cd $E
scripts/v15_gpu_run.sh envverify \
  python3 "$D/scripts/verify_rocm101_runtime_v14.py" --out "$E/evidence/v15_environment_verification.json"
```

- Expected: `"result": "PASS"` with 8/8 checks (`identity`, library provenance, matmul, fresh hipcc, HIP graph, Triton, MIOpen, native flash with non-null `seqused_k`).
- Do not use `/opt/rocm` 7.2.4 or old venvs; do not create or fake `/dev/kfd` (WSL exposes `/dev/dxg` + DXCore only).
- `scripts/v15_gpu_run.sh` is the shared exclusive `flock` on `$STATE/gpu.lock` (2 h wait, logs acquire/release to `$STATE/gpu_jobs.jsonl`). On a shared host, do not start a GPU probe without it.
- To rebuild the isolated runtime from scratch: follow `D/QUICKSTART_WSL2.md` / `D/INSTALLATION_GUIDE.md`-style steps (in D: `env_v14.sh`; in H: `INSTALLATION_GUIDE.md`, `environment_rebuild.md`, `install_rocm101.sh`). It is ROCm 10.1.0 / HIP 7.16.26385 / torch 2.14.0+rocm10.1.0 / Triton 3.8.0+git669b31ac / Python 3.12.3 / transformers 5.17.0. The WSL-specific fix: `runtime-rocm101/sdk_links` SONAME links and first `LD_LIBRARY_PATH` (unversioned `librocdxg.so` otherwise falls back to `/opt/rocm/lib` 7.2.4).

## 3. Each evidence family — entry point, inputs, expected outputs

| family | entry point | inputs | outputs |
|---|---|---|---|
| F02 HIP graph replay hooks | `analysis/f02/f02_graph_runner.py`, then `analysis/f02/f02_analyze.py`; launcher `v15ops/graph_f02_matrix.sh` | instrumented server, 6-shape matrix + ≥8 consecutive | `analysis/f02/raw/graph_replay_events_instrumented.jsonl`; `HIP_GRAPH_VERIFICATION.json/.md`; `GRAPH_REPLAY_EVENTS.jsonl`; `GRAPH_REQUEST_RECONCILIATION.csv`; `DEEPSELECT_VERIFICATION.md` |
| F03 VAE V0/V1 | `scripts/v15_vae_worker.py`, `scripts/v15_vae_run_one.sh`, `scripts/v15_analyze_vae.py` | 11 latents in `analysis/f03/latents/` (boundary 1023/1024/1025 + 8 real) | `VAE_NUMERICS.json`, `VAE_QUALIFICATION.md`, `VAE_TIMING_RAW.csv`, `VAE_PCM24_COMPARISON.csv`, `VAE_BOUNDARY_TESTS.json` |
| F04 INT8 numerics | `analysis/f04/f04_isolated_corrected_verify.py`, `f04_extended_verify.py`, `f04_replay_compare.py`, `f04_build_before_after.py` | captured activations (`analysis/f04/captured_x_u16.npy`, block_level.npz), forced replay state | `NUMERICAL_QUALIFICATION.md`, `INT8_NUMERICS_BEFORE_AFTER.json`, `INT8_LAYER_ERROR.csv`, `INT8_FIRST_DIVERGENCE.json`, `FORCED_REPLAY_R_B.json`, `INT8_ISA_VERIFICATION.json` |
| F05 native vLLM | `analysis/f05/f05_runtime_verify.py`, `f05_engine_probe.py`, `scripts/run_native_per_v15.py`, `analysis/f05/f05_native_per_report.py` | `runtime-vllm101`, frozen Qwen3-ASR snapshot, `analysis/f05/native_wavs_manifest.json`, `analysis/f05/native_tasks.jsonl` | `NATIVE_PER_QUALIFICATION.json` (PASS), `NATIVE_PER_RUN_LOG.md`, `asr_repeats_native_B.jsonl`, `asr_native_per_candidates.csv`, `analysis/f05/native_*`, `BATCH_VALIDATION_RESULT.md` |
| F06 ASR audit/reproducibility | `analysis/f06/f06_asr_probe.py`, `f06_build_tables.py`, `f06_compare_experiments.py` | D/H ledgers; D per-candidate MP3s; frozen evaluator | `ASR_CROSS_PLATFORM_AUDIT.csv`, `ASR_TRUNCATION_ANALYSIS.csv`, `ASR_DIFFERENCE_RCA.md`, `PER_REPRODUCIBILITY.md`, `analysis/f06/experiments/*.json` |
| F07 Q3O | `scripts/q3o_single_v15.py`, `scripts/q3o_rocm_engine_v15.py`, `scripts/q3o_after_probe.py` | Qwen3-Omni-30B-A3B-Instruct; B_p020_c1 audio; frozen scorer | `Q3O_CAPACITY_RCA.md`, `Q3O_PLACEMENT_VERIFICATION.json`, `Q3O_COVERAGE.json` |
| F08/F09 WSB | `scripts/v15_independent_recompute.py` | native-vLLM ledgers at E root (`asr_repeats_B.jsonl` etc); fallback reference `v14_fallback_inherited/` | `INDEPENDENT_RECOMPUTE.json`, `WSB_STATISTICS.json`, `WSB_BOOTSTRAP_CI.csv`, `WSB_FULL_RESULTS.md` |
| F10 RTF / R-B | `scripts/v15_rtf_recompute.py`; `scripts/f10_ablation_driver.py`, `scripts/f10_analysis.py` | `generation_runs_B.jsonl`; ablation run | `RTF_FULL_384.csv`, `PERFORMANCE_BREAKDOWN.md`; `PERFORMANCE_ABLATION_R_B.md`, `PERFORMANCE_PAIRS.csv`, `PERFORMANCE_RAW.jsonl`, `PERFORMANCE_CI.json` |
| F11 docs / claims | this deliverable set | all evidence | `BLOG_CLAIMS.md`, `FINAL_ACCEPTANCE.json`, `EVIDENCE_INDEX.md`, ... |
| F12 publish | lead: `scripts/v15_build_publication_manifest.py`, `scripts/v15_secret_scan.py` | E | `MANIFEST_SHA256.txt`, `PUBLICATION_MANIFEST.json`, `REMOTE_VERIFICATION.json` |

## 4. Representative commands for the gate-specific experiments

### F04 INT8 numeric checks (GPU; captures already exist)

```bash
cd $E
scripts/v15_gpu_run.sh f04_verify bash -lc \
  "source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh; source $D/env_v14.sh; \
   python3 analysis/f04/f04_isolated_corrected_verify.py"
# then (no GPU needed) rebuild roll-ups:
python3 analysis/f04/f04_build_before_after.py
```

The corrected-reference definition is frozen in `analysis/f04/REFERENCE_CORRECTION_PREREG.md`: bf16 input → fp64 Sylvester-Hadamard (same bf16 coefficient matrix) → one RNE bf16 round → amax → correctly-rounded fp32 `max(amax,1e-8)/127` → round-half-even → clamp [-127,127]. The old reference is `amax*float32(1/127)`; the production B0 kernel (`SGLANG_YUE2_INT8_FUSED_QUANT=1`) is untouched. Original thresholds live in `$D/environment/kernel_tolerance.json` (sha c5624b49…), never edited.

### F06 ASR probe (GPU; full v1.4 worker env required)

```bash
# full worker env: OMP_NUM_THREADS=8, FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE, wsb_eval.environment() cache/HF paths;
# use the frozen evaluator assets/wsb_eval_rocm + metrics venv (Python 3.12.11) and the exact v1.4 MP3s.
scripts/v15_gpu_run.sh f06_asr_probe \
  analysis/f06/f06_asr_probe.py --experiments e1 d1 d2   # see its help for the exact flags used
python3 analysis/f06/f06_compare_experiments.py
```

The E1 probe deliberately omits the wsb_eval.environment() extras (OMP unset → 12 threads; FLASH unset); this is a **negative control** — its numbers must NOT be treated as the v1.4 worker condition. D1/D2 used the full env. Expected: D1 and D2 8/8 exactly equal v1.4 (per, edits, hyp, tokens, text); E1 7/8 differ from v1.4, trial1==trial2 exactly.

### F05 native vLLM (GPU)

```bash
R=/home/rocm/yue2-int8-blog-1.4/runtime-vllm101
$R/venv/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__, torch.version.hip)"
$R/venv/bin/python $E/analysis/f05/f05_runtime_verify.py $E/analysis/f05/runtime_verify.json
# then, under v15_gpu_run.sh:
$R/venv/bin/python $E/analysis/f05/f05_engine_probe.py --out $E/analysis/f05/probe_raw.jsonl ...
```

Retry after the initial first-audio `F.conv2d` `hipErrorInvalidValue` (20/20 probes): add `--kv-cache-memory-bytes 2500000000` (KV cache 21,760 tokens). Example (same as recorded retry; see `analysis/f05/probe_retry.jsonl`):

```bash
$R/venv/bin/python $E/analysis/f05/f05_engine_probe.py --out $E/analysis/f05/probe_retry.jsonl --slot B_p108_c1 --variants sdk --kv-cache-memory-bytes 2500000000
```

Result after the kv-cap fix: single-audio native transcription succeeds — B_p108_c1 (132.24 s, EN), 215 tokens, finish=stop, 5.037 s, native PER 0.02075 (11/530) vs fallback 0.06415; not transcript-identical. Batch4 validation was rejected (batch4_eq_seq [T,T,F,T]); the formal run used sequential max_num_seqs=1. `f05_native_per_seq1536` ran 23:35:27Z→00:54:35Z: **1536/1536 native rows, 0 errors, all-4-identical 384/384**, mean 2.97 s/call, 640,396 tokens → `NATIVE_PER_QUALIFICATION.json` verdict `PASS` (`gate_met` true), `NATIVE_PER_RUN_LOG.md`, `asr_repeats_native_B.jsonl`, `asr_native_per_candidates.csv`. `scripts/run_native_per_v15.py` is the resumable runner (`--phase all`) and already includes the kv cap. Rebuild of the vLLM env (if needed):

### F07 Q3O capacity path — CANCELLED_BY_USER (archived capacity evidence only)

**2026-12-27T02:38:51Z:** the user cancelled all Q3O-related work due to insufficient VRAM. Do not re-queue these commands; Q3O stays 0/384 (no zero-fill), evidence is archived, and `Q3O_FULL_PASS`=CANCELLED_BY_USER (FINAL_ACCEPTANCE gate_status: `CANCELLED`). `WSB_1920_PASS` / `SELECTED_960_PASS` remain FAIL.

The commands below are retained for archive only (not to be run):

```bash
# 13/35 layered load test (passed; archive): see logs/q3o/q3o_load_test.log
# single-audio disk-hybrid probe (never completed; Q3O work cancelled):
scripts/v15_gpu_run.sh q3o-single-probe scripts/q3o_run_single.sh
python3 scripts/q3o_after_probe.py    # would record probe output/coverage
```

Frozen constraints: Qwen3-Omni-30B-A3B-Instruct @26291f79…, bf16, sdpa, full audio, deterministic top-k, greedy max_tokens 1024, eos 151645; only placement may change. Planner: `13 resident / 35 streamed` at free 23.48 GiB. See `Q3O_CAPACITY_RCA.md`, `Q3O_EXECUTION_PLAN.json`, `Q3O_PLACEMENT_VERIFICATION.json`.

### F02 (PASS) / F10 (PASS, with caveats) / F03 VAE (numeric thresholds PASS; gate FAIL; performance PASS)

- F02 (PASS, hook-level): `analysis/f02/f02_graph_runner.py` runs the instrumented server; `analysis/f02/f02_analyze.py` builds `HIP_GRAPH_VERIFICATION.json/.md` and `DEEPSELECT_VERIFICATION.md` from `analysis/f02/raw/graph_replay_events_instrumented.jsonl`. Result: 19/19 requests reconciled; AR 43,701/43,701; NAR 1,216/1,216; topk 51/51; 15/15 hook sites; 8 AR captures 8/8; 0 eager fallback; hook digest `c090b684…`. The runner also runs a 5-request uninstrumented comparison (23:10–23:15Z) and reproduces: tokens/latent/audio sample data bit-identical. Do not derive replay counts from token counts; response labels are not evidence. No kernel-level topk count (torch.profiler CPU-only trace).
- F03 VAE (numeric thresholds PASS; VAE_NUMERICS_PASS=FAIL strict; performance PASS): `scripts/v15_vae_run_one.sh` runs one scheme/process (`V0` reference vs `V1` production); `scripts/v15_analyze_vae.py` builds `VAE_NUMERICS.json`, `VAE_QUALIFICATION.md`, `VAE_TIMING_RAW.csv`, `VAE_PCM24_COMPARISON.csv`, `VAE_BOUNDARY_TESTS.json` from `analysis/f03/runs/*/worker_result.json`; tolerances `$D/environment/vae_tolerance.json` (sha 87a29db3…). Latents: `analysis/f03/latents/` (11 = 8 real + boundary 1023/1024/1025). Result: 44 V1×V0 start pairs; all 8 numeric thresholds PASS (worst max_abs 2.4244e-5, NRMSE 2.0729e-6, SNR 113.67 dB); repeatability 11/11; V1==v1.4 formal hashes for 8 real latents; V0↔V1 PCM24 NOT bit-identical (0/11; FLAC 0/11) → the supplementary fixed-evaluator paired validation was EXECUTED: 3/8 PER equal, 4/8 shift +0.13..+1.95 pp, 0/8 new ASR truncation, 1/7 prompts winner flip (p105 c1→c0; pre-existing v1.4 4/4-truncation outlier B_p105_c0 6.355→0.198 on V0 audio); no-winner-flip clause NOT cleanly satisfied → VAE_NUMERICS_PASS=FAIL (strict; numeric thresholds PASS); files `analysis/f03/supp_per/supp_per_summary.json`, `supp_per_v0.json`; performance 14.83× steady-state (V0 473.47 s→V1 31.92 s over 11 inputs; V1 0.01050 s/audio-s), VAE_PERFORMANCE_MEASURED=PASS.
- F10 (PASS, with caveats): `scripts/f10_ablation_driver.py` + `scripts/f10_analysis.py` + `scripts/f10_report.py`; prereg `analysis/f10/ABLATION_PREREGISTRATION.json`; plan `slot_plan.json` (10 pairs at 1024, 5 at 2048, 8 natural pairs); results `PERFORMANCE_ABLATION_R_B.md`, `PERFORMANCE_CI.json`, `PERFORMANCE_PAIRS.csv`, `PERFORMANCE_RAW.jsonl`, `analysis/f10/F10_SUMMARY.json`. R = original Python quantization (legacy); B = fused B0. Interleaved pairs, same everything else; speedup = ΣT_R/ΣT_B; paired median + bootstrap CI (20000, seed 74074). Final result: 23 pairs / 46 members / 15 sessions / 0 failed; 1024 1.1863× [1.1845,1.1883] clear; 2048 1.1491× [0.9995,1.2861] **includes 1.0 → no clear speedup**; natural 1.0955× [1.0152,1.1879] but **length-confounded** (B +3.6% tokens, +4.0% audio); overall stratified 1.1134× [1.0497,1.1858], paired median 1.1846. Token counts equal only at 1024. Forced replay 9435 steps: R_legacy/B 1.1912×; R_exact/B 1.4111× (supporting only). R_exact extra arm NOT measured. Run: `bash scripts/v15_gpu_run.sh f10_run ...` then the pure-CPU `f10_analysis.py` + `f10_report.py`; see `PERFORMANCE_ABLATION_R_B.md` §11.

## 5. The 5.7 h single-config PER rerun (NOT done; costed, not performed)

If a consistent, remediated PER is required, this is the costed protocol from `ASR_DIFFERENCE_RCA.md` §9:

1. Do **not** patch the scorer. Use the frozen evaluator math/weights/tokenizer, `evaluation.json` unchanged (asr_repeats 4, max_new_tokens 4096, greedy), `WSB_ROCM_ASR_BATCH=1`, and the full worker environment (OMP_NUM_THREADS=8, FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE, wsb_eval.environment() paths, `WSB_ROCM_TORCH_OVERRIDE=1`), all recorded in the evaluator receipt.
2. Before the full run, repeat the D2 8-candidate fixed subset in a fresh process and require exact equality of `(per, edits, hyp_phonemes, generated_tokens, text)` — D1/D2 already showed this is achievable.
3. Run all 384 candidates × 4 repeats = 1536 real ASR calls on the single RX 7900 XTX, serially. Measured cost: D's 58 de-duplicated PER batches sum to 20,577 s = **5.72 h** (42 wsb_eval invocations, mean 53.6 s/candidate, 0.0257 s/generated token; 800,544 generated tokens); budget ≈5–6 h, plus load and receipts.
4. Recompute selection (rule unchanged) and re-aggregate all four other metrics for the new selected set. Per contract, never mix evaluator identities/ledgers. A partial re-score of only the 31 slots is forbidden.
5. Record evaluator identity/receipt, env, code hashes, timestamps; write new files, never overwrite v1.4/v1.5 ledgers.

What this would not establish: equality with H (W7900D absent); it would only give one reproducible configuration on the RX 7900 XTX.

## 6. Costs and resource notes

| operation | measured cost / resource |
|---|---|
| v1.5 recompute-only (CPU) | < a few minutes (independent recompute + RTF + manifest) |
| environment re-verify (GPU) | ~2–5 min including fresh HIP compile + Triton + MIOpen |
| full 384 generation | v1.4: 81,364.5 s successful client wall (22.60 h); 35.92 h active supervision, 43.68 h window; 248 batches; 35 supervisor starts |
| single-config 384×4 fallback PER rerun (not done) | **≈5.72 h** (20,577 s) serial |
| native vLLM 1536/1536 run | **4748 s (79 min 08 s)** on RX 7900 XTX; 1536 calls, mean 2.97 s/call, 640,396 generated tokens; 0 errors |
| F10 R/B ablation | 23 pairs/46 members; sum client_wall 3,636.55 s; session wall 4,591.54 s; warmups 429.28 s; 15 sessions; 0 failed |
| Q3O full 384 on 24 GB | not feasible with frozen engine; estimated 15–50 h even if disk path worked; needs ≥48 GB VRAM node (~6.33 h measured v1.3) or ≥~45–50 GiB host RAM |
| vLLM 0.36 env | 254 packages, 22 GB venv + 22 GB uv cache; Python 3.14.0rc3 |
| runtime-rocm101 | 13 GB |
| models | ~8.6 GB (base+delta+legacy VAE; additional Qwen evaluator assets under assets/) |

## 7. Data availability and privacy

- Public in repo: aggregates, per-candidate **hashes** and ids, all JSON/CSV ledgers without raw audio/lyrics, scripts, patches, environment evidence, failure ledger. No credentials/tokens; secret scan script `scripts/v15_secret_scan.py`.
- Local-only: `state-v14/wsb/candidates/B/<slot>/{audio.flac,latent.npy,abc_tokens.npy,semantic.npy,result.json}`, `state-v14/wsb/scores/B/audio/<slot>/audio.mp3`, `state-v14` supervisior/worker logs, `state-v15`, `runtime-rocm101`, `runtime-vllm101`, model weights, evaluator assets, caches. Their hashes/sizes go in the lead's publication manifest; do not commit them.
- WildSongBench lyrics/audio and ASR transcripts: do not redistribute outside the applicable terms; this package publishes only metrics/counts and hashes.

## 8. Known gotchas (from the run)

- WSL2 has no `/dev/kfd`; use `/dev/dxg`; do not emulate kfd.
- Unversioned `librocdxg.so` loading fallback can silently pull ROCm 7.2.4 → crash. Use `runtime-rocm101/sdk_links` first on `LD_LIBRARY_PATH`; check `/proc/self/maps` for zero old libs.
- WSL memlock `ulimit -l` is 64 MiB; pinned host buffers larger than that fail; host RAM 23.47 GiB is the Q3O blocker.
- Do not enable `MADV_RANDOM` for mmap expert streaming (measured 47.6 MB/s vs 891 MB/s sequential).
- `torch.cuda` is a ROCm compatibility API here — never call it NVIDIA.
- `wsb_eval` takes an exclusive lock; run one PER job at a time; the same single-GPU lock `$STATE/gpu.lock` serialises all heavy jobs.
- Every GPU job must be run through `scripts/v15_gpu_run.sh`; the lock log is `state-v15/gpu_jobs.jsonl`.
- The full-worker-env condition (`OMP_NUM_THREADS=8`, `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`, wsb_eval cache/HF paths) applies to the **inherited v1.4 fallback ledger** only; without it, fallback numbers differ deterministically (E1). The final v1.5 PER is native vLLM (vLLM 0.36.0+rocm101, sequential, kv cap 2.5e9, sdk prompt).
- v1.4/v1.3 are read-only; never overwrite their manifests. Rebuild a fresh manifest whenever a snapshot file changes.
- Last remote-verified commit: `072621e1bbd0e9052c74d68fc9cdf415906d9da2` (`REMOTE_VERIFICATION.json`, 23:27:12Z; 401 entries, 0 mismatch, recompute equal, doc links 0 broken) — **pre-native/pre-F10**; the native-PER switch (00:57Z) and F10 completion (01:58Z) are not covered. Lead must re-commit, re-manifest and re-verify; do not cite a stale commit.

## 9. Minimum checks before publication review

1. `sha256sum -c MANIFEST_SHA256.txt` (lead's manifest) → all OK.
2. `INDEPENDENT_RECOMPUTE.json` verdict `PASS_4_OF_5_NO_Q3O`, errors 0.
3. `WSB_STATISTICS.json` counts: 384 / 1536 / 1536 / 192 / 0; selected 768/960; Q3O 0.
4. `FINAL_ACCEPTANCE.json` gate verdicts consistent with this snapshot; no PASS where gate violates raw data.
5. `BLOG_CLAIMS.md` §2 blocklist: grep the blog drafts for forbidden phrases ("lossless", "vLLM 0.19.1", "evaluator equivalence", "quality gain", "1920", "960", "Q3O" as result, "all 384 EOS", "pure 24 GB", "endorsed", "whole-song universally faster", "2048 clear speedup", "natural length-matched").
6. `AUTHOR_REVIEW.md` §2 contribution boundary and §3 licenses.

*Snapshot documents describe the state at 2026-12-27T03:00Z (F03 VAE supplementary executed: VAE_NUMERICS_PASS=FAIL; Q3O cancelled by user; F10 complete; native-PER switch; F02/F05/F12 retained). If lead publication lands later, use the later evidence files and the updated FINAL_ACCEPTANCE.json + manifest.*
