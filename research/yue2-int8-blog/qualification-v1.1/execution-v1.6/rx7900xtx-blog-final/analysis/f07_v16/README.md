# F07 v1.6 — analysis/f07_v16 data dictionary

Campaign: YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL · Item: F07 (expanded R/B HIP fused activation-quantization performance ablation).

Frozen design (before any v1.6 F07 timing):
- PREREGISTRATION_V16_F07.json  (sha256 recorded in V16_F07_CI.json.preregistration_sha256)
- slot_plan.json  (pairs/blocks/sessions/chunks; frozen_files_sha256 inside prereg)
- trajectories.json (8 fixed replay trajectories; real v1.4 WSB c0 token sequences)
- prompt_catalog.json (192 v1.4 prompt metadata; no lyrics copied into F)

Result files (written by scripts/v16_f07_analysis.py, v16_f07_replay_analysis.py, v16_f07_report.py):
- V16_F07_PAIRS.csv      one row per pair (timings, ratio, saved, stages, tokens, audio, memory, dispatch/cache)
- V16_F07_RAW.jsonl      one row per generation (response, timing, dispatch, cache_state, identity, memory)
- V16_F07_CI.json        bootstrap statistics, by-endpoint ratios, token equality, dispatch proof, cache state, wall accounting, memory
- V16_F07_REPLAY.json/.csv  fixed-trajectory replay verification, timed and instrumented results
- TEMP_FREQ_AVAILABILITY.json
- windows_gpu_mem.jsonl  (1 s external Windows GPU memory sampler, dedicated/shared)

Scripts (F/scripts): v16_f07_ablation_driver.py, v16_f07_analysis.py,
v16_f07_serve_yue2_perf.sh, v16_f07_run_perf.sh, v16_f07_replay_runner.py,
v16_f07_replay_analysis.py, v16_f07_report.py, v16_f07_job_*.sh.

Local state (not published): state-v16/f07/{ledger,server,members,warmups,replay};
queue logs: state-v16/queue/logs/f07_*.log.

## FINAL STATUS (2026-12-28)

F07 PASS: all 76 pairs / 152 rows valid; fixed_1024 20, fixed_2048 20, fixed_4096 12, natural 24; 8 fixed-trajectory replays verified. See ../V16_F07_ABLATION_REPORT.md and V16_F07_VERDICT.json; deviations/incidents in V16_F07_DEVIATIONS_AND_INCIDENTS.json. Additional files: V16_F07_VERDICT.json, V16_F07_DEVIATIONS_AND_INCIDENTS.json, LAUNCH_ERROR_20261227T1539Z.json, replay/, windows_gpu_mem_f07.jsonl.
