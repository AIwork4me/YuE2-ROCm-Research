# RC7.4-X LIVE PROGRESS

## Timeline (UTC)

- 12:45 campaign start; 12:46-12:55 admission (GPU W7900 48GB gfx1100 free, repo fetched, PR #32 head 15d8272 as base for all four mission branches; unpushed local Q3O lineage preserved)
- 12:51 GPU lease taken; EVAL-04 shard scoring launched
- 12:55 **SongBench done** (8 candidates, eval venv)
- 12:57 **MuLan done** (8 candidates) — the RC7.4 "BLOCKED" metrics RUN with the sanctioned `WSB_ROCM_TORCH_OVERRIDE=1`
- 13:03 **AllMusicCaps done** (8 candidates) → EVAL-04 non-Q3O metrics complete
- 13:05-13:09 **Q3O ROCm engine validated on real audio** (layered placement, 4 songs q3o=5.0 each, wall 50-116s/song, peak VRAM 44.3GiB) — engine from the preserved local Q3O branch, physically run for the first time on this host
- 13:07 SONG-01/02 data mining + predictor (CPU): law audio=tokens×0.04 (max dev 1.3ms/384); OLS MAE 21.8s hold-out; bars-directional effect confirmed (136/44); simulated bounded re-planning: no gain
- 13:12-13:20 **PERF-01 solved**: matched-interpreter rocprofv3 (venv python runs venv rocprofv3) captures real kernel dispatches from torch; host-tool + shebang-mismatch versions fail (documented RCA)
- 13:34-13:44 trace v1 attempt (lost to premature kill — RCA recorded)
- 13:47-13:56 **trace v2 (A0 arm) captured**: 4.87GB JSON, 10,958,305 kernel dispatch records; truncated tail repaired by record-boundary truncation
- 14:02-14:05 **kernel ranking (A0)**: GEMM kernels 56% of GPU time, attn_fwd 20%, elementwise soup ~20%; 41.8% GPU busy; per-token GPU kernel time 16.8ms
- 14:06-14:25 B3-arm trace v1-v3 (JIT compile fails under interposition → fixed with TORCH_EXTENSIONS_DIR cache; collection failures RCA'd; .dat raw captured)
- 14:25 **B3-arm trace v4 launched** (child-TERM termination, patience protocol)
- Wall-clock profiled A/B observed: A0 247.6s vs B3 184.0s (same request, same profiler) = **1.35× from JIT GEMV under matched profiling**
