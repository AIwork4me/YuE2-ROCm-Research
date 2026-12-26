# F02 — HIP Graph actual execution verification — YuE2 INT8 1.5

**Verdict: HIP_GRAPH_PASS = PASS** · **DEEPSELECT_PASS = PASS (hook-level)** · see [DEEPSELECT_VERIFICATION.md](DEEPSELECT_VERIFICATION.md)

| | |
|---|---|
| Campaign | YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION |
| Device | AMD Radeon RX 7900 XTX 24 GB, gfx1100, Windows 11 + WSL2 Ubuntu 24.04 |
| Runtime | ROCm 10.1.0 · torch 2.14.0+rocm10.1.0 · HIP 7.16.26385 |
| Frozen config | B (env_v14.sh): SGLANG_YUE2_INT8_FUSED_QUANT=1, SGLANG_YUE2_STEP_GRAPH=1, SGLANG_YUE2_FAST_NAR=1, SGLANG_YUE2_VELOCITY_GRAPH=1, SGLANG_YUE2_SESSION=1 |
| Evidence | GRAPH_REPLAY_EVENTS.jsonl (45,284 events, 16,384,462 B) · GRAPH_REQUEST_RECONCILIATION.csv (19 rows) · analysis/f02/ · patches/graph_audit_v15.patch |
| Run (UTC) | instrumented session 2026-12-26T22:51–23:10Z · uninstrumented comparison 23:10–23:15Z |

## 0. Bottom line

* **The hook is installed in the real worker**: hook_installed / hook_verified at pid 567494 == worker identity pid 567494 (API pid 567215); 15/15 required sites; digest c090b684376caceb…; /v1/audio/identity and every response carry graph_audit_hook=true + the digest.
* **19 instrumented requests** cover: fixed short, full Chinese song, full English song, long song, 4-request shape switch, 8 consecutive fixed-short requests, plus warmup and two small DeepSelect trace probes.
* **AR main-graph replays are observed, not inferred**: per-request abc/transition/semantic replay events are emitted at the actual `session.graph.replay()` call site; they reconcile **43,701 / 43,701** exactly with independent stage accounting for all 19 requests.
* **NAR velocity-graph replays: 1,216 / 1,216** (19 × 64 = 2 × ode_steps 32).
* Graph lifecycle: 8 AR step-graph captures (8/8 ok, 0 failures), 11 cache hits, 8 misses, 7 evictions, 2 capacity re-captures (recapture); 9 NAR velocity graph captures, 10 hits, 8 evictions; 0 eager fallbacks.
* **DeepSelect/TopK**: 51/51 topk calls accounted (19 eager first sample + 24 capture warmup + 8 capture body; equation `1 + 4×captures` holds 19/19), all on the fused small-k path, k=100→k_pad 512. Details in DEEPSELECT_VERIFICATION.md.
* **Instrumentation did not change the outputs**: abc/semantic token arrays, NAR latent arrays and WAV **sample data** are bit-identical to an uninstrumented session for short and zh_full; timings within run-to-run noise (short steady wall 22.17 s vs 21.80 s mean, +1.7 %; long zh 158.03 s vs 157.48 s, +0.35 %).
* **Not claimed**: no device-side counter or kernel-level topk count (torch.profiler on this ROCm build recorded CPU ops only; see §6 and §9); replay events come from a source-level hook in the same worker process. W7900D numbers (1154/64) are not used.

## 1. The gap this closes (v1.4)

D/ACCELERATION_AUDIT.md §5.1–5.2 stated: v1.4 had component-level
`torch.cuda.CUDAGraph` capture/replay (3 replays), the runtime config
cuda_graph/deepselect_step_graph, and NAR velocity-pool telemetry, but **no
independent per-request AR main-graph replay counter** ("目前还没有 v1.4 的逐
replay 钩子计数或独立 topk kernel trace"). The H (W7900D) 1154/64 numbers were
declared unusable for RX 7900 XTX. This run adds the missing counter in the
real generation worker and reconciles it per request.

## 2. Audit patch and source state

| state | runtime_source digest (http_api recipe, 12 yue2 files + 6 pipeline files) |
|---|---|
| v1.4 / v1.5 baseline before any v1.5 source patch | 55f85be46de178187e7364818aaec7a15ca59c53068859818163e71ac41d9a80 |
| + F04 reference-path patch (int8_h128._quantize_activation only; FUSED_QUANT=0) | bb9d6d366969143acc837fa0f525e44e3aa3d76d7d9c8c11e06ee8ccae2c2211 |
| + F02 graph audit patch (this run, source state during the instrumented matrix) | 6d6a002d90e6e85324b450d1041c40c3537f5c06f13965e3111df33f967a281a |

* Patch: `E/patches/graph_audit_v15.patch` (51896 B, sha256 e2b3599b386aa9a5bb7b847535701eab73c7579ca1b21cbf1232e61c14fba417) — new file python/sglang/srt/models/yue2/graph_audit.py plus additive edits in:
  `experimental/yue2/http_api.py`, `python/sglang/kernels/ops/fast_topk_amdgpu.py`, `python/sglang/multimodal_gen/runtime/pipelines/yue2_pipeline.py`, `python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/yue2/ar.py`, `python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/yue2/nar.py`, `python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/yue2/request.py`, `python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/yue2/vae.py`, `python/sglang/srt/models/yue2/cuda_graph.py`, `python/sglang/srt/models/yue2/fastpath.py`, `python/sglang/srt/models/yue2/graph_audit.py`, `python/sglang/srt/models/yue2/nar_fast.py`, `python/sglang/srt/models/yue2/song.py`.
* Hook digest (sha256 over sorted 11 audit files incl. experimental/yue2/http_api.py): **c090b684376cacebe5de712f186507e1109d9152eaf111f6a3206725fdb9b7cb** (11 files). It is signed into the worker identity and every response.
* **F04 note**: F04's reference-path patch to int8_h128._quantize_activation is also present (baseline bb9d6d366969143acc837fa0f525e44e3aa3d76d7d9c8c11e06ee8ccae2c2211). Frozen B uses SGLANG_YUE2_INT8_FUSED_QUANT=1 → `_quantize_activation_fast` → fused path; the reference function is not called by production B. No kernel file changed. F02 conclusions are about graph replays and are unaffected; the exact source state is pinned by the digests above.
* Patch design: env-gated (`SGLANG_YUE2_GRAPH_AUDIT_LOG`). When unset every helper is a no-op — the uninstrumented comparison session ran the same patched source with the env unset and its identity reports graph_audit_hook=false. When set, install opens the JSONL log and verifies 15 required instrumentation sites before the first replay; missing site, unwritable log, digest mismatch or a worker-identity file without graph_audit_hook=true raise RuntimeError (never swallowed).
* Events are JSONL, schema `yue2-graph-audit-event/1`, global seq, pid, ts_utc, request_id (`SongRequest.id` = output_file_name e.g. `f02_short_01.wav`).

## 3. Hook installation proof (real worker, fail-loud)

| check | evidence |
|---|---|
| hook_installed | 1 event, pid 567494, digest c090b684376cacebe5de712f186507e1109d9152eaf111f6a3206725fdb9b7cb |
| hook_verified | 1 event, pid 567494, 15/15 sites = required list, digest matches |
| worker identity file | pid 567494, graph_audit_hook=true, graph_audit_digest=c090b684376cacebe5de712f186507e1109d9152eaf111f6a3206725fdb9b7cb |
| /v1/audio/identity | graph_audit_hook=true, graph_audit_digest=c090b684376cacebe5de712f186507e1109d9152eaf111f6a3206725fdb9b7cb; API pid 567215 |
| hook pid == worker pid | true (both 567494) |
| per-response | every instrumented response has graph_audit_hook=true, graph_audit_digest=…, and yue2_graph_audit.{request_id,counts} |
| negative control | uninstrumented session (same binary/source, SGLANG_YUE2_GRAPH_AUDIT_LOG unset): graph_audit_hook=false, no events log written |
| fail-loud CPU tests | badpath → FileNotFoundError; missing site → RuntimeError listing 15 missing sites; bad worker-identity → RuntimeError; happy path → 5 events incl. hook_verified; disabled → no-op (raw/hook_fail_loud_tests.jsonl) |

## 4. Coverage and per-request reconciliation

Legend: limits = abc_max/semantic_max tokens; tokens = abc/semantic (T=truncated, E=stopped on EOS); replays = observed / expected.
Expected for the step graph (cfg_scale=1.0 → cfg_branches=1; one branch, each replay decodes one token and samples the next on-GPU):

* abc_replays = abc_tokens if not abc_truncated else max(0, abc_tokens − 1)  — ABC token 0 is sampled eagerly from the prefill logits (not a replay).
* transition_replays = 1 if not abc_truncated else 3 — EOS path: decode ABC_END → MUSIC_START; truncated path: decode last ABC token, ABC_END, MUSIC_START.
* semantic_replays = semantic_tokens + (0 if semantic_truncated else 1) — first semantic replay decodes MUSIC_START; an EOS sample is a replay with no token.
* ar_total = sum. nar_velocity_replays = 2 × ode_steps = 64 (midpoint solver: velocity at t and at midpoint per step).

| request | coverage | limits | tokens abc/sem | AR replays obs / exp | NAR obs / exp | AR cache | cap | topk | wall s |
|---|---|---|---|---|---|---|---|---|---|
| warmup | warmup | 128/1024 | 128T/1024T | 1154 / 1154 | 64 / 64 | miss | 1 | 5 | 27.513 |
| short_01 | fixed_short | 128/1024 | 128T/1024T | 1154 / 1154 | 64 / 64 | hit | 0 | 1 | 22.222 |
| zh_full_01 | full_chinese_song | 4096/9000 | 1724E/4642E | 6368 / 6368 | 64 / 64 | miss | 1 | 5 | 158.032 |
| en_full_01 | full_english_song | 4096/9000 | 2203E/5363E | 7568 / 7568 | 64 / 64 | hit | 0 | 1 | 196.511 |
| long_01 | long_song | 4096/9000 | 4096T/9000T | 13098 / 13098 | 64 / 64 | miss | 1 | 5 | 438.623 |
| shape_01 | shape_switch | 128/1024 | 128T/1024T | 1154 / 1154 | 64 / 64 | miss | 1 | 5 | 22.767 |
| shape_02 | shape_switch | 128/2048 | 128T/1994E | 2125 / 2125 | 64 / 64 | miss | 1 | 5 | 46.923 |
| shape_03 | shape_switch | 128/512 | 128T/512T | 642 / 642 | 64 / 64 | miss | 1 | 5 | 13.706 |
| shape_04 | shape_switch | 128/1024 | 128T/1024T | 1154 / 1154 | 64 / 64 | miss | 1 | 5 | 23.067 |
| stab_01 | consecutive_stability | 128/1024 | 128T/1024T | 1154 / 1154 | 64 / 64 | hit | 0 | 1 | 22.194 |
| stab_02 | consecutive_stability | 128/1024 | 128T/1024T | 1154 / 1154 | 64 / 64 | hit | 0 | 1 | 22.098 |
| stab_03 | consecutive_stability | 128/1024 | 128T/1024T | 1154 / 1154 | 64 / 64 | hit | 0 | 1 | 21.883 |
| stab_04 | consecutive_stability | 128/1024 | 128T/1024T | 1154 / 1154 | 64 / 64 | hit | 0 | 1 | 22.188 |
| stab_05 | consecutive_stability | 128/1024 | 128T/1024T | 1154 / 1154 | 64 / 64 | hit | 0 | 1 | 22.734 |
| stab_06 | consecutive_stability | 128/1024 | 128T/1024T | 1154 / 1154 | 64 / 64 | hit | 0 | 1 | 21.968 |
| stab_07 | consecutive_stability | 128/1024 | 128T/1024T | 1154 / 1154 | 64 / 64 | hit | 0 | 1 | 22.046 |
| stab_08 | consecutive_stability | 128/1024 | 128T/1024T | 1154 / 1154 | 64 / 64 | hit | 0 | 1 | 22.22 |
| trace_capture | deepelect_trace_probe_capture | 8/16 | 8T/16T | 26 / 26 | 64 / 64 | miss | 1 | 5 | 1.994 |
| trace_01 | deepelect_trace_probe | 8/16 | 8T/16T | 26 / 26 | 64 / 64 | hit | 0 | 1 | 1.408 |

* **All 19/19 requests: ar_reconciliation_ok=true, nar_reconciliation_ok=true, ar_accounting.reconciliation_ok=true.** Observed totals: abc 9814 + transition 53 + semantic 33834 = **43701** = expected 43701; NAR **1216** = 1216.
* Worked examples:
  * `f02_short_01` (fixed short, abc max 128/sem max 1024, both truncated): abc 128−1=127, transition 3, semantic 1024 → **1154**; observed 1154. NAR 64 = 2×32.
  * `f02_zh_full_01` (natural EOS both phases): abc 1724 (not truncated) + transition 1 + semantic 4642+1=4643 → **6368**; observed 6368.
  * `f02_long_01` (both truncated at budget): abc 4096−1=4095 + 3 + 9000 → **13098**; observed 13098.
* **Never inferred from token counts**: expected uses token counts + truncation flags; observed is the independent count of `ar_replay` events emitted at the actual replay call site. Their agreement is the reconciliation.
* Coverage items: (1) fixed short `f02_short_01` = state-v14/inputs/upstream_song.json (same prompt as v1.4 M01/P0), seed 831001, 128/1024; (2) full Chinese `prompt_full_zh` 4096/9000 seed 831001 → 158.0 s; (3) full English `prompt_full_en` 4096/9000 seed 831001 → 196.5 s; (4) long song = WSB manifest prompt_index 164 candidate 1 (seed 831183; the longest v1.4 side, 440.5 s) → 438.6 s, 9000 semantic tokens truncated; (5) shape switch = 4 consecutive requests, sem 1024→2048→512→1024 (abc 128, upstream prompt, seed 831001; capacities 1536→2560→1024→1536); (6) ≥8 consecutive = `f02_stab_01..08`: 8 identical fixed-short requests, all **1154 replays / 64 NAR** and one identical semantic token hash (8/8). Warmup (128/1024 seed 999001) and two 8/16 trace-probe requests are extra, not part of the six coverage items.

## 5. Graph lifecycle: capture, cache, eviction, recapture, eager fallback

* AR step-graph captures (8/8 ok, 0 failures, total 1.116 s):

| graph_uid | request | capacity | capture s | capacity recapture? |
|---|---|---|---|---|
| ar_graph-567494-000002 | f02_warmup | 1536 | 0.366 | no |
| ar_graph-567494-000005 | f02_zh_full_01 | 13568 | 0.094 | no |
| ar_graph-567494-000009 | f02_long_01 | 14336 | 0.132 | no |
| ar_graph-567494-000012 | f02_shape_01 | 1536 | 0.087 | yes (recapture) |
| ar_graph-567494-000015 | f02_shape_02 | 2560 | 0.091 | no |
| ar_graph-567494-000018 | f02_shape_03 | 1024 | 0.149 | no |
| ar_graph-567494-000021 | f02_shape_04 | 1536 | 0.091 | yes (recapture) |
| ar_graph-567494-000024 | f02_trace_capture | 256 | 0.107 | no |

  Capacity re-capture after eviction (**recapture**): **2** — `f02_shape_01` (capacity 1536 again after warmup's session was evicted) and `f02_shape_04` (1536 after shape_03). The per-capture `recapture` flag is false because each is a fresh GraphAR object; recapture is derived from the capture sequence (same capacity bucket captured again after eviction). Capture counts by capacity: {"256":1,"1024":1,"1536":3,"2560":1,"13568":1,"14336":1}.
* AR session pool: **hits 11, misses 8** (19 acquires = 19 requests), **evictions 7** (all reason `pool_capacity_evict` when a request needs a different capacity bucket; total_idle_limit=1), e.g. after long (14336) → shape_01 (1536) evicts; shape_01→shape_02→shape_03→shape_04 evict each time (4 evictions); trace_capture (256) evicts.
* NAR velocity graph: captures **9/9 ok** (total 9.23 s, per capture [1.124,1.432,1.636,3.962,0.208,0.415,0.158,0.228,0.064]), cache hits 10, evictions 8; **replays 1216**.
* Eager decode steps: 35 — only the NAR tail feed (`session.step` → `step_eager`; feed_tail = codec[fed_codec:] + MUSIC_END) which stays eager by design (not a fallback); the graph-step path has no eager decode.
* **eager_fallback events: 0** (reasons: []); ar_path events: step_graph 19, looped 0; capture failures 0; request_abandoned/mismatch 0; request_begin 19 = request_end 19.
* No `decode_step`/`replay_step` replays were recorded (all replays came from the abc/transition/semantic loops): ar_replays_by_phase = {"abc":9814,"semantic":33834,"transition":53}.

## 6. DeepSelect / TopK (summary; details in DEEPSELECT_VERIFICATION.md)

* ar_path=step_graph 19/19 (the branch is gated on `_load_topk_backend()` and `deepselect_runnable()`); all 19 yue2_timing responses: execution=cuda_graph, sampler=deepselect_step_graph, attention=flash, cfg_branches=1.
* topk_call audit-hook events: **51** — scopes {"capture_warmup+graph_sampler":24,"capture_body+graph_sampler":8,"eager_first_sample+graph_sampler":19}; path {"fused_small_k":51} (fused small-k); 0 fallback_radix_sort calls.
* Reconciliation: topk_calls == 1 eager-first-sample + 4 per capture (3 capture_warmup + 1 capture_body) for 19/19 requests (e.g. hit requests: 1; capture requests: 5). k=100 (MAX_GRAPH_TOPK), k_pad=512, rows=1, width=184832.
* torch.profiler CPU+CUDA trace of the small trace probe (5.78 MB, 23,071 events) recorded **CPU ops only, zero kernel events** on this ROCm build → no kernel-level topk count. The DeepSelect evidence is the actual sampler-path hook + capture-body accounting, not a device counter (see limitations).

## 7. GPU memory (per request)

Read from the worker at request_end (torch stats are reset per request by gpu_worker) plus the independent Windows GPU adapter counter (gpu_mem_sampler.ps1, 1000 ms; adapter luid_0x00000000_0x00013AF9_phys_0).

| metric | min | max | max at |
|---|---|---|---|
| torch peak_memory_mb (max reserved) | 12234 | 26474 | f02_long_01 |
| torch max_allocated_bytes | 11778999808 | 21280577536 | f02_long_01 |
| torch max_reserved_bytes | 12828278784 | 27760001024 | f02_long_01 |
| Windows dedicated peak | 14426988544 | 24971640832 | f02_zh_full_01 |
| Windows shared peak | 1126862848 | 6251470848 | f02_long_01 |
| Windows committed peak | 15883595776 | 30749700096 | f02_long_01 |

* Max Windows dedicated 23.26 GiB, shared 5.82 GiB, committed 28.64 GiB. Windows dedicated includes the ~1.3 GiB idle renderer baseline; **shared is WDDM spill and is never added to dedicated VRAM**.
* Per-request numbers (dedicated/shared GiB) are in GRAPH_REQUEST_RECONCILIATION.csv (windows_dedicated_peak_bytes, windows_shared_peak_bytes, windows_committed_peak_bytes; samples_in_window).

## 8. Instrumentation effect (outputs, tokens, path, timing)

Same source, same frozen env, same prompts/seeds. Instrumented run (audit log on) vs uninstrumented session (SGLANG_YUE2_GRAPH_AUDIT_LOG unset; identity graph_audit_hook=false).

| comparison | abc tokens | semantic tokens | latent.npy | wav sample data | wav file sha |
|---|---|---|---|---|---|
| short: f02_short_01 (inst) vs f02_uninstr_short_01/02/03 | equal (3/3) | equal (3/3) | equal (3/3) | equal (3/3; max abs diff 0.0) | differs only in PEAK-chunk timestamp byte #60 |
| zh_full: f02_zh_full_01 (inst) vs f02_uninstr_zh_full_01 | equal | equal | equal | equal (max abs diff 0.0) | differs only in PEAK-chunk timestamp byte #60 |

* The WAV file sha differs because libsndfile writes a PEAK-chunk timestamp (one byte at offset 60); decoded samples are bit-identical (max abs diff 0.0) and the `data` chunk sha256 is identical (short 593494677f206c08…, zh_full ad7775c03f761963…). This is metadata, not an output change.
* Path: all responses in both sessions report execution=cuda_graph, sampler=deepselect_step_graph, attention=flash, cfg_branches=1; no eager fallback; topk path unchanged.
* Timing (steady, cache-hit short): instrumented short_01 + 8 stabs mean wall **22.172555555555554 s** (median 22.188) vs uninstrumented 3 shorts mean **21.799 s**; abc 1.669 vs 1.650 s; semantic 14.102 vs 13.784 s; ar_total 15.806 vs 15.467 s. Δ wall +1.7 %. zh_full: 158.03 vs 157.48 s (+0.35 %); ar_total 110.38 vs 108.85 s (+1.40 %). Within run-to-run noise of the same session (stabs wall 21.88–22.73 s) and slightly conservative for the hook.
* Instrumentation is read-only with respect to generation: the hook only appends JSONL and reads memory stats at request begin/end; no RNG, no sampling logic, no tensor changed.

## 9. Limitations / gaps (not PASS claims)

* Replay counts are from a **source-level audit hook inside the same worker process** (one event per actual replay call). They are not an external hardware counter and not a kernel trace.
* A torch.profiler CPU+CUDA trace (f02_trace_01) recorded CPU ops only (23,009 cpu_op, 0 kernel events) on this ROCm/WSL build. Therefore **kernel-level topk execution count was not confirmed**; DeepSelect evidence is the sampler-path hook + capture-body accounting. rocprofv3 was not collected for F02.
* The source digest for this F02 run is 6d6a002d90e6e85324b450d1041c40c3537f5c06f13965e3111df33f967a281a (includes the audit patch + F04 reference patch), not the v1.4 baseline 55f85be46de178187e7364818aaec7a15ca59c53068859818163e71ac41d9a80; the patch is additive/env-gated. The post-F02 source was restored/continued by other owners (see RECOVERY/FAILURE ledgers).
* Memory counters are diagnostic; Windows dedicated includes idle baseline and shared WDDM spill; torch max is process-lifetime reset per request.
* 1 warmup request, 2 small trace-probe requests, and the uninstrumented session are not part of the six coverage items; they are reported separately.

## 10. Reproduce / provenance

* `analysis/f02/f02_graph_runner.py` (runner), `analysis/f02/f02_analyze.py` (reconciliation), `analysis/f02/f02_build_json.py`, `analysis/f02/f02_profile_analyze.py`, `analysis/f02/f02_hook_fail_loud_test.py`, `patches/graph_audit_v15.patch`.
* Raw: `analysis/f02/raw/graph_replay_events_instrumented.jsonl` (identical to E/GRAPH_REPLAY_EVENTS.jsonl), `windows_gpu_memory_*.jsonl`, `topk_trace_analysis.json`, `hook_fail_loud_tests.jsonl`; sessions under `analysis/f02/state/…` and `state_uninstrumented/…` (server logs, identities, per-request responses, artifacts: abc_tokens.npy, semantic.npy, latent.npy).
* Checker: GRAPH_REQUEST_RECONCILIATION.csv contains observed/expected counts per request and the booleans ar_reconciliation_ok / nar_reconciliation_ok / topk_reconciliation_ok.