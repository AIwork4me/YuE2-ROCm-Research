# DEEPSELECT / TopK actual execution verification — F02 companion

**Verdict: DEEPSELECT_PASS (hook-level) = PASS** — the DeepSelect-compatible step-graph branch was entered for all 19 instrumented requests; every top-k call in the sampler path was counted by an audit hook and reconciled; all were on the fused small-k AMDGPU top-k path; no fallback path and no eager fallback occurred.

Companion: [HIP_GRAPH_VERIFICATION.md](HIP_GRAPH_VERIFICATION.md) · source state/digests: HIP_GRAPH_VERIFICATION.json §source_state · raw: GRAPH_REPLAY_EVENTS.jsonl · analysis/f02/.

## 1. What is claimed (and on which backend)

On this ROCm host the DeepSelect-compatible top-k backend is **`sglang.kernels.ops.fast_topk_amdgpu`**: an in-tree adapter (`fast_topk_amdgpu.topk`) over the flash-float AMDGPU radix top-k (`fast_topk_v3`; fused small-k kernel `topk_kernel_small_k<512,true>`). It is what `fastpath._load_topk_backend()` returns on HIP: it prefers `fast_topk_amdgpu` when `torch.version.hip is not None` and `is_deepselect_supported()` is true (it builds/loads the JIT module), and only otherwise falls back to NVIDIA DeepSelect.

Evidence chain that the DeepSelect step-graph branch actually ran:

| evidence | value |
|---|---|
| `ar_path` events | 19 × `path=step_graph`; 0 × looped |
| step-graph gate (song.py) | `_load_topk_backend() is not None` and `deepselect_runnable()` checked before `assert_ready()`/prefill; failure would raise `_StepGraphUnavailable` → looped path + `eager_fallback` event |
| `eager_fallback` events | 0 |
| response timing, all 38 phases (19 requests × abc+semantic) | `sampler=deepselect_step_graph`, `execution=cuda_graph`, `attention=flash`, `cfg_branches=1` (same in the uninstrumented session) |
| `topk_call` hook events | 51 total, all `path=fused_small_k`; 0 fallback-path calls |
| `topk_call` payload (sample) | rows=1, width=184832, k=100, k_pad=512, sorted=true, return_value=true, kernel_sorted=true |

This is **not** NVIDIA DeepSelect: on ROCm the repo routes the "DeepSelect" sampler naming to the flash-float AMDGPU adapter. The wording `deepselect_step_graph` is the response field name from the v1.4 configuration and is unchanged.

## 2. The topk hook

`fast_topk_amdgpu.topk()` now calls `graph_audit.note_topk_call(rows,width,k,k_pad,path,…)` just before the kernel launch in each of its two paths (`fused_small_k` / `fallback_radix_sort`). The hook emits a `topk_call` event tagged with `request_id`, the active `scopes` (e.g. capture body / warmup / eager sample), and shape parameters. When `SGLANG_YUE2_GRAPH_AUDIT_LOG` is unset it is a no-op.
No hook exception is swallowed: the site is registered at import and the hook is verified in the 15-site readiness assertion before the first replay.

## 3. Observed topk_call accounting

Scopes (from GRAPH_REPLAY_EVENTS.jsonl, 51 events):

| scope (outer+inner) | calls | meaning |
|---|---|---|
| eager_first_sample+graph_sampler | 19 | 1 per request: ABC token 0 is sampled eagerly from the prefill logits via `GraphSampler.sample_in_graph(logits)` — a real, outside-graph topk kernel execution |
| capture_warmup+graph_sampler | 24 | 3 per AR capture × 8 captures: the 3 side-stream warmup `_step_once()` calls really execute topk |
| capture_body+graph_sampler | 8 | 1 per capture: the topk call recorded into the CUDAGraph body (`with torch.cuda.graph(self.graph)`) |

**Accounting equation (all 19/19 requests hold):** `topk_calls = 1 + 4 × ar_captures` — i.e. 1 eager first sample + 3 warmup + 1 capture body per capture. Cache-hit requests show exactly 1 `topk_call`; capture requests show 5. This is checked per row in GRAPH_REQUEST_RECONCILIATION.csv (topk_calls_this_request, topk_calls_expected, topk_reconciliation_ok).

Shape dispatch: 1 ≤ rows ≤ 32, width ≤ 200000, k_pad ∈ {512,1024}, k ≤ 1024 → the fused small-k path. Our rows=1, width=184832 (=184704 vocab padded to a multiple of 256 floats), k=100=MAX_GRAPH_TOPK, k_pad=512, kernel_sorted=true (k<k_pad) → `topk_kernel_small_k<512,true>` (one CTA per row). The fallback (shift-only normalization + 3-stage radix + torch sort) was never taken.

## 4. Why this is top-k *actual execution* evidence for replays

* The step-graph replay body is `_step_once() → _decode() → GraphSampler.sample_in_graph(logits) → backend.topk(...) → in-graph multinomial → token_buf`. torch.cuda.graph capture records the kernel launches of that body; each `session.graph.replay()` re-executes exactly the recorded kernels. The `capture_body` topk_call above is the record that this topk op is in the captured body.
* Replays do not call the Python topk wrapper. For cache-hit requests the hook sees only the single `eager_first_sample` topk call, yet the request still produces the sampled tokens (e.g. f02_short_01: 1154 replays, 1024 semantic tokens, identical token array to the uninstrumented session). The per-step top-k can only have run inside the replay.
* Warmup executions (24 calls) exercised the same `GraphSampler.sample_in_graph` path with the same shape (rows=1,width=184832,k=100,k_pad=512) eagerly, showing the kernel runs and returns values.
* Replay-level accounting: per request, ar_replay events = 43,701 total and every one is a replay whose body contains the captured topk call (capture_body call exists per capture and the graph did not change after capture). E.g. f02_short_01: 1154 replays = 127 abc + 3 transition + 1024 semantic.

### Kernel-level confirmation — attempted, not obtained

A torch.profiler CPU+CUDA trace of the small probe request `f02_trace_01` (ar_replays=26, cache hit, after `f02_trace_capture`) is at analysis/f02/state/instrumented/profile_f02_trace_01.json (5,777,052 B). On this ROCm build it recorded **CPU ops only** — 23,071 events: 23,009 `cpu_op`, 3 `user_annotation`, 1 `Trace`, 0 kernel events (no CUPTI/HIP kernel activities, no topk kernel record). The trace is therefore not used as kernel-level evidential support; the topk_kernel_small_k count cannot be confirmed from it. rocprofv3 was not collected for F02 (available in runtime-rocm101/venv/bin but not run). **No device-side counter was added to the flash-float kernel.**

=> DEEPSELECT evidence here is **hook-level actual-execution evidence** (calls counted in the real sampler path + capture-body accounting + step-graph branch gate + sampler response fields), not a kernel trace.

## 5. What is not claimed

* Not a claim that the NVIDIA DeepSelect library was used.
* Not a claim of device-side per-request topk counts or kernel traces.
* Not a claim about the looped / fast_sampler path (it never ran: ar_path step_graph 19/19, eager_fallback 0).
* Not a claim that the top-k arithmetic is numerically unchanged by the audit patch: the topk_call hook is a Python-level counter only; token/latent/audio outputs are bit-identical between the instrumented and uninstrumented sessions (see HIP_GRAPH_VERIFICATION.md §8), which is the strongest available output-equivalence evidence.
* W7900D (H) topk numbers are not used.

## 6. Files

* `GRAPH_REPLAY_EVENTS.jsonl` — topk_call events with request_id, scopes, rows/width/k/k_pad/path.
* `GRAPH_REQUEST_RECONCILIATION.csv` — topk_calls_this_request, topk_calls_expected, topk_reconciliation_ok, topk_scope_counts.
* `analysis/f02/raw/topk_trace_analysis.json` — CPU-only profiler trace summary (no kernel events).
* `analysis/f02/f02_profile_analyze.py`, `analysis/f02/f02_analyze.py`.
* Source: `python/sglang/srt/models/yue2/fastpath.py` (_load_topk_backend, deepselect_runnable, GraphSampler.sample_in_graph), `song.py` (step graph gate), `python/sglang/kernels/ops/fast_topk_amdgpu.py` (topk adapter), `python/sglang/srt/models/yue2/graph_audit.py` (hook).
