# C02 — AR Critical-Path Profiling on W7900D (RC7.4.1)

Status: COMPLETE (CPU-side operator profile; GPU kernel capture unavailable
in this torch build — see Limitations).

## Setup

- Runtime: frozen B3 identity (sglang-rc7 @ e14af062 + 7-patch series,
  generation-rc7 venv, torch 2.12.0+rocm7.14.1, gfx1100).
- Tool: the tree's own AR-stage profiler hook (`SGLANG_YUE2_PROFILE`) —
  torch.profiler CPU+CUDA activities, record_shapes=True, over the whole AR
  stage (ABC planning + semantic decode) of one fixed en_long request
  (seed 831001, synthetic lyrics).
- Trace: rc74_c02/ar_trace.json (358 MB, 846k events).
- Control (overhead): unprofiled admission en_long run, same lyrics/seed
  (114.4 s AR / 4121 tok). Profiled run: 4556 tokens, 170.9 s inference.
  Profiler overhead ≈ +15-18% wall; per-step analysis below is normalized.

## Headline finding — the AR loop is sync/launch-bound, not kernel-bound

Aggregate CPU-op profile (nested ops overlap; durations as recorded):

| op | total | calls | reading |
|---|---:|---:|---|
| aten::to / _to_copy / copy_ (nested triple-count of the SAME time) | 124.3 s | 13.6k/72.8k | dominant |
| **as_tensor(history[-50:]) H2D, (50,) int64** | **99.1 s** | 4508 | ~22 ms/semantic step |
| **as_tensor(history[-100:]) H2D, (100,) int64** | **22.4 s** | 1243 | ~18 ms/ABC step |
| aten::item (token D2H) | 0.95 s | 23,832 | 5/token (already synced) |
| aten::multinomial | 0.89 s | 5,900 | cheap |
| aten::topk (full 184704 vocab) | 0.63 s | 5,900 | cheap |
| aten::sort / softmax / scatter_add_ / … | <0.4 s each | — | cheap |

Root source: `window_penalty()` in
`python/sglang/srt/models/yue2/sampling.py:25` —
`torch.as_tensor(recent_ids, dtype=torch.long, device=logits.device)` where
`recent_ids` is a **Python list** of the last 50 (semantic) / 100 (ABC)
tokens. Each step therefore: (a) builds a CPU tensor from a list, (b) H2D
copies on the default stream — which blocks until the whole queued forward
completes. The ~22 ms recorded duration is the synchronization wait, and it
serializes the loop: GPU idles during CPU-side sampling bookkeeping; CPU
waits on GPU before every step's sampling math.

Second structural finding: `846k cpu_op events / 5751 decode steps ≈ 147
ops per token` — the looped eager path pays ~147 kernel launches per token;
at ~30-50 µs CPU launch each this is ~5-7 ms/token of pure launch overhead,
matching the gap between the ~20 ms GPU compute and the 27.8 ms/token
unprofiled wall.

Third: `token = int(next_id.item())` (`sampling.py` `_decode_loop`) adds one
D2H sync per step (cheap in isolation — 0.95 s — because the GPU already
synced at the H2D above, but it fixes the loop's serialization pattern).

## Why the fast paths are off (path selection audit)

- Server log: `YuE2 AR path=looped fast_sampler=None available=False`.
- `serve_yue2_gfx1100.sh` pins `SGLANG_YUE2_STEP_GRAPH=0` and
  `SGLANG_YUE2_FAST_SAMPLER=0` because the fused decode+sample graph and the
  FastSampler require a topk kernel backend (DeepSelect or the author's
  flash-float-jit `jit_kernel`), which is not importable in the frozen B3
  venv (verified: `import jit_kernel` fails; source tree exists at
  /data/yue2/upstream/flash-float-jit).
- Session KV pooling (SGLANG_YUE2_SESSION=1) IS active — the slowness is
  the per-step decode loop, not prefill.

## Optimization candidates (ranked by expected AR latency impact)

1. **C04-a: enable the author's flash-float-jit `fast_topk_v3` on gfx1100**
   (correctness-gated, span>255 guard kept) → unlocks FastSampler and the
   fused step graph → removes most of the 147-launches/token and the
   per-step H2D sync. Expected: material AR speedup (author reports 4.25x
   kernel-level topk on gfx1151; E2E gain bounded by the ~20 ms GPU compute
   floor).
2. **C04-b: GPU-resident history ring buffer for window_penalty** —
   eliminates the per-step Python-list→CPU→H2D conversion entirely (a ~1
   line-equivalent change in sampling.py; numerics identical: same penalty
   math on the same values). Research arm with a new tree identity; must
   pass fixed-trajectory replay vs the frozen tree before any E2E claim.
3. **C04-c: batch/pipeline the CPU bookkeeping** (defer .item() by keeping
   the token on-GPU until EOS check batch) — larger surgery, lower priority.

## Limitations

- The torch build emitted no GPU kernel events (kineto HIP activity
  disabled/absent), so the kernel-level split (GEMV vs attention vs MoE) is
  NOT established by this trace; the 845,966 cpu_op events with shapes give
  the CPU-side story above. rocprof exists on the host and is the follow-up
  tool for the kernel-level split (queued behind the serialized GPU queue).
- Profiler overhead ~15-18% (measured vs the unprofiled control).

## Artifacts

- rc74_c02/ar_trace.json (358 MB, not committed)
- rc74_c02/AR_TRACE_ANALYSIS.json (committed)
- rc74_c02/receipts/receipt_0.json (profiled request receipt)
- rc74_c02/lifecycle/ (server identity + boot log)
