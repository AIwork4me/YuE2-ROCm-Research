# VRAM_ADAPTATION_DESIGN — 24 GB capacity candidate for YuE2 INT8 (v1.4, RX 7900 XTX / WSL2)

**Status:** source-only candidate design and implementation; **not yet validated on the RX 7900 XTX**. No GPU job was run for this deliverable.
**Base:** `audit_src/sglang_ref` (REF `5a105f03`) + Q patch `0001-sglang-gfx1100-compat-fused-int8-quant-server-identity.patch` (patched baseline = `capacity_src` git HEAD). Q patch `0002` is orthogonal (flash-float helpers) and is not required to apply this patch.
**Artifacts:**
- patch: `/home/rocm/yue2-int8-blog-1.4/capacity_src/24gb_memory_controls.patch` (9 files, +1016/−8; sha256 `479a184f76669023cd1a27b36ca96a73e9103cd74c4bc382c1f5fe3616e477f7`; applies with `patch -p1` on the patched baseline)
- working tree: `/home/rocm/yue2-int8-blog-1.4/capacity_src` (diff = patch)
- tests: `capacity_src/test/registered/unit/models/test_yue2_capacity_24gb.py` (17 CPU/mock tests, all pass)

---

## 0. TL;DR

1. **Two pooled-structure leaks dominate the H growth.** Each captured NAR velocity graph owns a full 28-layer `[AR | NAR]` KV cache (~1.1–1.6 GiB per shape at H lengths). `VelocityGraphPool(max_shapes=8)` counted shapes only, and on a miss after 8 shapes it fell back to an eager `SessionNAR` **without** forwarding `query_chunk_size`. H has 76 distinct `(ar_length, latent_frames, tile)` keys in 76 rows, so the pool can retain the last 8 shapes (≈11.85 GiB by our calculation). `GraphSessionPool` bounds only per `(branches, capacity)` bucket (`max_sessions_per_key=4`); H's `abc.prefix_tokens` produce 4 buckets, so up to 16 idle sessions (~21.4 GiB) can accumulate across buckets. The observed +23.3 → 45.6 GiB `peak_memory_mb` growth is consistent with those two bounds.
2. **Candidate policy (master gate `SGLANG_YUE2_CAPACITY_24GB=1`):** one active velocity graph shape (LRU eviction after synchronize → close → gc → empty_cache before recapture), a pool-wide idle cap of one `GraphAR` session per `GraphSessionPool` (evict other-bucket idle sessions *before* allocating; never touch a borrowed session), the lossless `query_chunk_size` fallback fix, and per-stage `YuE2_MEM24GB` telemetry. An **opt-in** `SGLANG_YUE2_CAPACITY_FREE_NAR_FUSED=1` mode also frees the 1.75 GiB fused NAR weights after NAR; because captured kernels read those addresses, it first evicts the velocity graph and the next NAR request rebuilds weights and recaptures (cost must be measured).
3. **Numerics unchanged by construction** (no weight, precision, sampling, seed or context changes; query tiling keeps the complete K/V visible and is exact). The legacy no-gate behaviour is preserved apart from the lossless `query_chunk_size` fallback fix and added counters/telemetry calls. Confirm token/latent/PCM equality in the real probe, and put the new env knobs/policy into the allowlist, preflight, fingerprint and validators as required by the mission.

---

## 1. Evidence and arithmetic (source analysis first)

### 1.1 H generation records (read-only, execution-v1.3)

`execution-v1.3/rocm101-int8-only/generation_runs_B.jsonl`, 76 formal B rows:

| quantity | observed / derived |
|---|---|
| `peak_memory_mb` (torch peak reserved, MiB) | 22,332 → 45,590; sawtooth resets (e.g. rows 19→20 45,012→22,332), later climbs again |
| `peak_vram_bytes` | up to 47.76 GiB |
| `abc.prefix_tokens` | 297–827 |
| session capacity buckets (`ceil((prefix+13100)/256)*256`) | **4 buckets**: 13,568 / 13,824 / 14,080 / 14,336 |
| distinct velocity keys `(ar_length, latent_frames, tile)` | **76 / 76 rows** (all path lengths differ; c1 differs from c0) |
| per-token KV (`2·layers·kv_heads·head_dim·2 B`) | 2·28·8·128·2 = **114,688 B/token = 0.109375 MiB/token** |
| one session KV (13,568–14,336 tokens) | **1.45–1.53 GiB** |
| last 8 distinct H velocity graphs | **11.85 GiB** KV alone (sum of last 8 `[(ar+nar)·114688]`) |
| legacy session bound across H buckets | 4 buckets × 4 sessions × ~1.5 GiB = **up to ~21.4 GiB** |
| typical one velocity graph KV | 1.10–1.58 GiB at H lengths (e.g. p059c0 ar 7763 + nar 5924 → 1.46 GiB) |

Derivation assumes `num_hidden_layers=28, num_key_value_heads=8, head_dim=128, hidden_size=2048, intermediate_size=6144` from `models/YuE2-3B/config.json` and bf16 K/V (`2 bytes`); small buffers (`pos_emb`, query tiles, state buffers, graph metadata) are < a few MiB and ignored. These are estimates from the H ledger, not direct H pool telemetry (H has no per-request pool stats field).

Two additional size facts used below:
- 28 layers of AR `q,k,v,o,gate,up,down` BF16 weights = 2.625 GiB; the `KEEP_BF16='*.v,17.down,9.down,16.down'` set is 0.180 GiB, so the **165 INT8 modules' original BF16 `weight` tensors still resident for prefill = 2.445 GiB**.
- fused NAR weights (`qkv` = q+k+v, `gate_up` = gate+up for every layer) = **1.75 GiB** (0.4375 GiB qkv + 1.3125 GiB gate_up).

### 1.2 Why the pools leak (baseline line numbers = patched HEAD before this patch)

| Site | Baseline lines | Defect |
|---|---|---|
| `nar_fast.VelocityGraphPool` | 504–543 (max_shapes=8 at 507; shape check 518; miss fallback 536; factory 543) | dict holds up to 8 `_VelocityGraph` objects; each owns 28-layer `keys/values` (allocation in `SessionNAR.__init__` 173–176) plus graph state; line 536 constructs `SessionNAR` **without** `query_chunk_size` |
| `nar_fast._VelocityGraph` | 451–497 (capture 474–476; `solve` inherited from `SessionNAR` 275–289) | capture allocates its private graph pool and two full KV stacks; no close/evict path exists (`SessionNAR` has no close); graph object dies only with the process |
| `nar_fast.model_fused_nar_weights` | 114–128 | caches fused `(qkv, gate_up)` per layer on `model._yue2_fused_nar_weights` for process lifetime; every `SessionNAR`/`_VelocityGraph` holds `self.fused` (144 / 304) |
| `cuda_graph.GraphSessionPool` | 510–567 (`max_sessions_per_key=4` 519; acquire 530; release 550; default 567) | only per-`(branches, capacity)` bound; idle dict grows across buckets; no global total |
| `cuda_graph.GraphAR` | 148–150 KV `(branches, capacity, kv_heads, head_dim)`; close 467–476 | one session owns 28×K and 28×V allocations; capacity = max prefix + budget (a bucket multiple of 256); close is the only release |
| Session lifetime | `ar.py` 51–54 acquire (stored `yue2_session` at 94) → `nar.py` 175–184 finally `_release_session` 207–216; `sampling.py` 174–229 pooled path; `batched.py` 34–35, 323–330, 348–357 | session held across ABC+semantic+NAR, released only after NAR; pool keeps it idle as above |
| prefill BF16 originals | `int8_h128.py` 225–267 (`Int8H128Linear.forward`: fast path if `x.numel()==in_features`, else `F.linear(x, self.weight)`), loader 80–101 | all 165 original BF16 weights remain resident; **not modified by this patch** (see §8) |
| VAE / prefill peak | `vae.py` decode; `modeling_yue2.py` prefill | only instrumented, not optimized here |

If `SGLANG_YUE2_VELOCITY_GRAPH=1` (frozen v1.4 env) and H's keys are all distinct, the legacy pool is full after the first 8 requests and every later request would take the eager `SessionNAR` path at line 536 **without** the long-song query tile. This is a source-based inference (H's ledger does not record `yue2_nar_fast`); the probe must confirm from `nar_velocity_pool` counters. Under the candidate policy, a new shape evicts the previous graph and is captured again, so graph capture/replay counts and cost must be logged.

---

## 2. Environment knobs (all off unless the master gate is on)

| Env var | Default | Meaning |
|---|---|---|
| `SGLANG_YUE2_CAPACITY_24GB` | `0` | **master gate**; off ⇒ legacy pools/weight lifetime. Must be present in the server process env before start (the two default GraphSessionPool instances read it at import). |
| `SGLANG_YUE2_VELOCITY_GRAPH_SHAPES` | `1` | under gate: number of retained velocity graph shapes (capped to legacy max 8; `>=1`). Set 2+ only for diagnosis; it re-introduces the leak. |
| `SGLANG_YUE2_GRAPH_IDLE_SESSIONS` | `1` | under gate: total idle `GraphAR` sessions per `GraphSessionPool`, across all capacity buckets (`>=1`). |
| `SGLANG_YUE2_CAPACITY_FREE_NAR_FUSED` | `0` | opt-in stage-2: after NAR, evict idle velocity graphs, then drop fused NAR weights; next NAR rebuilds them and recaptures. |
| `SGLANG_YUE2_MEMORY_LOG` | = gate value | emit one `YuE2_MEM24GB` JSON line per stage; may also be set to `1` **without** the gate for a legacy baseline; `0` silences. |

These names must be added to the v1.4 environment allowlist / preflight / runtime fingerprint (with the gate value and sub-knob values) and the resulting policy recorded as a new `policy_id`; do not reuse H's runtime identity. Also update the validators so a legacy no-gate fingerprint cannot be mixed into the same ledger.

Recommended one-factor sequence for the probe: **C0** legacy (gate unset, `SGLANG_YUE2_MEMORY_LOG=1`) → **C1** `SGLANG_YUE2_CAPACITY_24GB=1` → **C2** C1 + `SGLANG_YUE2_CAPACITY_FREE_NAR_FUSED=1` (only if C1 is still tight).

---

## 3. Implementation (what the patch changes)

### 3.1 VelocityGraphPool — one active shape, safe eviction, query-tile fix

New module: `python/sglang/srt/models/yue2/capacity_24gb.py` (helpers, telemetry). `nar_fast.py` changes:

- **limit**: `VelocityGraphPool._limit()` → `velocity_graph_limit(self.max_shapes)` (nar_fast.py:622–623) = `min(legacy_max, SGLANG_YUE2_VELOCITY_GRAPH_SHAPES=1)` under the gate; legacy returns 8. Key is unchanged: `(int(ar_length), int(noise.shape[0]), query_chunk_size)` (nar_fast.py:627–628).
- **acquire flow** (`_acquire_capacity`, nar_fast.py:673–754):
  1. hit same key and graph not `in_use` → LRU-touch, `cuda_synchronize()`, `graph.load(...)` (copies borrowed AR KV + noise state buffer; same key ⇒ same ar/nar/tile ⇒ `query_tiles`, `cu_q`, `cu_k`, `nar_pos` stay valid); count `hits`.
  2. miss and existing graph(s) at limit → pop oldest (dict insertion order; LRU after touch), sync → `_dispose_velocity_graph` (synchronize → close graph + KV/state refs → `gc.collect` → `empty_cache`) → **then** capture a new `_VelocityGraph`; count `evictions`, `evicted_replays`, `captures`, `capture_seconds`.
  3. same-shape or victim graph `in_use==True` (another solve is in flight) → **never evict/share**; return `SessionNAR(..., query_chunk_size=query_chunk_size)` and count `busy_fallbacks`.
  4. capture raises → `SessionNAR(..., query_chunk_size=query_chunk_size)` as before (now with the right tile), count `capture_failures`/`fallbacks`.
- **in-use marker**: `_VelocityGraph.solve` (nar_fast.py:545–552) sets `in_use=True` around `super().solve(steps)`; `velocity()` increments `replay_count` (nar_fast.py:541) so `stats()['replays']` is real. `in_use` is only True while replays are queued; eviction additionally does a device synchronize first.
- **safe dispose** (`_dispose_velocity_graph`, nar_fast.py:574–594): `cuda_synchronize()` → log event → `graph.close()` (clears `graph`, `output_buf`, `state_buf`, `shifted_buf`, `fused`, `keys`, `values`, `query_tiles`, `cu_q/cu_k`, `nar_pos`, `pos_emb`; nar_fast.py:554–567) → `cuda_cleanup()` (`gc.collect(); torch.cuda.empty_cache()`). The old object is removed from the pool before disposal; no code holds it after `solve` returned.
- **query_chunk_size fallback fix**: `_acquire_legacy` now constructs the pool-full `SessionNAR` with `query_chunk_size=query_chunk_size` (nar_fast.py:637–671; baseline line 536 dropped it). The capture-failure fallback already passed it and still does. Tiling is numerically exact: every tile sees the complete K/V set with exact `cu_k` (baseline comment at nar_fast.py:233–234).
- **stats** (`stats()`, nar_fast.py:779–800): keeps old `shapes` key and adds `shape_count`, `max_shapes_effective`, `replays`, `hits`, `captures`, `capture_failures`, `capture_seconds`, `evictions`, `evicted_replays`, `busy_fallbacks`, `full_fallbacks`, `fallbacks`.

### 3.2 GraphSessionPool — total idle cap, evict before allocation, never live sessions

`cuda_graph.py` changes:

- **new constructor arg / field**: `total_idle_limit` (cuda_graph.py:549–555). Under the gate defaults to `graph_idle_session_limit(...) = SGLANG_YUE2_GRAPH_IDLE_SESSIONS` (default **1**); without the gate it is `None` → all legacy behaviour. Existing constructor calls remain compatible (`default_session_pool = GraphSessionPool()`, `default_batched_pool = GraphSessionPool(max_sessions_per_key=...)`).
- **acquire** (`cuda_graph.py:583–611`): same-key idle pop/reopen as before (capacity/budget formulas untouched: `capacity_for` = ceil((max prefix + max_tokens)/256)*256; `budget = capacity − max prefix`). If there is no same-key idle and any idle exists in another bucket ⇒ **pop and dispose all idle sessions before `GraphAR(model, prefixes, budget)`**. This is what turns “unbounded per bucket” into “one idle total, evicted before new allocation”. It never reads or alters `_idle` entries for a borrowed session (borrowed sessions are not in `_idle`).
- **release** (`cuda_graph.py:613–642`): with a total limit, the returned session itself counts: evict oldest idle (dict insertion order, FIFO per bucket) until `total_idle <= limit−1`, then append; `max_sessions_per_key` still applies. Double-release identity guard. Only idle sessions are ever evicted; a session still held for NAR cannot be in the victims list. Disposal is `cuda_synchronize()` → log → `session.close()` (clears captured graph + KV lists) → `gc.collect()` → `empty_cache()` (`_dispose_graph_session`, cuda_graph.py:516–532).
- **legacy path** (gate off): `total_idle_limit is None` skips all new blocks; `acquire` is the original logic; on the per-key overflow `release` takes the original `session.close()` (the new `_dispose_graph_session` is used only with the gate on, except `victims` is always empty without a total limit).
- **stats** adds `idle_total` and `total_idle_limit`; `live_sessions` semantics unchanged (monotonic created count).

**Two default pools caveat.** `default_session_pool` (single/CFG) and `default_batched_pool` (only when the scheduler delivers a batch ≥2) are separate instances; each gets its own total cap of 1. The frozen runner sends one request at a time (`run_wsb_full.py` loop), so in the intended BS=1/concurrency=1 service only `default_session_pool` is populated and process-wide idle = 1. If a probe does call `run_grouped_requests` with ≥2 requests, both pools can retain one idle session; for a strict process-wide bound also set `SGLANG_YUE2_BATCHED_AR=0` (or accept 1 per pool and record it in the policy).

### 3.3 Fused NAR weights (opt-in stage-2; NOT default)

`model_fused_nar_weights` (`nar_fast.py:123–138`) stays resident (1.75 GiB) in the default gate policy. We **do not** free it while a velocity graph that captured those tensor addresses is retained: the captured `F.linear` kernels read the `qkv` / `gate_up` weight pointers on replay (`SessionNAR.velocity`, nar_fast.py:233–308 (F.linear at 253)), so freeing them would be a use-after-free. Consequence: the earlier idea “captured graphs never read fused weights” is wrong; the patch encodes the opposite invariant (`_VelocityGraph` keeps `self.fused`; nar_fast.py:518–520).

`SGLANG_YUE2_CAPACITY_FREE_NAR_FUSED=1` (opt-in) → `release_fused_nar_weights(model)` (nar_fast.py:141–163), called after NAR in `nar.py` (186–188 and 107–108):
1. `default_velocity_pool.drop_all()` (nar_fast.py:756–777) evicts every idle graph with the same synchronized close/cleanup; if a graph is busy it leaves it and returns False (weights kept);
2. if `shape_count == 0`, set `model._yue2_fused_nar_weights = None`, `cuda_cleanup()`, log `nar_fused_weights_released`;
3. the next NAR request rebuilds fused weights via the identical `torch.cat` (nar_fast.py:123–138) and recaptures its velocity graph because the graph pool was emptied.

Cost: with this knob every NAR request recaptures its graph (no shape reuse across requests) and rebuilds 1.75 GiB. With the base gate (no fused free), a repeated same-shape request can hit the retained graph; H's unique-key set means captures are needed anyway. Decide with measured `capture_seconds`, total NAR wall and `after_nar_release` memory; keep C2 as a separate policy version if chosen.

### 3.4 Lightweight per-stage telemetry

`capacity_24gb.log_memory(stage, **extra)` emits (INFO, logger `sglang.srt.models.yue2.capacity_24gb`):

```
YuE2_MEM24GB {"event":"yue2_memory","stage":"after_nar","pid":123,"time":... , "cuda_available":true, "device_index":0, "allocated_mib":..., "reserved_mib":..., "max_allocated_mib":..., "max_reserved_mib":..., "mem_free_mib":..., "mem_total_mib":..., "host_rss_mib":..., "host_rss_peak_mib":..., "host_mem_available_mib":..., ...stage fields}
```

Fields come from `torch.cuda.memory_allocated / memory_reserved / max_memory_allocated / max_memory_reserved / mem_get_info` (capacity_24gb.py:116–142) plus `/proc/self/status` RSS/HWM and `/proc/meminfo` MemAvailable (96–113). Everything is wrapped so telemetry cannot fail a request. The worker resets peak stats per request (`gpu_worker.py` `reset_peak_memory_stats()`), so `max_*` is the request-scoped peak at that stage; we do not reset anything ourselves. Host RSS is included to help attribute WDDM shared memory spill (it is not a VRAM claim).

Call sites (post-patch):

| stage | site |
|---|---|
| `after_base_model_load`, `after_model_load`, `after_vae_load`, `after_load` | `srt/model_loader/yue2_loader.py:68,105,113,120` |
| `ar_stage_start`, `ar_session_acquired`, `after_ar` | `.../yue2/ar.py:43,57,88` |
| `after_abc`, `after_semantic` (step-graph and looped paths) | `srt/models/yue2/song.py:175,198,283,306` |
| `before_nar`, `after_nar`, `after_nar_release`, `after_session_release`, `after_nar_batched` | `.../yue2/nar.py:139,186,188,217,107` |
| `before_vae`, `after_vae_decode` | `.../yue2/vae.py:110,113` |
| `velocity_graph_captured` / `_capture_failed` / `_evicted`, `nar_fused_weights_built/released/kept`, `nar_velocity_pool`, `graph_session_evicted` | `nar_fast.py:583,735,746,137,158,162,848`; `cuda_graph.py:526` |

`nar_velocity_pool` is emitted after every fast-NAR solve and includes the whole `stats()` dict (shapes, hits, captures, evictions, fallbacks, replays, capture_seconds). `SGLANG_YUE2_MEMORY_LOG=1` while the gate is off gives the same telemetry for a legacy baseline; `=0` disables it.

### 3.5 Invariants / what is deliberately not changed

- No model weights, quantisation, precision, kernels, sampling order, seeds, noise, budgets or context limits are touched. `GraphAR.capacity_for`, reopen budget and `max_position_embeddings` checks are unchanged (cuda_graph.py:560–562 and `GraphAR.reopen` 484–513).
- `query_chunk_size` now reaches the fallback `SessionNAR` (and all tiles still see the complete K/V with exact `cu_k`; no key is dropped, order/bounds unchanged). It is claimed lossless by construction, but the probe must compare tokens/latents/PCM against gate-off before calling it bit-identical; if it differs, treat it as a new arithmetic path/fingerprint and do not merge with H.
- Rebuilding fused NAR weights uses the same `torch.cat` operands/order; no arithmetic change. Recapture uses the same warmup/capture sequence (2 warmup runs + capture; nar_fast.py:505–520).
- Default legacy env changes (gate unset): (a) the pool-full `SessionNAR` gets `query_chunk_size` (lossless fix; requested); (b) counters/`stats` fields added; (c) `log_memory` calls are no-ops, `release_fused_nar_weights` returns False immediately; (d) no eviction/limit/check changed; (e) legacy per-key overflow still calls plain `session.close()` (cuda_graph.py:638–642).
- Not handled here: the 2.445 GiB prefill BF16 originals, VAE workspace/prefill peak, allocator fragmentation (only `empty_cache` at eviction), and more than one concurrent request (the existing graph design is shared-buffer single-request; our `in_use` fallback is a safety net, not concurrency support).

---

## 4. Risks and mitigations

| Risk | Why | Mitigation / probe |
|---|---|---|
| More captures than H | H has 76 unique keys; with limit 1 every request captures one graph, whereas legacy after 8 shapes did eager SessionNAR (and lost tiling). Capture includes 2 warmups (~1 s each at H lengths) + capture. | `capture_seconds`, `captures`, `replays`, `yue2_nar_seconds` and `capture` logs; compare C1 vs C0. If capture cost is large, consider `VELOCITY_GRAPH_SHAPES=2` only as an explicit capacity trade-off. |
| `empty_cache` / synchronize cost and ROCm graph-pool release | each eviction synchronizes, gc, empty_cache; HIP graph private pools might not return all reserved memory. | record allocated/reserved/mem_free around `velocity_graph_evicted` and before/after next capture; check reserved after release remains at a plateau. |
| Use-after-free of fused weights | graph replay bakes weight addresses | `_VelocityGraph` keeps `fused`; `release_fused_nar_weights` only clears after `drop_all` returns shape_count 0; never enabled without `SGLANG_YUE2_CAPACITY_FREE_NAR_FUSED=1`; add a CUDA error/memcheck check in probe (watch for `invalid memory access`). |
| Concurrent request hits shared graph/session state | pre-existing design assumption was serial | velocity: `in_use` ⇒ SessionNAR fallback, never evict/share; session pool: only idle evicted; keep BS=1/concurrency=1. Do not infer concurrency safety. |
| Two pools each idle 1 | class is per-instance | serial runner only uses `default_session_pool` (see §3.2 caveat); for strict single idle set `SGLANG_YUE2_BATCHED_AR=0` or record two-pool policy. |
| Query tile change alters numeric path on fallback | exact tiling is lossless by intent, but assert it | fixed prompt/seed gate-off vs gate-on: compare token IDs, latent checksums, PCM24 hash; if any difference, stop and declare new arithmetic version. |
| Telemetry overhead / WDDM `mem_get_info` stalls | ~10 snapshots/request | default one JSON line/stage; can set `SGLANG_YUE2_MEMORY_LOG=0`; measure wall before/after; mem_get_info is a single driver query. |
| Gate env not present at process start | `GraphSessionPool` reads gate at instance construction (import) | add to launch env before server start, confirm from runtime identity and `stats()['total_idle_limit']`; `velocity_graph_limit` is read per call. |
| Patch interaction with Q 0002 flash-float helpers | separate files | patch touches only yue2 model/pipeline/loader files; Q0002 paths are orthogonal; verify in the actual v1.4 tree. |
| WDDM shared memory / reporting | `mem_get_info` is HIP-visible free/total; Windows shared use may exceed 24 GB | record Windows dedicated/shared separately (existing receipt schema); never call shared spill “pure 24 GB residency”. |

---

## 5. What to measure in the real service (capacity probe, not the 384 denominator)

All probe traffic is a separate ledger; one GPU lock; wait for the previous worker to exit and VRAM to fall before changing mode. Suggested minimal sequence: (C0) legacy with `SGLANG_YUE2_MEMORY_LOG=1`, gate unset → (C1) `SGLANG_YUE2_CAPACITY_24GB=1` → (C2) `+SGLANG_YUE2_CAPACITY_FREE_NAR_FUSED=1` if needed. Prefer C1 for the formal policy unless measured evidence forces C2.

### 5.1 Per-request data to collect

From the server log (parse after `YuE2_MEM24GB `): all stages listed in §3.4; expect the order `after_load → ar_stage_start → ar_session_acquired → after_abc → after_semantic → after_ar → before_nar → (velocity_graph_captured|_capture_failed|_evicted|nar_fused_weights_*) → nar_velocity_pool → after_session_release → after_nar → after_nar_release → before_vae → after_vae_decode`.
From the response: `peak_memory_mb` (torch peak reserved; worker resets per request), `peak_vram_bytes` (sampler), timings (`yue2_timing`, `yue2_stage_seconds`). From the out-of-band Windows sampler: dedicated/shared GPU counters, system RAM, page file, other processes. These must never be conflated (see mission §4.1).

### 5.2 Concrete assertions / observations

1. **Bounded retention**: after every request `nar_velocity_pool.shape_count <= 1`; before a new capture with a different key, log shows `velocity_graph_evicted` then `velocity_graph_captured`; `evictions == captures − retained − ...` consistent; `fallbacks==0` unless `capture_fails` (record traceback/reason).
2. **No leak across 8+ sequential requests**: use `after_session_release` allocated/reserved/mem_free (and `after_vae_decode`); fit linear slope over requests 4–8 (or 3–8). Target: slope ≈ 0 and peak plateau; H's `peak_memory_mb` rose ~0.3 GiB/request on average. Also check `torch.cuda.memory_allocated()` at the same stage returns to baseline after eviction/release.
3. **Cold first request vs steady state**: fresh process → request 1; then same-shape repeat (e.g. same prompt/seed twice; expect `hits` +1 only if the key is exactly equal, no evict/capture); short→long→short sequence (p115 ~66 s → p086/p118 ~300 s → p059 ~237 s); at least 8 consecutive real requests including p164, p086, p118, p035. Record hit/capture/eviction/fallback/replay counts and `capture_seconds` at each.
4. **Peak attribution**: compare per-stage `max_allocated_mib` deltas vs loaded baseline; identify whether NAR fused+capture, AR prefill, or VAE dominates. If total peaks exceed 24 GiB, check Windows shared counters and say so; don't report as pure 24 GB.
5. **Fused NAR opt-in (C2)**: expect `nar_fused_weights_released` with `dropped_velocity_graphs=1`, `nar_velocity_pool.shape_count=0` after NAR, `after_nar_release` allocated lower by ≈1.75 GiB (plus graph KV), next request `nar_fused_weights_built` and a capture; compare `capture_seconds`/wall/NAR time and verify no CUDA invalid-address errors. If the savings do not justify recapture, stay at C1.
6. **Numerical guard** (same fixed prompt/seed, C0 vs C1, ideally also C2): compare `yue2_semantic_ids`, latent tensor hash, WAV FLOAT bytes/PCM24 hash. Query-tile fallback is the only arithmetic-adjacent delta; any mismatch invalidates “lossless” and requires a new version + re-qualification.
7. **Warmup**: warmup requests traverse the same stages; tag/log them separately via the runner and do not count them in the 384 denominator. Record post-warmup baseline separately from cold start.
8. **Legacy control**: run ~8 requests with gate off and memory logs on to confirm growth reproduces (or record that H's growth was not reproduced) before trusting the capacity claim. If gate off `total_idle_limit` is None and `max_shapes_effective` is 8, the legacy baseline is intact.

### 5.3 Suggested acceptance thresholds (to freeze after the probe)

- no OOM/timeout across the 8-request sequence and the 4 shape-transition cases;
- after warmup, `after_session_release` `reserved_mib` linear slope over last 5 requests within ±100 MiB/request (choose a threshold from measured noise); peak at most `min(observed C0 peak, 24 GiB dedicated + declared shared)`;
- exactly ≤1 retained graph/session; `busy_fallbacks==0`; `full_fallbacks==0`; capture failure count recorded;
- C0 vs C1 fixed-input token/latent/PCM equality (or declared new arithmetic).

---

## 6. Rollback

- **Runtime rollback (preferred):** remove `SGLANG_YUE2_CAPACITY_24GB` (and optional knobs), restart the server; `total_idle_limit=None`, `velocity_graph_limit=8`, fused weights stay resident, telemetry no-ops — legacy H-style pools return. No on-disk state is written by the patch. Keep the policy/evidence record; don't merge C1/C2 ledger rows into C0.
- **Code rollback:** `cd capacity_src && git apply -R 24gb_memory_controls.patch` (or `patch -R -p1 < 24gb_memory_controls.patch`) on the patched baseline; the baseline is `git HEAD` there. (The working tree is staged in git; reset with `git reset --hard HEAD` if you also want to drop the candidate commit-less edits.)
- Rollback triggers: any numeric mismatch on fixed input, CUDA invalid-address error, capture cost making `yue2_nar_seconds` clearly worse than C0, or peak not reduced. Fall back to gate-off while keeping the evidence.

---

## 7. Change inventory and validation evidence

Patch (9 paths): `python/sglang/srt/models/yue2/capacity_24gb.py` (new, 186 lines); `nar_fast.py` (+269/−…); `cuda_graph.py` (+94/−…); `song.py` (+5); `srt/model_loader/yue2_loader.py` (+8/−1); `multimodal_gen/.../yue2/ar.py` (+7), `nar.py` (+10), `vae.py` (+5); `test/registered/unit/models/test_yue2_capacity_24gb.py` (new, 440 lines).

Validation done here (CPU only, no GPU):
- `python3 -m py_compile` on all touched files: OK; `git diff --check`: clean.
- `python3 -m unittest discover -s test/registered/unit/models -p 'test_yue2_capacity_24gb.py'`: **17 tests pass** (stub torch; torch is not installed in the system Python at the time of writing). Covers env gating, legacy 8-shape behavior and pool-full `query_chunk_size` forwarding, capacity 1-shape eviction + sync/gc calls, busy-graph fallback, capture-failure fallback, fused-release opt-in/graph-first/busy-safety, session total-idle=1, evict-before-alloc, reuse, borrowed-session safety, per-key legacy cap, telemetry record fields.
- Patch application check: fresh copy of `audit_src/sglang_ref` → Q `0001` → `patch -p1 < 24gb_memory_controls.patch` succeeded; resulting tree is `diff -qr`-identical to `capacity_src` (excluding `.git`, `__pycache__`, patch file); the 17 tests pass in that fresh tree too.

Not yet done: any real GPU execution, service peak numbers, token/latent equality probe, runtime-fingerprint update, allowlist/preflight edits (owned by lead / other teammates), `policy_id` freeze. The estimates in §1 are source arithmetic from H's ledger and are not a measurement of the candidate.

---

## 8. Deliberately deferred: prefill BF16 originals and other savings

**Prefill BF16 originals (2.445 GiB) — NOT implemented.** `Int8H128Linear.forward` uses `self.weight` (BF16) whenever `x.numel() != in_features` (int8_h128.py:253–267). That covers prefill (seq_len >1) and reference-NAR `_prefill` (`layer.self_attn.project_qkv`, nar.py:183–204); the fast NAR path uses separate NAR weights and the AR decode graph uses `_qw`. A safe stage would need to offload only after AR prefill+capture, reload before every prefill and before any reference-NAR fallback, and prove no captured kernel holds those addresses (CFG branches=2 takes the BF16 `_decode` path because `x.numel()=2·hidden`; `step_eager` single-branch is int8). That is a larger, separately-fingerprinted change; do not enable it in the same step as C1. Measure whether C1's pool fixes already remove growth and leave headroom.
**Other deferred items:** VAE workspace/prefill peak compression (only logged here), allocator fragmentation tuning beyond eviction `empty_cache`, pipeline/process-level offload, Q3O placement (separate task).
