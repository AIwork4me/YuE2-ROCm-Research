# Q3O 24 GB capacity RCA — YuE2 INT8 1.5 (RX 7900 XTX / WSL2)

**Postscript (2026-12-27T02:38:51Z):** the user cancelled all Q3O-related work due to insufficient VRAM. `Q3O_FULL_PASS` = **CANCELLED_BY_USER** (FINAL_ACCEPTANCE gate_status: `CANCELLED`); Q3O 0/384; evidence archived; no zero-fill; no further Q3O work. This capacity RCA is retained as archived evidence.

Author: q3o (F07). Status: capacity analysis + measured feasibility probe, 2026-12-27.
All paths below are under `Q = .../qualification-v1.1`; `E = Q/execution-v1.5/rx7900xtx-final-qualification`,
`D = Q/execution-v1.4/rx7900xtx-wsl2-int8-only`, `H = Q/execution-v1.3/rocm101-int8-only`.

## 1. Question and frozen constraints

Q3O judge = `Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695` (bf16, thinker-only,
`enable_audio_output=False`), 384 candidate audio inputs from `state-v14/wsb/evaluation_inputs_B.jsonl`.
Unchanged: model weights/dtype (bf16), sdpa attention, audio preprocessing (`pad_to_hop_length`,
full audio, no truncation), deterministic top-k routing (stable sort), greedy decoding max_tokens=1024,
eos 151645, and all frozen scoring math (`vendor/wsb_q3o.py`, weights, key worker).
Only *placement* (which weights live where and how they are moved) is in scope.

v1.4 verdict: `Q3O_24GB_PLACEMENT_NOT_FEASIBLE_WITH_FROZEN_ENGINE` (`D/analysis/Q3O_24GB_CAPACITY_PROBE.md`).
This RCA re-derives that arithmetic from the current, measured state and evaluates the remaining exact options.

## 2. Locked model arithmetic (config.json -> thinker_config.text_config)

| quantity | value | formula |
|---|---:|---|
| layers | 48 | `num_hidden_layers` |
| hidden / moe_intermediate | 2048 / 768 | |
| experts (top-k) | 128 (8) | |
| heads / KV heads / head_dim | 32 / 4 / 128 | |
| vocab | 152,064 | |
| audio tower | 32 enc layers, d_model 1280, ffn 5120, downsample 480 | `audio_tower_bytes = 1,259,520,000` |
| **one expert** | **9,437,184 B = 9.00 MiB** | `3*2048*768*2` |
| **one expert layer** | **1,207,959,552 B = 1.125 GiB** | `128 * 3 * 2048 * 768 * 2` |
| one layer dense (q/k/v/o + qk norm + router gate) | 38,273,536 B = 0.03565 GiB | `(2048*4096 + 2*2048*512 + 4096*2048 + 256 + 2048*128)*2` |
| all 48 dense | 1,837,129,728 B = 1.711 GiB | |
| embed + lm_head | 1,245,708,288 B = 1.160 GiB | `2*152064*2048*2` |
| **thinker weights total** | **62,324,416,512 B = 58.04 GiB** | 48 expert layers + dense + vocab + audio |
| talker / code2wav | not instantiated | `enable_audio_output=False`; `has_talker=False` |

## 3. Measured host / VRAM baseline (this session, all GPU jobs released)

- `torch.cuda.mem_get_info()`: free **25,208,197,120 B = 23.48 GiB**; total 25,728,102,400 B = 23.96 GiB.
  (v1.4 probe saw free 24,973,443,072 B = 23.26 GiB; both give the same planner integer, 13.)
- Host: MemTotal 24,607,700 kB = **23.47 GiB**; MemAvailable 21.8–23.8 GiB (page cache counted reclaimable);
  SwapTotal 16 GiB; `ulimit -l` default soft=hard **65,536 kB (64 MiB)**.
- `sudo -n` is available. Under `sudo -n prlimit --memlock=unlimited:unlimited`, `torch.empty(..., pin_memory=True)`
  succeeded for 16, 32, 48, 64, 96, 128, 256, 512, 1024, 2048 MiB (probe: `analysis/q3o/q3o_bandwidth_probe.json`).
  So memlock is not the hard blocker once raised; **host RAM capacity** is.
- NVMe: `dd iflag=direct` 500 MiB → 1.9 GB/s (0.271 s). WSL ext4 has 675 GiB free.

## 4. Frozen planner result at measured free VRAM

`plan_placement(cfg, free, 'hybrid', reserve=4 GiB)` (the frozen planner in D/scripts/q3o_rocm_engine.py):

```
budget = free - reserve - vocab - 48*dense - audio
       = 25,208,197,120 - 4,294,967,296 - 1,245,708,288 - 1,837,129,728 - 1,259,520,000
       = 16,570,871,808 B  -> /1,207,959,552 = 13.72 -> resident = 13, streamed = 35
```

| item | bytes | GiB |
|---|---:|---:|
| resident expert layers (13) | 15,703,474,176 | 14.62 |
| streamed expert layers (35) | 42,278,584,320 | **39.38** |
| all-layer dense | 1,837,129,728 | 1.711 |
| embed+lm_head | 1,245,708,288 | 1.160 |
| audio tower | 1,259,520,000 | 1.173 |
| stage MLP (35 × 9.44 MB) + stage_buf (35 × 9.44 MB) | 660,602,880 | 0.615 |
| **GPU total for hybrid@13 (excl. activations)** | **20,706,837,504** | **19.28** |

Peak above weights measured on the 48 GB reference (H, 384 songs): weights+stages 42.55 GiB,
`vram_peak_alloc_gib` min 43.10 / median 43.96 / max 44.86 → **0.55–2.31 GiB** above weights (median 1.41).
Applying that to the 24 GB plan: expected peak **19.8–21.6 GiB**, i.e. 1.9–3.7 GiB margin against 23.48 GiB free.
14 resident layers would be 20.41 GiB weights → 20.96–22.72 GiB peak (margin 0.76–2.52 GiB; risky at the
longest 360 s prompts). 15 resident would need 21.53 + 2.31 = 23.84 GiB → does not fit. The frozen 13/35
plan therefore fits VRAM; the blocker is only how the **35 streamed expert layers (39.38 GiB)** are stored.

## 5. Why both stock modes fail (re-confirmed, unchanged from v1.4)

- **stock hybrid**: `_install_hybrid` materialises all 35 streamed layers' experts into one
  `pin_memory=True` buffer per expert → **42,278,584,320 B pinned** (39.38 GiB). MemTotal is 23.47 GiB
  and the default memlock is 64 MiB. Even after raising memlock it cannot fit in RAM; raises
  `CUDA error: out of memory`/host OOM before any scoring. Not feasible.
- **stock layered**: `from_pretrained(device_map=...)` leaves CPU-mapped layers to be materialised lazily
  (RCA-H1); even if it did not, 35 whole CPU layers ≈ 39.38 GiB + dense > 23.47 GiB RAM, and per decode
  token a layered forward would touch all 35 CPU layers (≈ 40.5 GiB/token) → unusable.
- **raising memlock alone does not fix it**: 39.38 GiB pinned > 23.47 GiB RAM (and > RAM+swap working room).

## 6. New measurements that bound any local path

`analysis/q3o/q3o_bandwidth_probe.json`, `analysis/q3o/` disk probes (all via metrics venv, gfx1100):

| operation | measurement | rate |
|---|---:|---:|
| pageable H2D, 9.44 MB expert copy (sync each) | 1.50 ms | **6.29 GB/s** |
| pageable H2D, 9.44 MB, 60 queued | 1.44 ms | 6.56 GB/s |
| pageable H2D, 128 MB single | 13.9 ms | 9.67 GB/s |
| pinned H2D, 9.44 MB (after `prlimit` memlock=unlimited) | 0.46 ms | **20.51 GB/s** |
| pinned H2D, 9.44 MB queued | 0.42 ms | 22.29 GB/s |
| cold safetensors `get_tensor` of one 9.44 MB expert | 24 ms | 388 MB/s |
| cold mmap scan of one streamed layer (128 experts = 1.208 GB, no madvise) | 1.358 s | **891 MB/s** |
| cold mmap scan with `MADV_RANDOM` | 25.39 s | 47.6 MB/s (18.7× worse — do NOT use) |
| warm layer scan | 0.03–0.10 s | 12–42 GB/s |
| page cache observed | Cached 17.8–22.7 GB | ~18–20 GB usable during a run |

Key implication: a disk-backed hybrid can *exist* without the 39.38 GiB pinned buffer (mmap over the 15
existing shards, page-cache bounded; no new copy of the weights), but its throughput is governed by page
cache capacity (~18–20 GiB of a 39.38 GiB footprint → ~45–50% nominal hit) and ~0.9 GB/s cold read.
`MADV_RANDOM` must be left off (measured 18.7× slower); sequential readahead is what makes 891 MB/s possible.

## 7. Options evaluated

| option | memory arithmetic | time implications | verdict |
|---|---|---|---|
| A1 stock hybrid (frozen) | 39.38 GiB pinned vs 23.47 GiB RAM / 64 MiB memlock | — | **NOT FEASIBLE** (v1.4 verdict stands) |
| A2 stock layered | ~40.5 GiB CPU weights; 40.5 GiB/token | — | **NOT FEASIBLE** |
| A3 disk-backed hybrid (`HYBRID_DISK`): 13 resident layers, 35 layers mmap-streamed on demand, no pinned store | GPU 19.28 GiB + peak 0.55–2.31 → 19.8–21.6 vs 23.48; host anon ~3–5 GiB; page cache ≤ ~20 GiB; 0 pinned | per token 2.64 GB streamed; cold layer scan 891 MB/s. Optimistic (all page-cache hits, pageable copy): 0.42 s/token → ~4 min/song → ~25 h; with ~50% misses ~8–9 min/song → ~50 h | **the only local exact path**; memory fits, time is the open question (probe in §8) |
| A4 A3 + pinned staging ring (raise memlock; ≤64 MiB ring) | same footprint; H2D 20.5 vs 6.3 GB/s | optimistic 0.13 s/token streaming → ~2–3 min/song → 11–16 h if page-cache hit; misses dominate | preferred implementation if A3 is pursued |
| A5 A3/A4 + GPU expert LRU / hot-expert cache (e.g. ~1900 experts, 16.7 GiB) | takes VRAM from resident layers; only helps if routing is skewed / temporally local | unknown without routing statistics; could cut streamed bytes several-fold | optional optimisation, needs measurement; placement-only change |
| A6 14 resident layers (reserve 2.5 GiB) | 20.41 GiB weights → 20.96–22.72 GiB peak (0.76–2.52 GiB margin) | saves only 1.125 GiB of 42.3 GiB stream (2.7%) | marginal, riskier; not worth it |
| A7 raise WSL RAM via .wslconfig | host has 34 GB total; needs `wsl --shutdown` (kills all sessions); even 30 GB cannot hold 39.38 GiB pinned | page-cache hit improves somewhat | not autonomous; no decisive fix; needs lead/user approval and would disrupt all agents |
| A8 CPU expert compute instead of H2D | avoids copies | CPU bf16 matmul is a different op/kernel → numerics not guaranteed; violates same-op-order contract | rejected (not exact) |
| A9 swap-backed CPU expert store | 39.38 GiB in RAM+swap (23.47+16=39.47 GiB, no room left) | swap IO ~disk speed | strictly worse than A3 |
| B external authorised 48 GB+ Linux node (W7900D as v1.3, or other) | fits (v1.3 ran 34/14 hybrid, peak 44.86 GiB) | v1.3 measured 6.33 h for 384 | **recommended if available**; spec in Q3O_EXECUTION_PLAN.json |


## 7b. Quantified alternatives (can smarter placement shrink the 39.38 GiB host side?)

Expert-weight VRAM budget = 23.48 − 4.044 fixed (dense 1.711 + vocab 1.160 + audio 1.173) = 19.44 GiB,
minus activation peak A (H measured 0.55–2.31 GiB above weights, median 1.41) and stage overhead.

1. **More resident layers.** Frozen planner has 35 per-layer stage MLPs + stage_buf = 0.615 GiB.
   Sharing ONE stage MLP + ONE stage_buf across all streamed layers (calls are sequential) cuts that
   to ~0.018 GiB. Ceiling then: A=1.41 → (23.48−4.044−1.41)/1.125 = 16.0 layers; worst A=2.31 →
   15.2 layers. Safe choice 14–15. Each extra resident layer removes 1.125 GiB from the host set and
   8×9.44 MB = 75.5 MB per decode token (2.7%). 13→15: 2.64 → 2.49 GB/token (−5.6%) — marginal.
2. **Pinned ring + prefetch / double buffering.** Pageable H2D is 1.50 ms / 9.44 MB (6.29 GB/s);
   pinned is 0.46 ms (20.5 GB/s). The default 64 MiB memlock already allows a 48 MiB pinned ring
   (no sudo needed). H2D alone would drop from 0.42 s to 0.13 s/token IF every read were warm.
   But the CPU side (mmap → ring) still pays the page-cache/disk cost, so this does not fix misses.
3. **GPU expert LRU / static hot-expert cache.** A decode token requests 48×8 = 384 distinct
   (layer, expert) pairs = 3.62 GB if nothing is resident; 13 whole resident layers cover 104 of
   them → 280 loads = 2.64 GB. A global expert cache uses the same VRAM as 13 layers → C ≈ 1900–2050
   experts of 6144 (31–33%). With hit rate h: streamed bytes/token = 384·(1−h)·9.44 MB.
   - uniform i.i.d. routing: h ≈ C/6144 ≈ 0.32 → 2.44 GB/token (almost no gain vs 2.64);
   - h=0.5 → 1.81 GB/token; h=0.7 → 1.09 GB/token; h=0.9 → 0.36 GB/token.
   Whether h ≫ 0.32 requires the routing distribution (expert load skew + temporal locality), which
   H never recorded. A probe can record per-layer selected-expert counts (no arithmetic change) and
   simulate LRU hit rates before committing. This is the only lever with large potential upside.
4. **Shrink the host footprint itself.** The footprint is (48−k)·1.125 GiB = 39.38 GiB at k=13.
   To fit the ~18–20 GiB page-cache budget one needs k≈30 resident layers = 33.8 GiB VRAM —
   impossible on 24 GB. Compression / precision change is forbidden, so there is no other way to
   shrink the 39.38 GiB set.
5. **Raise WSL RAM.** Host has 34 GB; changing `.wslconfig` needs `wsl --shutdown` (disruptive) and
   even 30 GB WSL RAM only lifts page-cache coverage from ~45–50% to ~65%. 39.38 GiB pinned still
   does not fit. Not attempted (needs lead/user approval and a full-session restart).

Bottom line: extra resident layers or a pinned ring give at most a 2–3× transport improvement; the
missing piece is routing skew, i.e. whether an expert cache can cut the 2.64 GB/token substantially.
With the uniform-routing null model the cache is a wash; only measurement of a routing trace can
decide it. No exact placement can remove the 39.38 GiB page-cache shortfall on this host.

## 8. Feasibility probe (this session)

Full receipt: `Q3O_PLACEMENT_VERIFICATION.json`; logs: `logs/q3o/`.

### 8.1 Load test — PASS (job `q3o-load-test`, 22:23:41–22:25:01Z, rc=0)

`Qwen3OmniMoeForConditionalGeneration.from_pretrained(..., dtype=bfloat16, attn_implementation='sdpa',`
`low_cpu_mem_usage=True, enable_audio_output=False, device_map=<frozen planner 13 resident / 35 cpu>)`
**loaded successfully**: 76.0 s; free VRAM 23.477 → **5.838 GiB**; torch allocated 17.46 GiB / reserved 17.52 GiB;
VmHWM 9.46 GiB (9,922,616 kB); VmSwap 0. Streamed layers stay on **meta** (`layers.47.mlp.experts.0`,
`layers.47.self_attn.q_proj`, `layers.47.mlp.gate` = meta; layer 0 = cuda).
This corrects the v1.4 design assumption that stock `from_pretrained` materialises the 35 CPU layers:
it does not (transformers 4.57.6 + accelerate leave them meta, as H's RCA-H1 noted). The sole blocker
for stock hybrid is then `_install_hybrid`'s 39.38 GiB `pin_memory=True` expert store.

### 8.2 Disk expert store self-test — PASS (CPU only)

`scripts/q3o_rocm_engine_v15.py::DiskExpertStore`: 4,480 experts (35 layers × 128) indexed from the
existing 15 shards' safetensors headers; all three pieces per expert are 3×2048×768 = 9,437,184 B.
Values of 4 sampled experts across 12 tensors read through the mmap+frombuffer path are bit-equal
(`torch.equal`) to `safe_open(...).get_tensor(...)`.

### 8.3 Single-audio disk-hybrid probe — status

`scripts/q3o_single_v15.py` is queued as `q3o-single-probe` (B_p020_c1; v1.3 value 3.888888888888889,
generated_tokens=156, prompt_tokens=2078; same-source-audio H reference). It runs the frozen
`PaperQ3OScorer.score` path on the new engine and records time, VRAM, host RAM, tokens and a
read-only routing trace. The shared GPU lock is FIFO and other F02/F04/F05/F06 measurements hold it.

Attempt 1 acquired the lock 22:50:44Z and failed after 4 s at an environment gate, before any model load:
the flash_attn 2.8.3 admission stub (`__version__='2.8.3'`) had no `__spec__`, so transformers'
`is_flash_attn_2_available()` → `importlib.util.find_spec('flash_attn')` raised `ValueError: flash_attn.__spec__ is None`.
Fixed by giving the stub an `importlib.machinery.ModuleSpec`; `from transformers import
Qwen3OmniMoeForConditionalGeneration` and `is_flash_attn_2_available()` now work with the stub.
`q3o-single-probe` was re-queued at 22:51:30Z, then its waiter was pre-empted at ~22:59:50Z for a
higher-priority job (f10_smoke_1024); the F07 time-box ended at 23:00Z. The probe therefore remains
**UNRUN** (attempt 1 failed at the import gate; attempt 2 never executed). A post-probe hook
(`scripts/q3o_after_probe.py`) is wired into the queued runner: if the probe is run later (only if a
GPU slot becomes free and budget allows) it writes `analysis/q3o/q3o_single_B_p020_c1.json` and updates
`Q3O_PLACEMENT_VERIFICATION.json` with the equivalence checks.
End-to-end numeric equivalence is therefore **NOT YET VERIFIED** in this RCA revision.
(Failed attempt logged in `FAILURE_LEDGER.jsonl`.)

## 9. Verdict

- Stock frozen engine on 24 GB: **NOT FEASIBLE** (39.38 GiB pinned host experts; v1.4 verdict stands).
- New facts (v1.5): the 13/35 layered load itself works on 24 GB (76 s, 17.46 GiB GPU, 9.46 GiB host HWM),
  and a disk-backed replacement for the pinned store (`HYBRID_DISK`, mmap over existing shards) is
  implemented and value-exact at the tensor level. Its end-to-end numeric equivalence and throughput
  were not verified by the single-audio probe before the user cancelled all Q3O work.
- Expected full-384 time on this host if the disk path works: ~15–50 h (optimistic all-warm-bound 4.2–13.6 h
  for the 2.64 GB/token streaming alone, plus disk misses); not practical for the session. The v1.3 48 GB
  reference did 384/384 in 6.33 h.
- Q3O stays **0/384, CANCELLED_BY_USER** (user decision 2026-12-27, insufficient VRAM); no zero-fill, no substitute model, no precision/format change, no W7900D
  numbers borrowed as RX 7900 XTX results. `Q3O_FULL_PASS` = **CANCELLED_BY_USER** (FINAL_ACCEPTANCE gate_status: `CANCELLED`). No further Q3O work; evidence archived.
- Resource that would enable full 384: a ≥48 GB VRAM Linux/ROCm node (proven v1.3 route, 6.33 h);
  or, on this 24 GB GPU, ≥~45–50 GiB host RAM + memlock ≥40 GiB for the stock pinned hybrid (~16 h).
  A 48 GB VRAM node is the only practical route. No authorised external node exists (lead-confirmed).

## 10. References

- `D/analysis/Q3O_24GB_CAPACITY_PROBE.md`, `D/analysis/q3o_capacity_probe_24gb.json` (v1.4 predecessor)
- `D/scripts/q3o_rocm_engine.py`, `D/scripts/q3o_rocm_runner.py` (frozen engine/runner)
- H `metric_results_B.jsonl` Q3O rows (384): timing/token reference for the 48 GB path
- `E/analysis/q3o/q3o_bandwidth_probe.json`, `E/analysis/q3o/q3o_disk_probe*.py` outputs
- `E/Q3O_EXECUTION_PLAN.json`, `E/Q3O_AUDIO_TRANSFER_MANIFEST.csv`, `E/Q3O_COVERAGE.json`