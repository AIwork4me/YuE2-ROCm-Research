# F08 — HIP Graph production path independent recomputation (v1.6)

Status: **PASS (inherited v1.5 instrumented worker evidence, independently recomputed from raw events)**. No production INT8/VAE/execution change was adopted when this report was written; therefore the v1.5 graph session remains the applicable production-path evidence. If F03/B2 or VAE production changes are adopted, this section must be re-run.

## Inputs
- [Public graph export](analysis/f02/raw/graph_replay_events_instrumented.jsonl.gz) with 45,284 events. See [field mapping and public digest](PUBLIC_REVIEW_ZH.md). Original capture, sha256 `fd94fa63c88916b1c1cbed42baff2bab1ee2785f3ecfc2dbccb8413a48c67831`
- `GRAPH_REQUEST_RECONCILIATION.csv`: 19 rows, sha256 `d1cc04a30cfbe7c6354b804ba8397ff2bd432e283440aa1b75cdc8d5f7fa2e5e`
- Raw hook digest: `c090b684376cacebe5de712f186507e1109d9152eaf111f6a3206725fdb9b7cb`; worker pid 567494 (recorded in events).
- This is a **source-level in-worker hook**, not a device-side hardware counter and not a rocprof trace.

## Warmup-excluded reconciliation (independently recomputed)
| quantity | all events | of which f02_warmup | excluding warmup |
|---|---:|---:|---:|
| instrumented requests | 19 | 1 | 18 |
| AR step-graph replays | 43701 | 1154 | 42547 |
| NAR velocity-graph replays | 1216 | 64 | 1152 |

These exactly reproduce the v1.5 headline after excluding the warmup request: **18 requests, 42,547 AR replays, 1,152 NAR replays**. The all-in instrumented totals are 19 requests / 43,701 AR replay events / 1,216 NAR replay events.

Per-request AR accounting: 19/19 rows have `reconciliation_ok=true`; sum(observed)=sum(expected)=43,701. Per-request request_end counts equal raw event counts for AR, NAR and topk (0 mismatches).

## Graph / sampler / ISA-adjacent checks
- AR graph captures: 8 (`ar_step_graph`), NAR velocity graph captures: 9; recaptures: 0; graph evictions: 15.
- Path: `ar_path=step_graph` 19/19; no looped fallback path events. The per-request `eager_fallback_events` column sums to 0.
- Cache acquisition results: {"miss": 8, "capture": 9, "hit": 21} (counts are graph-cache events, not requests).
- topk_call: 51/51 on `fused_small_k`; scopes = 24 capture_warmup+graph_sampler, 19 eager_first_sample+graph_sampler, 8 capture_body+graph_sampler. This matches 19 eager first samples + 3 warmups + 1 body per AR capture: 19+24+8=51.
- Topk call shape: rows=1,width=184832,k=100,k_pad=512,kernel_sorted=true; no fallback path.
- Phase split AR (all): abc 9814, transition 53, semantic 33834. Excl warmup: abc 9687, transition 50, semantic 32810.
- Coverage in the 19-request matrix (1 warmup, 18 non-warmup): 8 consecutive-stability requests; 4 shape switches; one fixed short; one full Chinese; one full English; one long song; two trace probes (capture+eager).
- Static ISA (separate B1 evidence): 16 `v_dot4_i32_i8` instructions per GEMV kernel; dynamic per-instruction execution count was NOT measured; no WMMA claim. Device audit for B1 separately proves 1,556,610 GEMV launches over the 9434 replayed steps and 1,028,306 quant launches.
- VAE: V1 FAST is inherited production setting; this F08 recompute did not re-run VAE; F04 timing/identity covers VAE.

## Limits
- Hook-level evidence only (not hardware performance counters / rocprof). The CPU-only torch.profiler trace from v1.5 is not used as kernel evidence.
- The per-instruction dynamic DOT4 count is unmeasured; only static ISA count (16) and device-side kernel launch/block counts are measured.
- These numbers are from the inherited v1.5 instrumented worker run; they were independently re-tallied from raw event JSONL in v1.6. No new v1.6 instrumented worker was run because no production path change was adopted.
