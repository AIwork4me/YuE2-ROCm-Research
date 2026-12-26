# INCIDENTS — v1.4 (non-formal/negative observations)

## INC-001 — non-WSB original listening probe stalled in NAR (aborted, excluded)

- **When:** 2026-12-25T01:24–01:35Z (UTC), after 6 formal candidates completed and supervisor paused.
- **What:** `probe_p0.py --tag listening1` on an **original, non-WSB** prompt (`state-v14/inputs/listening_song.json`, seed 840101, ABC≤4096 / semantic≤9000, ODE32) started a fresh server. After 55.4 s server ready and AR finished (ABC 1867 tokens; semantic 4278 tokens; AR stage 104.5 s), the log reached `before_nar` (frames 4278) and `nar_fused_weights_built` (allocated 11,998.7 MiB), then produced no further log for >9 min while the worker held ~1.9 CPU cores; no `velocity_graph_captured` / capture_failed line appeared. Windows dedicated counter read unexpectedly low (~0.8 GiB, committed 16.42 GiB) during this time.
- **Action:** aborted own process group; incident excluded from all WSB denominators; **not** a formal slot, not scored, not a listening deliverable. Formal `run_wsb_full` path uses one warmup before candidates; this listening probe had no run_wsb_full warmup, and the interaction (first long shape after fresh server without warmup) is an **unresolved stability question**. Do not generalize to formal 384 results; do not hide this event.
- **Evidence:** `state-v14/probes/listening1/server/server.log` (private), `state-v14/listening1_incident.json`. Formal 6/6 valid records are unaffected.
- **Follow-up:** retry listening using the formal warmup+server pathway if time; investigate capture/fallback counters and timing for long first requests without warmup. Our formal pair c0/c1 both had a warmup and succeeded.


## INC-002 — block-1 exhaustion produced a no-progress isolation loop (fixed, no data loss)

- **When:** 2026-12-25T04:42:15–04:50:52Z (after 32 block-1 B candidates completed).
- **What:** the supervisor selected next pending slots from block 2 (p151...) but the formal wrapper still hard-coded --only-block 1; run_wsb_full.py therefore found an empty pending set in block 1 and returned 0 after preflight in ~10 s. The supervisor counted this as no-progress, isolated 34 block-2 slots (17 pairs), and looped. No GPU generation happened; no candidate/ledger row was created and no fabricated data exists.
- **Fix:** wrapper reads YUE2_ONLY_BLOCK (default 0 = no filter); supervisor passes the block number of the batch in env. False blocked_slots were cleared; no_progress reset to 0; supervisor restarted. First block-2 batch (p151) then logged [start] WSB block=2 arm=B pending=2 and ran normally.
- **Evidence:** state-v14/supervisor/supervisor_stdout.log around 04:42–04:52; ops/probes/formal_auto_20261225T044215Z.log (only preflight PASS + FORMAL_RC=0); post-fix formal_auto_20261225T045151Z.log ([start] WSB block=2). This is an operational scheduler bug, not a model/numerics result. Budget/hash/protocol/freeze unchanged; no formal record was altered.


## INC-003 — p021 VAE decode stalled >20 min; batch aborted for retry

- **When:** 2026-12-25T13:17:15–13:44:37Z (Round 22).
- **What:** batch p021_c0/c1 reached before_vae (frames=6246, core_frames=1024, halo=16, fast_path=true) at 13:22:25 and then made no observable progress for ~22 min while scheduler CPU stayed ~120%. MEM24GB last line was before_vae (allocated 14185.7 MiB, max_reserved 15036.0). Windows at the time: dedicated 22.68 GiB, shared 1.12 GiB, committed 25.63 GiB, host free 2.14 GiB, free virtual 0.82 GiB (memory pressure). No error line appeared. Normal VAE decode for similar lengths was seconds.
- **Action:** supervisor SIGTERM (graceful stop) at 13:44:37; it could not reap the scheduler within 30 s, so scheduler PID 427665 was TERM→KILL; it became defunct and GPU should be freed. No candidate/ledger row was created; completed count remains 120. Last batch has rc=-15, added=[].
- **Status:** unresolved; retry p021 pair after confirming GPU memory baseline. If it repeats, block p021 slots and record a capacity/VAE limitation. This is a real stability finding, not a scored result. Do not count p021 in denominators.

- **Retry 13:45:12–13:53:32Z:** same p021 pair reached before_vae again and stalled >2min without finishing (elapsed 486.8s, stage before_vae); aborted a second time. Added B_p021_c0/c1 to blocked_slots and continued with next pending block-4 pair. Treat p021 as unresolved VAE/capacity failure (not in denominators); report missing coverage honestly.

- **Leak discovered 14:02Z:** after the aborted p021 batch, sglang_entry server processes from both p021 attempts (427523, 428747) remained alive in their own sessions (not reaped by supervisor group kill); old server held the port and log. p088 was falsely observed as before_vae because health requests went to the old server. Cleanup killed all sglang_entry/scheduler processes (GPU returned to dedicated 0.73 GiB), restarted, and p088 then completed normally in ~7 min (2 candidates, scored). Lesson: after an aborted batch, always verify/terminate sglang_entry server sessions before resume. p021 itself still needs a clean retry (blocked for now); do not treat the polluted retry as evidence.


## INC-004 — B_p185_c0 before_vae stall at 10:21–10:33Z; slot blocked, c1 tried separately

- **When:** 2026-12-26T10:18:29Z batch p185 started; c0 entered before_vae at 10:21:35Z, then no progress >12 min, elapsed >898 s, allocated 13407.1 MiB, max_reserved 14064.0 MiB, scheduler ~124% CPU.
- **Action:** aborted supervisor 10:33:45Z, terminated leaked sglang_entry + scheduler leftovers (consistent with INC-003), added B_p185_c0 to blocked_slots. Initial mistaken block of B_p185_c1 was corrected. Resumed 10:34:07Z with batch ['B_p185_c1', 'B_p138_c0'] because p185 pair is now split; p185_c1 can still be attempted and p138_c0 fills the batch.
- **Status:** unresolved VAE stability issue, like p021. p185 pair may remain incomplete until c0 retried cleanly; do not fabricate its score. This is a real limitation.


## INC-003 / INC-004 resolution — 2026-12-26T20:19–20:31Z

- After the remaining normal slots brought completed to 381, blocked_slots was cleared and generation was restarted on a clean state.
- The **B_p021_c0/c1** pair completed at 20:28:34Z and **B_p185_c0** completed at 20:31:51Z, while B_p185_c1 had already completed at 10:42Z after the c0 stall.
- Final ledger: **384 unique slots, 192 complete prompt pairs**. Both previously blocked slots succeeded on one clean retry; no further blocked slots remain. The earlier before_vae stalls were not reproduced on the clean restart.
- This is a resolution of INC-003/004, not an erasure: original stalls and cleanup remain documented above.
