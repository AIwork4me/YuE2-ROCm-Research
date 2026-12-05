# ENV_DATA_LOSS_INCIDENT — Mandatory Failure RCA (2026-12-05 continuation session)

## Incident

Between the prior agent session (ended ~2026-12-05T02:30Z, all work executed
against `/data/yue2`) and the continuation session (started
2026-12-05T13:12Z), the `/data` mount became empty. Every experiment raw
receipt, model, runtime, and evaluator asset under `/data/yue2` is lost from
this host's current view.

## Reproduce / evidence

- `ls /data` → empty (2026-12-05T13:05Z).
- All prior-session scripts reference `/data/yue2/...` paths
  (scripts/rc74p2_perf203_server_ab.py:21-37,
  scripts/rc807r1_r102_song_audit.py:21-23,
  scripts/rc74_cause2_counterfactual.py OUT/SMOKE/MODEL).
- Remote `origin/main` still at 97f8bbe; local branch holds the only
  surviving copies of the prior session's committed evidence.
- Surviving artifacts: the full git working tree (committed reports, scripts,
  patches), `reports/rc74p2/MATCHED_AB_SCOREBOARD.json` (untracked at
  discovery, sealed this session), `armA_state_20261116T1145Z.tar.gz`
  (7.67 GB, WSB campaign state incl. per-song result.json/plan.json),
  `armB_full_20261119T015756Z/` (48 WSB wavs).

## Root cause classification

- Confirmed proximate blocker: storage mount loss (infrastructure-level;
  not reproducible or diagnosable from inside this container — no mount
  table entry, no eviction log accessible).
- Unverified hypothesis (NOT established): volume lifecycle/lease expiry
  between container sessions. No in-container evidence to confirm or refute.

## Impact and disposition

| Asset | Status | Disposition |
|---|---|---|
| A0/B3 raw GPU traces (~10 GB) | LOST | R1-01 raw re-computation impossible; committed summaries remain the evidence of record |
| song04_ab 22 attempt dirs | LOST | R1-02 raw receipts impossible to re-derive; committed SONG_PROTOCOL_DEVIATION_REPORT.md numbers remain evidence of record |
| YuE2-3B / VAE weights, SGLang runtime, JIT caches | LOST | Full-runtime A/B, natural-song generation, five-metric pilot NOT executable this session |
| Frozen evaluator bundle (WSB metrics) | LOST | Q3O/SongBench/MuLan/AMC/PER evaluation NOT executable |
| F02 cause-02 receipts | LOST | CAUSE.2 first-divergence localization BLOCKED |
| Prior-session A/B raw per-request dirs | LOST | MATCHED_AB_SCOREBOARD.json (sealed copy) is the surviving receipt |

## Positive control (what was done about it)

1. Immediate inventory + SHA-level preservation of everything surviving
   (this incident report + MATCHED_AB_ANALYSIS.md provenance binding).
2. Independent physical re-verification of every claim that is
   environment-independent (torch-only): topk graph admission, GEMV rows
   mechanism, fused-shape numerics — all re-verified PASS on the fresh
   environment (see reports/rc74p2/GRAPH_SAFE_TOPK_READMISSION_20261205.json,
   reports/rc74p2/GEMV_ROWS1_STANDALONE_REVERIFICATION.json).
3. Self-contained CPU regressions re-run (worker concurrency 12/12, public
   evidence guard PASS).
4. Claims that cannot be re-verified are marked as resting on committed
   summaries only — no verdict was upgraded on the basis of lost raw data.

## Recovery path (for the owner)

- Restore/mount the /data volume (or its backup) to re-enable: five-metric
  B4 pilot, CAUSE.2 first-divergence, R1-01/R1-02 raw re-computation.
- If the volume is unrecoverable: re-acquire official YuE2 weights + rebuild
  the SGLang runtime from patches/rc74p2-0001 + upstream; regenerate B3/B4
  baselines before any quality claim.
