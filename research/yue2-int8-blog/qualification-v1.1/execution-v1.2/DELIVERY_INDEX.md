# Delivery Index (execution-v1.2)

## Live execution state

| Artifact | Path |
|---|---|
| Live progress (Beijing time, stage, GPU, ETA) | [`../LIVE_PROGRESS.md`](../LIVE_PROGRESS.md) |
| Machine-readable campaign state | [`../CAMPAIGN_STATE.json`](../CAMPAIGN_STATE.json) |
| Failure ledger (append-only, sanitized) | [`../FAILURE_LEDGER.jsonl`](../FAILURE_LEDGER.jsonl) |
| Recovery log | [`../RECOVERY_LOG.md`](../RECOVERY_LOG.md) |
| Supervisor runtime snapshot | [`RUNTIME_STATE.json`](RUNTIME_STATE.json) |
| Status / scoreboard | [`../STATUS.json`](../STATUS.json) · [`../SCOREBOARD.md`](../SCOREBOARD.md) · [`../SCOREBOARD.csv`](../SCOREBOARD.csv) |

## Control tools

| Tool | Path |
|---|---|
| Long-running scheduler/supervisor | `scripts/full_campaign_supervisor.py` |
| Detached start | `scripts/start_full_campaign.sh` |
| One-command resume | `scripts/resume_full_campaign.sh` |
| Status | `scripts/full_campaign_status.sh` |
| Generation runner (bounded slot batches) | `scripts/run_wsb_full.py` |
| Scoring orchestrator | `scripts/score_and_collect.py` |
| Publisher + remote readback | `scripts/publisher.py` · `scripts/publish_shard.py` |
| Live progress refresher | `scripts/full_campaign_supervisor.py --write-progress` |

## Scientific evidence (existing frozen directories kept)

- Generation ledger/shards: `evidence/generation/`, `evidence/shards/`
- Scoring tables: `evidence/scoring/`
- Performance: `evidence/performance/`
- ISA/WMMA: `evidence/isa/` (static DOT4=16, formal path WMMA used=False)
- VAE: `evidence/vae/`
- Protocol and preregistration: `protocol/`
- Analysis: `analysis/`
- Reports/blog: `blog/`, `FINAL_REPORT_ZH.md`, `FINAL_VERDICT.json`

## Final acceptance checklist (all must be verified from remote evidence)

- [ ] 768/768 formal generation
- [ ] 384/384 A/B candidate pairs
- [ ] 3072/3072 native ASR repeats
- [ ] 768/768 PER, SongBench, MuQ-MuLan, AllMusicCaps, Q3O
- [ ] 3840/3840 valid extended candidate metrics
- [ ] 192/192 selected per arm (1920/1920 selected metrics)
- [ ] Full performance statistics + full quality statistics + non-inferiority
- [ ] Complete raw evidence + GitHub remote readback receipts
- [ ] Independent clean-directory recomputation
- [ ] Every failure has explicit disposition
- [ ] Chinese technical report + English AMD blog material + figures/data
- [ ] SHA-pinned citations for every quantitative claim
