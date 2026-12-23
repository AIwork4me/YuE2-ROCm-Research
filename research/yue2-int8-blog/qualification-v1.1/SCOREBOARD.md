# Scoreboard (provisional until all formal slots close)

No formal score exists yet. `PENDING` is used instead of zero. This table is
updated from immutable shards in `evidence/shards/`.

| Arm | Generated / 384 | ASR repeated / 1536 | Selected / 192 | PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---:|---:|---:|---|---|---|---|---|
| A (BF16) | 0 | 0 | 0 | PENDING | PENDING | PENDING | PENDING | PENDING |
| B (INT8 fused) | 0 | 0 | 0 | PENDING | PENDING | PENDING | PENDING | PENDING |

Extended all-candidate denominators: 5 metrics × 768 = 3,840. Selected
denominator: 5 × 384 = 1,920. Per-song recompute entry point:
`analysis/recompute_from_public.py`.

Generation ledger: 0/768 formal slots; mechanism 0/93; failures 0; retries 0.
Last verified remote commit: PENDING. ETA: pending first shard throughput.
