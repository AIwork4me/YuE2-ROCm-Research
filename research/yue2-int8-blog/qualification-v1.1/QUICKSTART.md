# QUICKSTART

Public checkpoint: data commit `abf9a3c09e1a4c6dbf46f73d8254a25571c2348f` on branch
`validation/yue2-int8-blog-w7900` (Draft PR #55), root
`research/yue2-int8-blog/qualification-v1.1/`.

## Verify from public files only (CPU)

```bash
cd research/yue2-int8-blog/qualification-v1.1
python3 analysis/recompute_from_public.py --mode PARTIAL
python3 scripts/validate_public.py --mode PARTIAL
python3 -m pytest tests -q
python3 analysis/bootstrap_paired.py --scoring-root evidence/scoring --out analysis/bootstrap_results.json
python3 analysis/analyze_wsb_quality.py --root . --out analysis/quality_summary.json
```

## Resume experiments on the W7900D host

```bash
export YUE2_QUAL_STATE=/path/to/state
bash run_all.sh status
bash resume.sh mechanism   # 93-slot A/R/B with hash-validated skip
bash resume.sh wsb         # 768-slot WSB generator, durable per-slot ledger
bash resume.sh score       # frozen wsb_eval + projection/selection
```

Runtime paths are supplied via environment variables (`MODEL_ROOT`,
`INT8_LINK_ROOT`, `SGLANG_REPO`, `FLASH_FLOAT_REPO`, `TORCH_EXTENSIONS_DIR`,
`WSB_EVAL_ROOT`); no host-specific path is public.

## Rebuild / inspect evidence

- `evidence/shards/shard_index.json` -> immutable per-batch JSONL with hashes.
- `evidence/generation/runs.jsonl` -> deterministic view from shards.
- `evidence/scoring/*` -> candidate, selected and coverage tables (missing=PENDING).
- `evidence/kernel/` -> rocprofv3 A/R/B summaries + full gzip event exports.
- `evidence/vae/` -> V0/V1/V2 selection and parity evidence.
- `blog/CLAIMS.csv` + `blog/CITATIONS.md` -> D-pinned claim ledger and links.
