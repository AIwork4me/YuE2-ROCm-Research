# QUICKSTART

Public checkpoint: data commit `a99d84e2da4b06c0e0fd3aab83b52be26c484ab6` on branch
`validation/yue2-int8-blog-w7900` (Draft PR #55), root
`research/yue2-int8-blog/qualification-v1.1/`.

## Verify from public files only (CPU)

```bash
cd research/yue2-int8-blog/qualification-v1.1
python3 -m pytest tests -q
python3 scripts/validate_public.py --mode PARTIAL
python3 analysis/recompute_from_public.py --mode PARTIAL
# FINAL modes must fail closed on the current partial 768/3072/3840 denominators:
python3 scripts/validate_public.py --mode FINAL || true
python3 analysis/recompute_from_public.py --mode FINAL || true
python3 analysis/bootstrap_paired.py --scoring-root evidence/scoring --out analysis/bootstrap_results.json
python3 analysis/analyze_wsb_quality.py --root . --out analysis/quality_summary.json
python3 analysis/build_r2_performance.py --root . --out evidence/performance/r2_performance_report.json
```

## Resume experiments on the W7900D host

```bash
export YUE2_QUAL_STATE=/path/to/state
bash run_all.sh status
bash resume.sh mechanism   # 93-slot A/R/B with hash-validated skip
bash resume.sh wsb         # 768-slot WSB generator, durable per-slot ledger
bash resume.sh score       # frozen wsb_eval + projection/selection
bash run_all.sh publish --force  # serial publisher, retry, remote readback
```

Single supervisor entry: `bash run_all.sh all` starts the serial publisher daemon and runs
stages; interrupted WSB slots are reconciled from committed `public_record.json` and pending
publish requests replay from the durable local outbox.

Runtime paths are supplied via environment variables (`MODEL_ROOT`,
`INT8_LINK_ROOT`, `SGLANG_REPO`, `FLASH_FLOAT_REPO`, `TORCH_EXTENSIONS_DIR`,
`WSB_EVAL_ROOT`); no host-specific path is public.

## Rebuild / inspect evidence

- `evidence/shards/shard_index.json` -> immutable per-batch JSONL with hashes.
- `evidence/generation/runs.jsonl` -> deterministic view from shards.
- `evidence/scoring/*` -> candidate, selected and coverage tables (missing=PENDING).
- `evidence/kernel/` -> rocprofv3 A/R/B summaries + full gzip event exports.
- `evidence/vae/` -> V0/V1/V2 selection and parity evidence.
- `evidence/isa/` -> source/static ISA/dispatch/executed-opcode verification, exact-symbol
  disassembly, registry-load traces and independent signed INT8 WMMA probe
  (`python3 scripts/inspect_int8_isa.py LLVM_OBJDUMP AMDGPU_ELF EXACT_SYMBOL`).
- `evidence/performance/r2_performance_report.json` + `layer_bench.json` -> BF16/R/B
  single-kernel, full-linear, AR, end-to-end and paired full-song performance.
- `blog/CLAIMS.csv` + `blog/CITATIONS.md` -> D-pinned claim ledger and links.
