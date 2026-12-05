# RC807-R CPU reconciliation tools

These are clean successor implementations, not a claim of physical reanalysis.

1. `scripts/rc807r_atomic_quarantine.py`: Linux renameat2(RENAME_NOREPLACE) and
   per-slot flock lease. The lease must span the entire worker execution,
   including quarantine, creation, generation, verification and promotion.
   Existing RC806 GEN_WORKER is NOT integrated on main; this is a tested
   building block for its next clean integration. A trusted parent and
   cooperating workers are mandatory. No Windows physical claim.
2. `scripts/rc74x_perf02_analyze.py`: replacement for hardcoded-token analyzer.
   Supply authorized trace JSON, raw receipt JSON and a manifest with exact
   SHA256s, arm/request identities, receipt_fields paths (arrays of keys),
   agent_id, verified trace-clock request window and window provenance.
   Example command: python3 scripts/rc74x_perf02_analyze.py --manifest MANIFEST
   --trace RAW_TRACE --receipt RAW_RECEIPT --out NEW_OUTPUT. Large traces use
   ijson, if legally available locally. Interval union separates overlap,
   internal gaps and edge idle. A supplied window still requires review;
   no device/copy activity or hardware-counter claim.
3. `scripts/rc74x_song04_final.py`: normalized attempt ledger with original
   plan roster; each row binds raw receipt path/SHA, slot, attempt, seed,
   status, exact duration_seconds, abc_eos, semantic_eos, truncated,
   server_inference_seconds and client_e2e_seconds (null for absent).
   Example: python3 scripts/rc74x_song04_final.py --plan PLAN --attempts
   NORMALIZED_JSONL --out NEW_OUTPUT. The normalization itself requires
   authorized local source-field review. Full cost stays null on missing
   rows/timings; all registered slots remain denominators. No raw text output.
   This does not restore missing 14 historical timing receipts.

Synthetic CPU tests run through the existing public evidence test entry.
They exercise actual Linux no-clobber syscall collision and cross-process
lease, trace overlap, arm identity, missing duration slots and duplicate
attempts. Original W7900 raw trace/receipt runs and full worker integration
remain NOT_RUN until authorized source access. No GPU allocation needed.
