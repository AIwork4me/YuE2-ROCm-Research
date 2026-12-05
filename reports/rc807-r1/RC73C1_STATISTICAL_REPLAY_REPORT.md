# RC73C1_STATISTICAL_REPLAY_REPORT (RC807-R.1 R1-03.3)

## Toolchain migration

`scripts/rc73c1_statistics.py` — the versioned corrected-paired-bootstrap
module from PR #31 (mission/rc73-c1-physical-scientific-closure) — is
transferred EXACT_TRANSFER (blob-identical) into the clean integration
candidate and executed against the authorized local paired data.

Reviewed issues from the mission checklist:
- fixed local host paths: none in the module (paths are CLI arguments);
  the C11 compose drivers carried absolute paths and stay local-only.
- duplicate candidate rows: the module rejects duplicate IDs fail-closed
  (`duplicate candidate row`).
- prompt roster completeness: enforced (192 prompts, one selected candidate
  per prompt, `expected one selected ID per prompt (192)`).
- illegal or mismatched candidate IDs: enforced by ID-level official
  selection keys.
- unverified input identities: the module verifies frozen aggregates
  fail-closed before reporting (means, flips, mean delta, historical
  interval replay).
- output overwrites of historical files: outputs are exclusive-create
  (`'x'` mode) in the module; this replay wrote to a NEW path.
- confidence-interval description: corrected P2.5/P97.5 two-sided 95%
  percentile interval; the historical boots[49]/boots[9750] interval is
  explicitly documented as approximately P0.5/P97.5 (a ~97% central
  interval) — never described as central.

## Replay result (Q3O paired task, authorized local data)

Inputs: frozen selected-192 manifest
(`/data/yue2/rc71/eval_full/rc7_1_selected_192_manifest.json`), legacy 30 s
judge receipts (`/data/yue2/rc71/eval_full/q3o`), corrected full-length
receipts (`/data/yue2/rc72/q3o_corrected`).

- Frozen aggregates verified: legacy mean 4.363322203, corrected mean
  4.699323629, flips 73/14/105, mean delta 0.336001425, historical
  asymmetric interval replayed bit-exactly — ALL reproduced.
- Corrected 95% percentile CI (P2.5/P97.5): see
  `C11_Q3O_REPLAY_R807R1.json` (`corrected_ci95_percentile`), consistent
  with the historical 20k confirmation [0.221899, 0.458204].
- Historical 20k/100k bootstrap confirmations: preserved (no rerun needed;
  the 10k replay reproduces the same distribution statistics).

## PER paired task

BLOCKED_MISSING_SOURCE: the exact 384-row RC5.1 CSV input
(`per_corrected_vllm` column) consumed by the historical C11 run was not
located as a standalone file in the authorized stores within this session's
budget. The PER paired statistics and their corrected intervals remain
preserved as historical receipts (RC73C1_SCIENCE_NUMERIC.json); no new PER
bootstrap claim is made tonight. (The Q3O replay above exercises the same
module's full verification path.)
