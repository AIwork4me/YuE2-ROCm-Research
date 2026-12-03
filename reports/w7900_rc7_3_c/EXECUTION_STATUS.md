# RC7.3-C — scoped execution / governance closure candidate

Baseline: 59c349d8fde27bc715b280fcd18a43b1061a3783 (PR #26). All prior reports and scripts remain unchanged.

- C00: Git-tree identity lock for 35 historical report/code blobs. This is NOT the 83,390 on-host raw-file rehash.
- C01: versioned percentile bootstrap fixes the 0.5% lower-tail bug; PER difference sign corrected. Historical scores and asymmetric intervals are preserved. Corrected numerical intervals BLOCKED until the licensed 192-pair receipt set and full 384-row PER files are available. No synthetic CI replaces them.
- C02/C03: conservative successor ledger distinguishes historical attestation from fresh PASS. Evidence is pinned to the frozen Git tree. Local approval JSON never confers PASS. Exact-HEAD CI can be checked against live GitHub workflow/job records, requiring both named jobs. All unresolved gates block READY. No owner scope waiver is inferred. This is deliberately conservative: fine-grained physical semantic revalidation and authenticated approval ingestion remain follow-up work.
- C04: public repository rights clearance BLOCKED; owner/legal review must resolve five historical blobs and historical report window. No content reproduced here; no history rewrite or visibility changes. 
- C05: fixed checkout and prerequisite boundary below. Independent from-scratch installation remains blocked on a distributable bundle and dependency locks/wheels; copied-cache install is not independent.
- C06: upstream source comparison completed: v4.57.6 lacks the explicit audio truncation override, while v5.23.0 and main set truncation=False. Old issue not submitted to avoid duplicate reporting. Current-version CPU runtime regression remains NOT_RUN; see C06_UPSTREAM_SOURCE_REVIEW.md.
- C07/C08: second host/independent operator and official CUDA comparison NOT_RUN; existing RC7.2 reproduction package remains the starting point.
- C09: no merge or tag. Candidate PR only; exact-HEAD CI and rights/approval gates still required.

## Recalculate on authorized original host
First run the frozen verifier using the original manifest, then:
```bash
python3 scripts/rc73c_statistics.py \
  --manifest /data/yue2/rc71/eval_full/rc7_1_selected_192_manifest.json \
  --legacy /data/yue2/rc71/eval_full/q3o \
  --corrected /data/yue2/rc72/q3o_corrected \
  --per-a /tmp/opencode/rc6.1-audit/reports/w7900_rc5/rc5_1/07_PER_BEFORE_AFTER.csv \
  --per-b /data/yue2/rc71/eval_full/per_full/rows.jsonl \
  --out /data/yue2/rc73/corrected_statistics.json
```
If the historical PER CSV is no longer present, recover its hash-matching licensed copy; do not invent rows. Keep raw data outside public Git. The script refuses mismatched historical aggregates, duplicate candidates and output overwrites. It verifies arithmetic, not independent audio identity.

## Fixed historical checkout
```bash
git clone https://github.com/AIwork4me/YuE2-ROCm-Research.git rc73b
git -C rc73b checkout --detach 59c349d8fde27bc715b280fcd18a43b1061a3783
test "$(git -C rc73b rev-parse HEAD)" = "59c349d8fde27bc715b280fcd18a43b1061a3783"
```
To reproduce B05's exact source checkout use `2f0b0b9b2bfa92e04ac425b7afba72ae75159be8` instead. For the evaluator, obtain the licensed WildSongBench bundle 2026.09.09.2, the four complete freeze files and original/reconstructed wheel hashes from B05, and verify model identities before installation. B05 records historical paths, not a complete distributable lock. Do not claim cold-start independent installation until a second operator executes it.

## Gate execution
```bash
python3 -m pytest tests/test_rc73c_governance.py -q
python3 scripts/rc73c_governance.py --live-ci --out /tmp/rc73c-gates.json
```
The gate command intentionally exits 1 while blocked. Historical tests continue to exercise historical behavior; do not confuse those with the successor policy.
