# B03.1 — RED Count Discrepancy Adjudication (14 vs 15)

**Question:** the RC7.2 narrative RCA (`reports/w7900_rc7_2/01_MUTATION_FRAMEWORK_RCA.md`)
lists **14** harness-exception cases among the withdrawn RC7.1 20/20 result, while
the machine-readable RED summary records **15** exception-based detections.
The mission requires an explicit successor adjudication, not an invented one.

## Evidence examined (both preserved byte-untouched)

1. **RC7.1 original machine-readable record** —
   `1a028fb:reports/w7900_rc7_1/13_INDEPENDENT_AUDIT_AND_MUTATION_RESULTS.json`
   (historical Git blob, PR #22 lineage): 20 mutations, `detected=true` for all
   20; **15** carry `"mutation raised: <Exception>"` evidence.
2. **RC7.2 RED re-run record** —
   `/data/yue2/rc72/experiments/m1_red_reproduction.json` ("Re-running the
   RC7.1 harness as-is reproduces the recorded result exactly"): 20/20
   detected; **15** exception-based, with the identical mutation-ID set.
3. **RC7.2 narrative RCA** — §2 lists exception cases grouped by defect:
   D01 FileNotFoundError: M01/M03/M08/M09/M17/M20 (6);
   D02 TypeError Path/dict: M02/M14 (2);
   D03 TypeError list-index: M04/M12/M18 (3);
   D04/D05 OSError filename-too-long: M15/M19 (2);
   D06/D07 FileNotFoundError request.json: M10 (1).
   Sum = **14**.

## Adjudication

- The two machine-readable records agree exactly: **15 exception-based
  detections**, identical IDs, identical exception classes. They are two
  executions (original + RED re-run) of the same harness on the same host with
  the same result — **not different populations**.
- The narrative's D01 group omits **`M13_tamper_selected_192`**, which both
  machine-readable records show as
  `mutation raised: FileNotFoundError(2, 'No such file or directory')` — the
  same class as the D01 group. Including it yields 6+1+2+3+2+1 = **15**.
- Therefore the 14-vs-15 difference is a **reporting error in the RC7.2
  narrative prose** (an undercounted defect-group listing), not a data
  discrepancy and not an additional non-exception false detection. The
  non-exception "detections" remain 5 (M05/M06/M07/M11/M16), of which M07's
  evidence was itself a copy artifact (D08) and all five were indistinguishable
  from the 384-problem pristine baseline (D09) — as the RCA already states.

## Successor verdict

**RED_COUNT_ADJUDICATED: narrative undercount; machine-readable 15 is
authoritative; M13_tamper_selected_202/`M13_tamper_selected_192` is the
omitted case.** Both original records are preserved unmodified; no historical
file was edited. The RC7.2 mutation framework itself (31/31 KILLED with
expected codes, pristine PASS, original untouched) is unaffected by this
prose error and was independently re-validated by full re-execution in
`B03_MUTATION_EXECUTION_MATRIX.json`.
