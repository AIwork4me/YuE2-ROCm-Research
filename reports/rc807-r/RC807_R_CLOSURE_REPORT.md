# RC807-R scoped closure and evidence review

The clean successor chain begins at the original main (7fbe30ff5e31d9d18144afec832d45e19abd4fe6 is the #30 source, NOT the clean parent; initial main was 667f40725d2692a4c52e9dafaa43aade65e7d475). #38–#40 were merged after exact-head CPU CI. This fourth candidate adds numeric-only RC806 and RC7.3-C.1 projections and the machine-readable remaining-gate ledger. No original PR head has been merged, rewritten, deleted or closed.

## RC806 historical admission (recomputed from published summary)

- performance-rc7: 4 requests, server aggregate RTF 0.852481, client aggregate RTF 1.014483; source rows report dual EOS, ODE32, no truncation. No matched-trajectory speedup claim.
- reference: 4 requests, server aggregate RTF 1.886661, client aggregate RTF 2.043997; source rows report dual EOS, ODE32, no truncation. No matched-trajectory speedup claim.
- Historical frozen entries: 83390/83390, 0 modified/missing/errors as reported; not a fresh filesystem rehash.
- The 11 historical behavior checks are preserved in scope. The new Linux no-clobber and cross-process lease primitive passed CPU CI but has NOT been integrated into the original worker. Do not label RC806 fully integrated.

## RC7.3-C.1 scientific evidence

- 192 Q3O pairs: mean paired effect 0.336001, 20k CI [0.221899033, 0.458203654], 100k CI [0.221432004, 0.457336]; same-audio scoring difference, not CUDA equivalence.
- PER paired delta -0.001223400, 20k CI [-0.015516826, 0.010193063]; includes zero. No detectable difference is NOT an equivalence proof. Official historical micro PER 13498/155111 = 8.702155%.
- Old P0.5/P97.5 interval was asymmetric with approximately 97% mass, not a central interval. This does not change the corrected P2.5/P97.5 conclusion.
- Single-audio processor receipts confirm 355s retained on 5.17.0/5.24.0 and 30s on legacy 4.57.6.
- NEW C15 ERRATUM: arm_C_524 raw synthetic-case receipt does NOT support the report's default multiple-audio 6000-frame claim. Default returns ValueError (one placeholder vs two audio inputs); explicit truncation flags return only 3000 frames in the recorded test. This is a reproducer/input-contract discrepancy, not proof of a new upstream defect. Empty input on this arm raises RuntimeError, not the report's ValueError. No current-version multi-audio qualification claim; rerun with matched placeholder count before upgrading. No new GPU judge inference.
- G57 and RC75 remain blocked/not ready.

## Remaining integration

R00–R09 exact scoped statuses in RC807_R_GATE_LEDGER.json. The original #30–#37 branches still contain untransferred assets and/or historical rights risk. Do not close them on the basis of these projections. No historical purge, rights clearance, GPU retest, complete integrated dual-platform regression, or release acceptance is claimed.
