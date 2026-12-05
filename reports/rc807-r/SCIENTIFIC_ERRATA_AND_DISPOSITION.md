# RC807-R — clean research evidence transfer and scientific errata

This candidate is based on 1fa9827ba939aab97bb5146dbb5da9a9395b8fb9 (guard fix #38 merged). It has no #30–#37 parents. It transfers only explicit numeric/hash allowlists from published receipts. Original source blobs are not copied; Git history is not rewritten. Data-rights disposition for original objects remains open. This is a **partial research evidence integration**, not a full RC806/RC7.3-C.1 runtime integration or a product release.

## CPU recomputation

- G03: 8 distinct candidate IDs, 32 repeat rows, 4 manifest-selected IDs; all selected/edit-count ratios rechecked. Unselected micro PER = 8.454030%; selected macro = 6.870137%; selected micro = 7.651134%. Five-metric historical pilot retained, no new evaluator execution.
- CAUSE: A0 2/151, B0 21/151; matched batch comparison and historical control agree. Single pair only; G30 remains PARTIAL, no first-flip or reverse intervention.
- PERF: published A0 6360 steps, B3 5314 steps. Re-normalized published aggregate kernel times, including B3 GEMV 8394.62 us/token instead of 7014 us/token. These are arithmetic on published summaries, not raw GPU trace reanalysis. Summed kernel time/window is not busy interval union; physical memory bandwidth not measured. The model is dense; 6x prior roofline assumption rejected, 1.7x is a conditional engineering estimate. Fast NAR 1.008x remains negative, not a qualified runtime.
- SONG: 22 attempt rows / 8 registered slots; 40s 1/4 first and 1/4 any; 180s 0/4 first and 2/4 any. 180s group has 12 attempts vs plan max_total_requests=10 (protocol deviation; disclose, do not erase). Timing coverage 8/22; 873.79s is partial, not total cost. 3x is attempts per slot, not E2E cost. CSV semantic EOS is not proof of both EOS; raw receipts needed. Full-song retry is not ABC-only re-planning. 32.1s observation invalidates historical 41.5s floor; no 95% qualification.
- EVAL: frozen sanctioned ROCm override missing, not proven environment mutation. Q3O four full-score samples are execution smoke only, not engine equivalence.

## Integration and gate status

| PR | disposition |
|---|---|
| #30 | engineering evidence acknowledged; full clean runtime integration, true concurrency/no-clobber verification and rights review pending |
| #31 | corrected Q3O paired CI and processor results acknowledged; full ancestry-aware transfer pending |
| #32 | numeric PER receipt transferred; other assets await review; raw ancestor excluded |
| #33 | five-metric summary transferred; evaluator tooling and mixed-score judge qualification pending |
| #34 | aggregate normalization correction transferred; raw trace union/clock/shape validation pending |
| #35 | numeric pair/control receipt transferred; raw ancestor excluded; G30 open |
| #36 | registered roster and attempt statistics transferred; raw attempt costs/EOS remain unverified |
| #37 | this erratum supersedes listed overclaims; full campaign archive pending |

No original PR is fully superseded. Do not close #30–#37 from this partial transfer. No external approvals, historical purge, release, GPU tests or rights waiver implied. RC7.5 remains NOT_READY.
