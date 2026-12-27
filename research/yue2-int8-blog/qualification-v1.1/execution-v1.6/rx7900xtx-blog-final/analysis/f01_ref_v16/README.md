# F01 reference artifacts (v1.6)

Start with `ORACLE_API.md` for the lead-facing import API and `../V16_F01_REFERENCE_REPORT.md` for the report.

Core:
- `r_oracle.py` — independent exact mathematical oracle (integer Sylvester–Hadamard, 181/2048, true RNE bf16).
- `reference_impls.py` — R_exact contract (numpy), R_exact as implemented (torch), R_legacy (CPU approx), legacy counterfactual.
- `checks.py` — frozen-threshold metric definitions (incl. GEMV reference/metrics).
- `oracle_api.py` — `oracle_on_capture()`, `compare_quant_candidate(q, scale, result)`.

Validation: `selftest_oracle.py`, `validate_capture_2310.py`, `build_capture_details.py`, `semantics_audit.py`,
`analyze_oracle_findings.py`, `repro/repro_oracle_vs_exact_double_rounding.py`.

Matrix: `matrix_spec.py`, `run_matrix.py`, `build_coverage.py`, `build_matrix_mismatch_detail.py`.

B0/B1 direct capture: `b1_oracle_capture.py` + `job_b1_oracle_capture.sh` (v16q job `f01_oracle_b1_quant`),
`compare_b0_b1_oracle.py`. Pair matrix: `assemble_pair_matrix.py`.

Results are in `results/`: start with `f01_pair_matrix.json`, `oracle_vs_exact_2310_full_summary.json`,
`oracle_vs_exact_25_details.json`, `matrix_summary.json`, `matrix_coverage.json`, `semantics_audit.json`,
`oracle_vs_b0_b1.json`, `f01_sha_manifest.json`, `f01_all_files_sha256.json`.


## Extended 4-request follow-up

See `../../V16_F01_REFERENCE_EXTENDED.md`; scripts `extended_capture.py`, `analyze_extended.py`, `refine_extended_residual.py`, `extended_residual_propagation.py`, `extended_oracle_rootcause.py`; data `extended_captured_*.npz`, `results/extended_*`.
