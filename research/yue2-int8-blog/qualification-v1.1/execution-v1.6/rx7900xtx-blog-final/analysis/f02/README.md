# F02 working files (analysis/f02)

Deliverables at E root: HIP_GRAPH_VERIFICATION.json/.md, GRAPH_REPLAY_EVENTS.jsonl (== raw/graph_replay_events_instrumented.jsonl), GRAPH_REQUEST_RECONCILIATION.csv, DEEPSELECT_VERIFICATION.md; patch E/patches/graph_audit_v15.patch.

- f02_graph_runner.py: starts the instrumented + uninstrumented server sessions and issues the request matrix (see state*/instrumented/plan.json).
- f02_analyze.py: reads raw events + requests summary + artifacts -> f02_rows.json / f02_analysis_summary.json / E/GRAPH_REQUEST_RECONCILIATION.csv.
- f02_build_json.py: assembles E/HIP_GRAPH_VERIFICATION.json.
- f02_profile_analyze.py: torch.profiler trace summary (CPU-only on this ROCm build).
- f02_hook_fail_loud_test.py/.sh: CPU tests that missing site/identity/unwritable log raise.
- audit_patch_manifest.json / baseline_runtime_source_digest.json / f04_patched_baseline_digest.json: source digests and patch sha.
- source_before/: pristine copies of patched files (hash-checked against the pre-patch digest 55f85be4).
- state/instrumented: real instrumented session (server log, identities, per-request payload/response/artifacts, profile_f02_trace_01.json).
- state_uninstrumented/uninstrumented: uninstrumented comparison session.
- state_smoke/instrumented: first single-request smoke (warmup only) that proved the hook; raw/smoke_graph_replay_events.jsonl.
- raw/: events, windows GPU memory samples, fail-loud tests, trace analysis.
