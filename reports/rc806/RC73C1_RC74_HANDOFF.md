# RC806 → RC7.3-C.1 / RC7.4 handoff

## For RC7.3-C.1 (science)
- Physical admission receipts (this session) bound the evaluator-grade
  runtime: B3 = sglang-rc7 @ e14af062 (+7 patches, tree a6bfc249…),
  generation-rc7 venv, torch 2.12.0+rocm7.14.1 — the SAME identity the
  historical receipts used. Quality re-evaluation on this host is
  comparable-by-identity.
- A06 drill: server-side continuation after client abort is a REAL boundary
  (no /abort_request) — evaluators must treat late artifacts as
  quarantine-able, never as receipts (already the driver contract).

## For RC7.4 (research)
- Runtime admitted: both profiles verified physically; use
  scripts/campaign_ops/run_with_server.sh + serve_yue2_gfx1100.sh (B3) for
  all performance experiments; identity receipts land per-run.
- Measured tonight (B3, frozen identity, this host):
  AR ≈ 28 ms/token GPU-compute-bound (C04-b proved host-side H2D is not
  the bottleneck; C02 trace + fixed-trajectory A/B methodology reusable);
  NAR ≈ 0.6–0.75 s/ODE-step; VAE ≈ 2.2 s; B3 vs reference 1.4–3.3×.
- Negative results to NOT revisit without new evidence: fast_topk_v3 on
  gfx1100 (slower + capture-broken + tie-break divergence); KV capacity
  effect (≤5% across 9× span); prompt-level duration control (σ≈24 s,
  natural floor ≈ 41.5 s).
- GEMV causal chain: single-application 1-ulp diff, no decision flip;
  server-level trajectory divergence CONFIRMED — any optimization that
  changes kernel numerics WILL change generations (expected, disclose).
- Bit-identical patch protocol (C04-b): machine-checked trajectory gate
  (audio sha256) before any performance claim from host-side changes.
