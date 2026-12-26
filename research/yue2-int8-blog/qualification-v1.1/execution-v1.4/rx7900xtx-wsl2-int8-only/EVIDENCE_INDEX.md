# EVIDENCE_INDEX — v1.4（最新快照 2026-12-26T20:55Z）

**Campaign:** \`YUE2-INT8-1.4-RX7900XTX-WSL2-B\`  
**This snapshot status (2026-12-26T20:55Z):** environment PASS; **384/384** formal generations valid; **4/5 metrics scored for those 384 (1536 ASR repeats, 1536 candidate metric values, 192 selected prompts)** and independently recomputed; Q3O, 0 candidates and full acceptance remain PENDING. Check STATUS.json, SCORING_STATUS.json, SCORING_RESULTS_LATEST.md and LIVE_PROGRESS.md for live numbers.

**Integrity:** every regular text/JSON/script file in D is listed in [\`MANIFEST_SHA256.txt\`](MANIFEST_SHA256.txt). Verify with:
\`\`\`bash
cd $D && sha256sum -c MANIFEST_SHA256.txt
\`\`\`
Manifest excludes itself, __pycache__, and the potentially-large generated evidence sampler .jsonl files? No — those are included where present. (If a file changed after this snapshot, the manifest is stale: regenerate with \`figures/make_figures_v14.py\` / final evidence pass.)

## 1. Frozen protocol and campaign gates

| File | SHA-256 (first 16) | Purpose |
|---|---|---|
| PREREGISTRATION_WSL2.json | 7abb097df74d524c… | frozen B-only protocol, 384 slots, evaluation rules |
| SCOPE.md | e48fd77f73998625… | scope and claim boundaries |
| campaign_mode.json | 4a2ea717c7886b15… | B-only machine-enforced mode |
| env_v14.sh | 4463b9e9c7e0a775… | fixed environment incl. capacity gate |
| design/PROTOCOL_FREEZE.json | 158063ec620175c6… | hashes at freeze; no formal run before |
| design/CAPACITY_POLICY_24GB.json | 5f493778d32086c9… | frozen capacity policy after P0 probe |
| design/VRAM_ADAPTATION_DESIGN.md | 3867b1d7948afc7d… | source-level 24GB design |
| design/EVALUATOR_PLAN.md | bff453ea0cca822d… | evaluator/Q3O plan (PENDING execution) |
| RUNTIME_FINGERPRINT.json | 0b21903722062b1b… | stable runtime fingerprint \`308577162…\` |
| protocol/wsb_slots.csv | 83c9fc709e5b4b45… | source 768-slot roster, byte-identical to Q |
| protocol/wsb_slots_B_384.csv | aa3603050e596f64… | v1.4 B-only 384 roster (sha256 aa360305…) |
| protocol/PREREGISTRATION.json | ec8c5902d7738d6f… | source Q protocol (ec8c5902…) |
| protocol/targets_languages.json | 86c3c7c4401077cd… | frozen language targets |
| environment/kernel_tolerance.json | c5624b4910beb151… | thresholds used in NUMERICS (unrelaxed) |
| environment/vae_tolerance.json | 87a29db336fdf9ff… | VAE tolerance (fresh revalidation pending) |
| patches/0001-...patch | 7c7de7906ca5588b… | q-source patch (sha 7c7de790…) |
| patches/0002-flash-float-gfx1100.patch | c22aa71173845b5b… | flash-float patch (sha c22aa711…) |
| patches/0003-v14-24gb-memory-controls.patch | 479a184f76669023… | v1.4 capacity patch (sha 479a184f…) |

## 2. Environment / source

| Evidence | Notes |
|---|---|
| \`evidence/ENVIRONMENT_VERIFICATION.json\` | 8/8 PASS: identity, libs, matmul, fresh hipcc, HIP graph, Triton, MIOpen, flash seqused_k |
| \`evidence/preflight_full.json\` | v1.4 gate: WSL2 / RX 7900 XTX / exact model hashes / env / source |
| \`evidence/source_verification.json\` | clean trees equal pinned GitHub trees; patches/sha; patched commits |
| \`evidence/ENV_BUILD_REPORT.md\` | env teammate report + paths/limitations |
| \`RUNTIME_FINGERPRINT.json\` | includes patch digests, models, runtime, capability flags, capacity gate |
| \`evidence/isa/INT8_ISA_VERIFICATION.json\` | 16× v_dot4_i32_i8; device object/hashes |

## 3. Capacity / probes

| Evidence | Notes |
|---|---|
| \`evidence/probes/p0/\` | first P0 request (40.96 s); torch stage memory log + summary |
| \`evidence/probes/p0-steady/\` | 4 same-shape P0; bounded peaks, shape_count=1, hits 0→3 |
| \`evidence/probes/p0-shapes/\` | 4 shape-switch; captures=4, evictions=3, fallbacks=0 |
| \`evidence/probes/post_shapes_handoff.json\` | Windows dedicated after shutdown ~1.36 GiB floor |
| \`evidence/probes/formal_b187_pair_windows_memory.json\` | per-candidate Windows dedicated/shared/committed peaks + host-free |
| \`evidence/probes/formal_p059_pair_windows_memory.json\` | same for p059 pair |
| \`evidence/probes/p059_h_calibration_comparison.json\` | H calibration: FLAC/PCM24/tokens bit-identical (not v1.4 denominator) |
| \`evidence/probes/*gpu_sampler.jsonl\` | raw 1 Hz Windows GPU adapter memory samples |
| \`evidence/probes/*/server.log\` | actual server logs incl. YuE2_MEM24GB per-stage lines |
| \`VRAM_24GB.md\` | human-readable synthesis and honest shared-spill result |

## 4. Formal generation

- \`generation_runs_B.jsonl\` — currently **4** valid formal B rows (columns include slot, seed, audio hash, stop, timings, peak memory, runtime fingerprint, identity).
- \`evidence/generation/attempts.jsonl\`, \`identities.jsonl\`, \`warmups.jsonl\`, \`runs.jsonl\` — raw ledgers copied from \`state-v14/wsb/ledger/\`.
- private state: \`/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/<slot>/\` (FLAC, latent.npy, abc_tokens.npy, semantic.npy, result.json) — not in public bundle.
- \`STATUS.json\`, \`LIVE_PROGRESS.md\`, \`SCOREBOARD.md\`, \`RECOVERY_LOG.md\` — live supervisor heartbeat and counts.

## 5. Numerics and acceleration

| Evidence | Notes |
|---|---|
| \`evidence/performance/activation_numerics.json\` | fresh 2310-call capture: dequant L2 FAIL, GEMV exact |
| \`NUMERICS.md\` | gate result, thresholds, limitations (no forced-replay R rerun) |
| \`ACCELERATION_AUDIT.md\` | dispatch/symbols/ISA/flash/NAR/VAE + what is not yet verified |
| \`B4_SAFE_REVIEW.md\`, \`PR55_DIFF_AUDIT.md\` | audits of old claims and PR #55 delta; B4-Safe rows=1 correction |

## 6. Scoring, selection and publishing (PARTIAL: 4/5 metrics for 384 candidates)

Completed and independently recomputed: SCORING_RESULTS_LATEST.md, SCORING_STATUS.json, asr_repeats_B.jsonl (1536), metric_results_B.jsonl (1536), candidate_scores_B.csv (384), selected_192_B.csv (192), evidence/scoring/ (coverage/failures/copies), analysis/recomputed_scores_summary_v14.json.
Missing: Q3O for all 384 (24GB placement PENDING), the other 0 candidates, 0 ASR repeats, 0 selections. See SCORING_RESULTS_LATEST.md for the partial selected-192 aggregates and the truncated-ASR anomalies (B_p012_c0, B_p012_c1, B_p021_c1, B_p042_c0, B_p045_c0, B_p053_c0, B_p056_c1, B_p066_c0, B_p088_c1, B_p090_c0, B_p090_c1, B_p101_c1, B_p103_c1, B_p105_c0, B_p105_c1, B_p124_c0, B_p151_c1, B_p164_c0, B_p173_c0, B_p187_c1). No full-WSB quality claim. Remote readback is NOT_EXECUTED (no push/PR update).

- Q3O 24GB capacity probe (2026-12-27): analysis/Q3O_24GB_CAPACITY_PROBE.md and analysis/q3o_capacity_probe_24gb.json (planner: 13 resident / 35 streamed, 39.38 GiB CPU experts > 23.47 GiB RAM; Q3O remains 0/PENDING).
