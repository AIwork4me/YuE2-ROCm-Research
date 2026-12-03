# RC7.1 M1 — Runtime Publication & Fresh-Clone Reproducibility

## 1. The problem

RC7's optimized runtime lived only in `/data/yue2/upstream/sglang-rc7`
(5 commits + 1 uncommitted `fa3.py` edit on the frozen SGLang YuE2 head).
No third party could rebuild the exact tree.

## 2. Published patch series

`patches/rc7/` — 7 patches, sha256-gated by `patches/rc7/manifest.json`
(per-patch metadata: original commit, author attribution, base, deps,
numerics impact, hardware, regression tests):

| # | Patch | Source | Numerics |
|---|---|---|---|
| 0001 | ROCm import guards | `8fcd58a0a3` (RC6.1 content) | none (import paths) |
| 0002 | author AMD performance PR #5 | `4a7d1cfa6c` (cherry-pick of author commit `3ec259f`, authorship preserved) | conditional: GEMV path only when `SGLANG_YUE2_JIT_GEMV=1`; attention sdpa-forcing later reverted by 0005 |
| 0003 | TopK span>255 correctness guard | `6110fa3391` | only when AMD TopK enabled (not production default) |
| 0004 | SDPA-slice ablation switch + telemetry labels | `17b68802b8` | none by default |
| 0005 | ATen varlen flash default + GEMV wiring | `d1fea72cc2` | restores RC6.1-validated attention path |
| 0006 | FA3 SM100 gate (was the uncommitted edit at RC7 freeze) | captured verbatim; committed as `8d1ad6e3f6` | none on ROCm (CUDA-only) |
| 0007 | RC7.1 telemetry: real EOS / termination_reason / ode_steps_executed / nar seconds receipts | `e14af062f2` (RC7.1 M2) | none (timing-dict keys only) |

Auxiliary: `ref-telemetry-0007-reference-tree.patch` (same telemetry content
adapted to the RC6.1 REFERENCE tree so the A0 baseline arm emits identical
evidence; numerics-neutral; NOT part of the performance series).

## 3. Series verification (bit-exactness)

Applying 0001-0007 to a fresh `c67d541a` checkout reproduces the physical
RC7.1 runtime tree EXACTLY:

```
git worktree at c67d541a + git apply 0001..0007 + git write-tree
  -> a6bfc2498cbda0e83c0a79ff9da703406f1249d4
  == git rev-parse HEAD^{tree} of /data/yue2/upstream/sglang-rc7 (e14af062f2)
```

## 4. Installer profile

`python3 scripts/reference_cli.py install --profile performance-rc7
--workspace <WS>` executes, fail-closed at every step:

1. clone upstream `add_yue2` (URL overridable via `YUE2_SGLANG_CLONE_URL`
   for proxy-restricted hosts; canonical github.com is the default);
2. fetch + verify the frozen commit `c67d541a40…` (no branch-head fallback);
3. apply the 7-patch series with a tree-hash gate (`a6bfc249…`), series-level
   idempotency (clean-base → apply-all; expected-tree → skip; partial →
   per-patch reconciliation; anything else → REJECT, never `reset --hard`);
4. build the generation-rc7 venv (AMD multi-arch index wheels, torch
   `2.12.0+rocm7.14.1`, hash-guarded against non-conforming overwrites);
5. SHA256-gated model/dataset pins (download_pins.py);
6. sglang editable install from the patched tree (`--no-deps
   --no-build-isolation`, torch-guarded);
7. GEMV JIT build + gfx1100 code-object + numerics verification
   (`rc71_jit_verify.py`: isolated TORCH_EXTENSIONS_DIR so no stale
   wrong-arch binary can be reused; F.linear-class error bounds on YuE2
   shapes; fallback contract for batch>1/K%8/bias);
8. runtime identity receipt (commit + tree + series hashes + venv).

## 5. Fresh-clone physical verification (M1.4) — COMPLETE

Workspace `/data/yue2/rc71/fresh-ws` built from the repo + frozen external
sources only (no reuse of `/data/yue2` venvs/models; machine-specific paths
excluded):

| Check | Result |
|---|---|
| series applied on fresh clone | 7/7, tree hash `a6bfc249…` == RC7 physical runtime tree |
| generation venv | torch `2.12.0+rocm7.14.1` import + guard PASS |
| model/dataset pins | SHA256-verified downloads (fresh copy) |
| sglang import provenance | editable from the fresh tree, import proof PASS |
| GEMV JIT | fresh build, code object `hipv4-amdgcn-amd-amdhsa--gfx1100`, numerics PASS |
| **second install (idempotency)** | **"RC7 series already applied; tree hash == expected (idempotent)"** — double-install bit-identical |
| runtime identity receipt | written with series hashes |

Remaining honest disclosures:

- The idempotency defect was found LIVE by the double-install test (the
  first re-install REJECTED: per-patch reverse-checks fail when later
  patches touched the same files) and fixed with the series-level
  tree-hash precheck (commit d6ed9ea).
- The runtime identity receipt records the HEAD commit tree of the fresh
  clone (`c67d541a^{tree}` = 13008b21) because patches apply as
  working-tree edits there; the SERIES tree-hash gate (`a6bfc249`) is the
  authoritative equivalence proof (documented in the receipt fields).
- A real W7900 audio generation from the fresh clone is queued after the
  current GPU campaign stage (the GPU is occupied by the M6 pilot; the
  one-song fresh-clone generation runs immediately after, under the GPU
  lock).
- Same-host fresh-clone success ≠ third-party-host reproduction (G2
  verdict below keeps that boundary).

## 6. Gate verdicts (this mission phase)

- G1 (RC7 runtime fully published as reviewable patches): **PASS**
- G2 (fresh-clone rebuild + double-install + JIT verify on real gfx1100):
  **PASS** (pending the fresh-clone one-song generation, queued)
