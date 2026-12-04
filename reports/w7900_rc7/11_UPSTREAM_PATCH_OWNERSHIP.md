# RC7 M10 — Upstream Patch Ownership

## Patches applied in the RC7 runtime tree
(`sglang-rc7`, branch `rc7-runtime`, base `c67d541a` = SGLang PR #42106 head)

| # | Commit | Content | Author attribution preserved |
|---|---|---|---|
| 1 | `8fcd58a0a3` | RC6.1 ROCm import guards (`rc5-0001-0003-0008`) — identical to the RC6.1 reference tree | AIwork4me (RC5 era) |
| 2 | `4a7d1cfa6c` | author PR #5 "optimize amd performance" (cherry-pick of `3ec259f`) | yiakwy-xpu-framework-team (original) |
| 3 | `6110fa3391` | RC7 fix: TopK span>255 silent-wrong-topk guard (torch.topk fallback; `SGLANG_YUE2_AMD_TOPK_GUARD=trust` opt-out) | RC7 (this mission) |
| 4 | `17b68802b8` | RC7: independent `SGLANG_YUE2_SDPA_SLICE` ablation switch + telemetry corrections (execution/sampler labels) | RC7 |
| 5 | (this branch) | RC7: keep ATen varlen flash as HIP default (gfx1151-targeted sdpa forcing was a W7900 regression); `SGLANG_YUE2_ATTN_BACKEND` override; FA3 gate `major in (9, 10)` | RC7 |

All author code carries its original SPDX headers and commit authorship;
the kernel repository (`flash-float-jit` @ `f475f82`) is used unmodified from
its frozen snapshot — only env wiring changed (`FLASH_FLOAT_JIT_ROOT`,
dedicated JIT caches).

## What is NOT modified
- The author's PR #5 / PR #38 branches on GitHub (read-only audit + port).
- SGLang official PRs (#42106, #53742) — untouched.
- Model weights / VAE / evaluators — hash-verified frozen pins.

## English upstream handoff (condensed, for the authors)

### To flash-float-jit (PR #38) — gfx1100 physical validation
1. PR #38 builds and runs natively on gfx1100 (W7900, ROCm 7.14 venv torch +
   host hipcc 7.2.4): `roc-obj-ls` shows a single
   `hipv4-amdgcn-amd-amdhsa--gfx1100` code object; top-512 sets are exact
   vs torch.topk on all author benchmark shapes (24/24 configs × 4 dists).
2. Wrapper-level findings (for `fast_topk_amdgpu.py` consumers):
   - value spans > 255 break the shift-only normalization (silent wrong topk)
     — guard + reference fallback proposed upstream;
   - raw `fast_topk_v3` returns bucket-ordered (not value-sorted) output —
     document the contract;
   - process-global scratch forbids concurrent streams (document upstream);
   - the SGLang wrapper's capability probe builds but never runs the kernel —
     run once before reporting supported.
3. Performance reality on gfx1100: torch.topk is ~6× faster than on
   gfx1151/WSL, so the 4.25× headline does not transfer (measured 0.90–3.14×;
   full SGLang wrapper 0.59×–0.74× at YuE2 vocab 184704, B=1/2, k≤100).

### To SGLang YuE2 (PR #5) — W7900 A/B data
1. GEMV: verified real dispatch (397 linears patched at load; 100% of decode
   linears routed; prefill falls back correctly). Kernel-level 1.13–2.30×
   (lm_head 317→731 GB/s); end-to-end AR decode −21% per token
   (23.3→18.95 ms/step at real prefix lengths), e2e fixed-budget 40s song
   −19% warm P50 (67.0→54.2 s, n=3 each).
2. Attention: the HIP-wide sdpa forcing is a W7900 regression — the
   RC6.1-validated ATen varlen flash + HIP graph path measures equal-or-
   faster; recommend keeping flash on HIP where validated (gfx1100),
   with the sdpa/sliced path as an env-selectable option.
3. MIOpen: "improved MIOpen configuration" was text-only in the PR. The
   verified config on gfx1100/ROCm 7.14 is `MIOPEN_FIND_MODE=2` (FAST):
   VAE 213.3 s → 3.69 s for a 130 s song (57.8×), PCM within 1.58 LSB16,
   20-decode stability. Please ship the env in the serving scripts.
4. Telemetry: `execution` should not report `cuda_graph` for eager runs, and
   the sampler label should name the actual topk backend.

## RC6.1 integration plan
The RC7 branch is based on `54072b1` (PR #20 head) + one security-redaction
commit (`15fc2cd`, fixes the failing public-evidence key-scan CI on PR #20 —
cherry-pickable independently). RC7's runtime patches live in a separate
frozen snapshot tree (`/data/yue2/upstream/sglang-rc7`) by design: the RC6.1
reference tree stays pristine for A0 receipts.
