# PRE_MIGRATION_AUDIT — MISSION YuE2 INT8 1.3

- **Audit UTC**: 2026-12-24T13:xxZ (live host audit)
- **Host/GPU**: AMD Radeon PRO W7900D, gfx1100, 48 GB (50,331 MB reported by sysfs); Ubuntu 24.04.4 LTS; kernel 6.8.0-79-generic; 503 GiB RAM; GPU idle (`GPU use 0%, VRAM 0%`).
- **Repository**: branch `validation/yue2-int8-blog-w7900`; verified remote HEAD `fd92627bb515db1d1e4a9e968168d66c8c3e43f6` (2026-12-24T11:27:28Z). The previous container worktree lost its `.git` link on container recycle; a fresh snapshot was preserved at `alias:snapshot-worktree` and used to seed `repository`. It matches remote HEAD plus 14 uncommitted v1.2 state files (listed in `PRE_MIGRATION_MANIFEST.json` and kept).
- **Historical commit**: `71164b1e610f31f38733f2b64540e858b38708c6` extracted read-only through the GitHub API into `historical-71164b1/` (pip freeze, phase0 env, qualification env/reconstruction, preregistration, serve script, generation runs, patches 0001/0002).
- **Runtime processes**: no active YuE2 / SGLang / vLLM / scorer / publisher / worker process. Old supervisor PIDs `137563` and `137587` are zombies (`Z`, parent PID 1) left from the graceful stop at 2026-12-24T12:27:37Z; they cannot be killed and consume no GPU. Stale `gpu_shared.lock` text `incremental-scoring 137563` is preserved in the archived v1.2 state and is not used by the v1.3 state root. No non-project user process was touched.
- **Old environment (DO NOT USE for v1.3)**: `/opt/venv` Python 3.12.3 with PyTorch `2.10.0+rocm7.2.4.git3d3aa833`, HIP `7.2.53211`, `/opt/rocm-7.2.4`. Its artifacts are ROCm 7.2.4 era and stay isolated in `execution-v1.2/int8-only` history.
- **Protected assets** (see `PRE_MIGRATION_MANIFEST.json`):
  - YuE2-3B `model.safetensors` SHA-256 `1d55c42c…` (6.8 GB) — matches pre-registration.
  - INT8 H128 delta `ar_int8.safetensors` SHA-256 `20a95c25…` (1.3 GB) — matches pre-registration.
  - YuE2-Vae SHA-256 `807ce9d5…`; YuE2-Vae-legacy SHA-256 `b6d28362…`.
  - WildSongBench prompts `1b554a82…`, restricted manifest `859e5225…`, evaluator bundle `bd550b36…`.
  - Qwen3-Omni-30B-A3B-Instruct (70,530,603,? bytes across 26 files), Qwen3-ASR-1.7B, MuQ-MuLan/MuQ, AllMusicCaps, SongBench assets under `alias:local-overlay/eval/wsb_eval_rocm`.
  - Frozen evaluator root `alias:local-overlay/eval/wsb_eval_rocm` and standalone Pythons 3.12.11 / 3.10.18; evaluator venvs currently bind `/opt/venv` (ROCm 7.2.4) via `_system_site.pth` and will be re-bound to the isolated ROCm 10.1 site-packages.
  - SGLang fork working tree (pinned `5a105f03…`, includes earlier host-only 7.2.4 edits) and Flash Float JIT (pinned `ce4bdb51…`, 2 local edits) retained; a clean checkout will be re-created and only qualification patches 0001/0002 applied.
  - Complete ROCm 7.2.4 execution-v1.2 local state (`alias:local-overlay/qualification-v1.2`, 2.2 GB: 21 B candidates, 5 A candidates, scores, ledgers, server identities, logs, Q3O receipts) copied to persistent NFS `alias:persistent-volume/rocm724-execution-v1.2`.
- **Stop confirmation**: no new A or R job will be scheduled; no ROCm 7.2.4 formal generation/scoring/performance validation will run from this point. Historical data was not deleted; 7.2.4 artifacts stay isolated and excluded from v1.3 denominators.
