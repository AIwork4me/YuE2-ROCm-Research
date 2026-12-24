# STORAGE_PLAN — MISSION YuE2 INT8 1.3

| Volume | Type | Capacity | Free at audit | Role |
|---|---|---:|---:|---|
| `/` | overlayfs (container local) | 190 GiB | 74 GiB (before new env) | ROCm 10.1 isolated venv + caches (`alias:local-overlay/yue2-rocm101`), existing models/evaluator assets (`alias:local-overlay/models`, `alias:local-overlay/eval`), active candidate artifacts and ephemeral JIT/compiler caches (`alias:local-overlay/qualification-v1.3`) |
| `/workspace` | NFS4 shared persistent volume | 25 GiB quota | ~20 GiB after v1.2 archive | Public git working tree, ledgers, scores, hashes, scripts, compact evidence; v1.2 archive (`alias:persistent-volume/rocm724-execution-v1.2`) |
| `/tmp` | tmpfs | 4 GiB | 4 GiB | transient scratch only |

## Reuse decisions
- Reuse hash-verified model weights, INT8 delta, VAEs, WildSongBench prompts/manifest, frozen evaluator bundle, downloaded evaluator assets and Q3O 30B weights (no re-download of 70 GB Q3O).
- Build a **new isolated** ROCm 10.1.0 user-space environment at `alias:local-overlay/yue2-rocm101/venv` from `https://stable.repo.amd.com/rocm/whl-next/` using pinned wheels (`wheelhouse/`, `wheel_manifest.json` with SHA-256). No `--system-site-packages`; all old env variables cleared per invocation.
- Separate compiler/JIT caches: `TORCH_EXTENSIONS_DIR=alias:local-overlay/yue2-rocm101/torch_extensions`, `TRITON_CACHE_DIR=alias:local-overlay/yue2-rocm101/triton_cache`, `MIOPEN_*` under `alias:local-overlay/yue2-rocm101/miopen_cache`, `XDG_CACHE_HOME=alias:local-overlay/yue2-rocm101/xdg_cache`. Old `torch_extensions` under `alias:local-overlay/work` are historical only.
- Evaluator venvs (`eval`, `metrics`, `key`) reuse pinned Python 3.12.11 / 3.10.18 and frozen dependencies, but their `_system_site.pth` is re-bound to the isolated ROCm 10.1 venv site-packages (never `/usr/local/lib/python3.12/dist-packages` or `/opt/venv`).
- All source code, manifests, ledgers, scoring receipts and per-candidate metrics are persisted to NFS/git. Large candidate audio remains on overlay during active work; hashes/receipts are published; v1.2 local state is archived on NFS.
- Disk guard: overlay headroom ~74 GiB initially (minus ~9 GiB new env = ~65 GiB) with existing Q3O/eval assets already occupying 103 GiB; no duplicate model copies. Watch overlay and NFS free space in supervisor heartbeat.
