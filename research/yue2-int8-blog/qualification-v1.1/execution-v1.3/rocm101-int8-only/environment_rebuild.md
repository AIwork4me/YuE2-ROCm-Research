# environment_rebuild — concise runbook

1. **Reuse verified assets** (`alias:local-overlay/models`, `alias:local-overlay/eval`): model/VAE/INT8/WildSongBench/Q3O hashes already match preregistration; do not re-download 70 GB Q3O.
2. **Clean source checkouts**:
   - SGLang `5a105f03…` + `patches/0001-sglang-gfx1100-compat-fused-int8-quant-server-identity.patch` only.
   - Flash Float `ce4bdb51…` + `patches/0002-flash-float-gfx1100.patch` only.
   - No `flash_sliced`, `eager_decode=1`, or SDPA fallback in restored source.
3. **Install isolated ROCm 10.1.0**: `install_rocm101.sh` (pinned wheels + `rocm-sdk init`); verify exact torch/HIP/Triton/gfx1100; clear old `LD_LIBRARY_PATH`/`PYTHONPATH`.
4. **Bind evaluator**: point `eval`/`metrics` `_system_site.pth` to the independent ROCm 10.1 runtime copy; keep frozen evaluator assets/venvs.
5. **Fresh GPU caches**: new `TORCH_EXTENSIONS_DIR`, `TRITON_CACHE_DIR`, MIOpen DB, XDG cache; recompile `yue2_gemv` and INT8 fused-quant extension.
6. **Verify**: `verify_rocm101_runtime.py`, `scripts/preflight_rocm101.py`, `scripts/verify_int8_isa.py`; require PASS before any formal generation.
7. **Restore campaign state**: new state root (`alias:local-overlay/qualification-v1.3`) with copied WSB restricted manifest + upstream prompt; new campaign mode file; never reuse ROCm 7.2.4 ledgers.
8. **RTF recovery**: run preregistered slots `B_p183_c0/c1`, `B_p059_c0/c1` with full budgets (ODE32, ABC4096, semantic9000, legacy VAE) and compare against historical `826.5458 s` wall / `813.2747 s` audio (RTF 1.016318).
9. **Full B-only campaign**: start detached supervisor (`YUE2_ARMS=B`, all five metrics), rolling scoring after first complete pair, continuous GitHub publication with fixed-SHA readback.
