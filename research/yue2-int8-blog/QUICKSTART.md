# Quickstart — clean W7900 reproduction

Pinned upstream sources:
- SGLang AMD fork `yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork` @
  `5a105f03787dd0e6cea184fcff3353afa9857534` (branch `add_yue2`)
- Flash Float JIT kernels `yiakwy-xpu-ml-framework-team/flash-float-jit-kernels` @
  `ce4bdb51fa4361591cbd7c6a3552cfe352c2d5e0`

Models:
- `m-a-p/YuE2-3B` revision `8f24312f187763b9854adeec87e437e2b03bbff1`
- `m-a-p/YuE2-Vae` revision `9a63959a7e34304bd31ef7bf9940ba03ee978c51`
- `yiakwy-xpu-team/YuE2-3B-INT8-H128` revision `039ec60a5fafdef914b47962234648cc12e81611`

Apply the two minimal patches in `patches/`, install the pinned Python
dependencies, and run the verification scripts in `scripts/`. Full commands and
the exact dependency environment are finalized alongside `FINAL_REPORT_ZH.md`.
