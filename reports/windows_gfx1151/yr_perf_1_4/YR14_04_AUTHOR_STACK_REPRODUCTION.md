# YR14-04 作者源码与生成契约

GitHub 执行时的 PR #5 与 #53742 均为开放，HEAD 与 YR-PERF-1.3 固定值相同。PR #38 为开放，本文 ROCm 控制沿用 PR #38 固定源码与历史的 SDK 发现适配。精确分支见矩阵。 [PR #5](https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork/pull/5) [PR #38](https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/pull/38) [PR #53742](https://github.com/sgl-project/sglang/pull/53742)

`generation.py` 在 `cot != "off"` 构建 Score 前缀。 `song.py` 中 `cot="off"` 跳过 Score 阶段，`full` 路由可在相应 CFG 和 session 条件下使用 AMD sampler。 `nar.py` 根据 session、截断情况和 `SGLANG_YUE2_FAST_NAR` 选择借用 AR KV 的路径，ValueError 进入 SDPA。 `nar_fast.py` 的 fused QKV、Gate/Up 与 session KV 机制在现有 GGML 有对应路径，比较需要绑定真实的矩阵 dtype、序列和可复算的逐步状态。固定 `pyproject.toml` 强制 `torch==2.14.1`。之前可跑的 2.12.0+rocm7.14.1 环境可支持独立 kernel 验核。

上游 PR 描述约 40 秒的歌曲和 70 秒级执行，历史 180 秒/78 秒说法仍缺配套原始请求和计时凭证。应使用 180 秒目标做本机验收，并独立保留作者复现状态。

PyTorch 上游已找到 `v2.14.1` 源引用 `5c4886908584029761b579af026dcfb627c84070`，ROCm fork 同名引用查询返回 404。源码存在支持继续评估隔离构建。固定 gfx1151 的 AMD wheel、SGLang 扩展及 Python/ROCm ABI 组合依然缺少精确运行回执。
