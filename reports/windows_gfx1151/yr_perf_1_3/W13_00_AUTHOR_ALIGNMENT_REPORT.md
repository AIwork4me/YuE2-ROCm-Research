# 作者引用与生成契约

PR #5 的 AMD sampler wrapper 在 `FLASH_FLOAT_JIT_ROOT` 导入 `jit_kernel.topk_indexer.fast_topk_v3`，先构建 JIT 模块，再接受 F32 二维 logits，平移与裁剪至 radix 键域，执行 selection、gather 和 sort。调用层的 ABC k=30 和 Semantic k=100 均会升至 kernel k=512。全词表 V=184704。实际 wrapper padding、是否分相裁切、禁用 token 及额外物化均会影响计时，现场张量形状和 dispatch 待核验。 [PR #5 固定源](https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork/blob/3ec259fc297582d343d5791060aa64b9441e6c51/python/sglang/kernels/ops/fast_topk_amdgpu.py)

PR #38 的独立基准使用 ROCm 7.2、gfx1151、合成 F32 分数和 k=512。作者公开的 4.25× 对应 B=1、L=65536 的 `fast_topk_v3` 与 torch.topk，0.0944 ms 对 0.4010 ms。Strix Halo ring/harness 的另一行在 B=1、L=131072 报 4.28×。这些是算子对照，尚无现场证据可把倍数应用到完整 sampler 或音乐。 [PR #38](https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/pull/38)

PR #3 的 21 个改动文件集中在 `thunder_moun` 的 NVIDIA Hopper 执行路径，含 TMA、WGMMA、cluster、FP8 GEMM 和 `sm_90a`。固定 diff 未发现 gfx1151 或 HIP backend 变更。PR #5 的描述直接指向 PR #38，wrapper 也调用该 AMD radix 系列。PR #3 调度思想是否经其他提交移植尚无链路证据。作者另行指定 #3 的口头引用保留 `AUTHOR_KERNEL_REFERENCE_AMBIGUOUS`。 [PR #3](https://github.com/yiakwy-xpu-ml-framework-team/flash-float-jit-kernels/pull/3) [PR #5](https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork/pull/5)

SGLang 上游 PR #53742 的 HEAD 与 PR #5 相同，Base 不同。公开标题限定约 40 秒歌曲。口述 180 秒/78 秒仍缺原始请求、原始可绑定 WAV、运行日志、实际模型、工作量及计时边界，状态为 `AUTHOR_78S_EVIDENCE_PENDING`。 [PR #53742](https://github.com/sgl-project/sglang/pull/53742)

## 生效值和精度

- GGML 的 `abc_sampling` 和 `semantic_sampling` 各自拥有七个字段。固定源码默认值与历史协议一致。Semantic 按 duration × 25、模型上下文和最长 prompt/ABC/negative 分支裁剪。日志实测 A1-en 预算 9000，实际 1872 token。
- SGLang 的 `num_inference_steps` 如果非空会覆盖 `ode_steps`，实验 HTTP 路由同一值填写两者。SGLang NAR 兼容路由针对 session、非截断及 `SGLANG_YUE2_FAST_NAR` 选择 Fast NAR，捕获 ValueError 时退回 SDPA 路径。必须在实际请求中记录分支命中。
- SGLang 的实验 HTTP VAE 参数默认 core/halo 为 1024/16。Windows 冻结 Q8_0 路径由日志实测 512/16。GGML CFG=1 使用一个分支，SGLang 分支选择还涉及实际 `cfg_scale` 或 `guidance`。相同 seed 无法建立跨实现 RNG 等价。
- WAV 按实际解码帧和采样率统计。模型 BF16 文件类型、FP16 KV、NAR 状态和 VAE 累加需分别比较。PyTorch BF16 learned fixture 的 GPU 资格独立于权重转换映射、完整 SGLang BF16 模型以及引擎精度等价。

源码映射见 [CSV](W13_00_GENERATION_CONTRACT_MAPPING.csv)，实测窗口和结果见 [中文报告](FINAL_REPORT_CN.md)。
