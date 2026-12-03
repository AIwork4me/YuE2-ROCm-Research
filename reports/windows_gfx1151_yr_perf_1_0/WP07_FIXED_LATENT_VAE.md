# WP07 固定 latent VAE 诊断

输入为 25 × 64 个 FP32 元素，以 `((((i × 73 + 11) mod 251) − 125) / 512)` 生成。输入 SHA-256 为 `f1d396c6cfe2662b2d9d39b73d08ec500b9f9ff791b578f0c79952f0dd2d537a`。使用固定 `YuE2-Vae-F32.gguf`，默认 tile core 512、halo 16。

| 路径 | 图/后端 | 解码阶段 | PCM |
|---|---|---:|---|
| Native HIP 首次 WAV16 | 647 节点，`ROCm0` | 684 ms | 48 kHz 双声道，47936 帧 |
| Native HIP 再启 WAV32 | 647 节点，`ROCm0` | 204 ms | SHA-256 `815a61aaa06b1d3c62875bf8a1f30ed586b659f16f2243c362b2b9a321da591c` |
| Native HIP scheduler trace WAV32 | 一个 `ROCm0` split，647 节点 | 203 ms | 与上一行逐字节相同 |
| Windows CPU 独立参考 WAV32 | 647 节点，CPU | 324 ms | SHA-256 `2625946aa305d95b76778fb5d33699715b4ed44535dff6923acdf48b74f025bc` |

HIP 和 CPU 的 95872 个 FP32 样本均为有限值。HIP 对 CPU 的最大绝对 PCM 差为 `0.0107242763`，RMSE `0.00176089174`。差异仍需逐层归因。两条相同的 HIP 路径可复现，CPU 与 HIP 的比较属于真实观测差异。GGUF 中 435 个 tensor 为 F32。引擎在加载时将卷积权重写入 F16 运行时 tensor，声明 F32 激活。 [VAE 加载源码](https://github.com/AIwork4me/yue2.cpp/blob/81f3200e8b138b9a20077422d40bcfaaf204b353/src/vae.h#L188)

真实 A1 英文与中文的 VAE 均进行了四 tile 解码。单独 VAE 案例及完整曲的运行范围应分别报告。GGML 的 F32 GEMM/col2im 路径有本机证据，Torch/MIOpen VAE 对照当前受 PyTorch 最小 Kernel 失败阻塞。

## 525 帧接缝和图执行对照

输入按同一公式生成，SHA-256 `7b51d527d01df4265de23306a588b61a0751cddc8be4c3589b43e3f3934324c4`。Core 512/halo 16 执行两个窗口（525 和 29 帧），VAE 1156 ms；core 1024 单窗口为 1174 ms。两边均有 1007936 个有限立体声帧。前 983040 帧完全相同，此后 24879 帧不同。最大误差 `0.0118560791`，全曲 RMSE `0.0002627010`，接缝前后各 960 帧的最大差 `0.0050048828`。

独立改变 `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` 后，HIP 短窗与整窗最大差降到 `0.0003595920`，RMSE 降到 `0.00000955038`。CPU 短窗与整窗在同一 525 帧输入下逐位一致。HIP BLAS 计算精度设置实际影响了差异的主要量级，仍有残差，具体 GEMM dispatch、实现与累加的单算子归因未完成。该诊断开关未晋级为默认配置。

在 `GGML_CUDA_DISABLE_GRAPHS=1` 下，core 512/halo 16 输出仍为 `f073b1ce1e74b3ba978ae141299333b469a882e55d24ece0859064268914490b`。同为两段输出的 core 512/halo 512 让第二段也从完整 525 帧图裁剪，结果与单窗口同为 `d03967b87cee475d753f27f0a77711320b31d02e21a3dfbafac2efb2e2bbbd7d`。差异可定位到第二个短窗口及其计算形状，图开关和同形状 PCM crop 控制均复现预期。上下文边界和形状相关算术的贡献仍需逐层隔离。VAE 严格逐位 tiling 等价在此输入上失败。尚无盲听或预登记容差证据支持音乐等价晋级。
