# W11-08 Windows PyTorch 参考复验

PyTorch 2.12.0+rocm7.14.0，编译 HIP 7.14.60850。三个新鲜进程分别采用未设置、3 和 1 的 AMD_SERIALIZE_KERNEL。三个进程实际加载相同 wheel DLL，SHA-256 为 b4b4799f5deafb81ff735e077b0efe95fb98abe728a2a98efa713b1c6f8bd1a2。均发现 gfx1151，设备分配、fill_、同步、32 个元素的 CPU 回读均通过。后续独立卷积在三个进程均返回 miopenStatusInternalError。之前记录的 AMD_SERIALIZE_KERNEL=3 警告无法单独解释历史填充失败。

同版本另一个新进程显式预加载 System32 amdhip64_7.dll 后在产生正式观测回执前以 −1073741819（0xc0000005）退出，与历史崩溃边界一致。首次历史 hipErrorInvalidImage 本次未复现，精确二进制或进程环境差异尚未闭合。PyTorch/MIOpen 完整 VAE 参考资格为 BLOCKED。Native GGML 的固定 VAE 对照和完整歌曲另有物理输出证据。
