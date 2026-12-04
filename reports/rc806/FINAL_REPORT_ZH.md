# RC806 — 最终报告：双轨集成的物理准入与 CI 回归闭合

状态: **PASS (工程准入完备；正式合并仍需所有者权利处置与审阅)**

执行身份: 本机 W7900D 48GB (gfx1100, uuid 14588db1c8f9ccba), 会话
2026-12-03T14:20Z–(进行中), 分支 mission/rc806-integrated-physical-admission
(自 RC805 候选 18f4f8e), PR #30 (Draft)。

## A01 — 三个集成 CI 失败的根因与修复 (CLOSED)

- 根因: RC805 将 PR#10 时代的内联 quarantine 分支重构为
  `quarantine_existing()` 帮助函数后，三个旧测试仍在断言旧的内联结构
  (AST 恰好 1 个 is_symlink 守卫、字面量 `.partial.quarantine-`、
  `shutil.move`)。**无功能回归；重构实际更严格** (新增隔离目标 TOCTOU
  拒绝 + 原子 rename)。
- 修复: 新增 tests/test_worker_quarantine_behavior.py (11 项) — AST 抽取
  真实 worker 函数并在真实文件系统上执行 (非空 partial 保全 + 内容哈希、
  真实/悬空/外部 symlink 拒绝、目标碰撞拒绝、8 连重试唯一名、并发 worker
  保全、rename-only 源契约、main() 接线)。旧测试按重构后的结构更新，
  未删除任何测试。
- 证据: reports/rc806/A01_CI_FAILURE_RCA.md,
  A01_PR8_FUNCTIONAL_PARITY_MATRIX.json (11 条安全语义逐项等价或更严)。

## A02 — 完整集成 CPU 回归 (PASS)

- 本地: **787 passed / 0 failed / 30 skipped** (历史: 735/3/48)。
  全部 30 个 SKIP 已解释: 13× sglang 导入门控 (用 generation-rc7 venv +
  flash-float PYTHONPATH 实测 11 通过、1 项因 jit_kernel 包不在默认路径,
  加 PYTHONPATH 后通过)、1× 固定 transformers 4.57.6 门控 (由 C15 在
  正确 venv 上补测)、1× root 权限文件模式、1× 主机路径守卫、其余为
  诚实环境门控。
- **exact-head CI: PR #30 全绿** (cpu 8m46s, dual-platform-research×2,
  cpu-evidence×2, q3o-moe-cpu-numerics)。
- Windows 专用物理行为: NOT_RUN (本次无 Windows 主机)，跨平台源码测试
  在 CI 双平台矩阵通过。

## A03 — 冻结证据保全 (PASS, 继承 + 本会话复验)

83,390/83,390 条冻结证据全量只读复验 (0 修改、0 缺失、9 个符号链接逐条
核对), 与前序 RC7.3-C.1 C10 的核验一致 (同一 git blob
2b97224a…)。reports/rc806/A03_frozen_verification_rerun.json。

## A04 — W7900 物理运行时准入 (PASS)

- GPU smoke: PASS (W7900D, gfx1100, fp32/fp16/bf16 matmul 有限性+误差)。
- B3 (performance-rc7) profile: JIT GEMV .so 携带 gfx1100 code object,
  数值对 F.linear 通过, 回退契约通过; 运行树 = 冻结 e14af062 + 7-patch
  系列 (树哈希 a6bfc249…), venv generation-rc7, 解释器导入守卫通过。
- reference profile: sglang-latest (c67d541a, 本地遥测/内存池修改已按
  实际 diff 哈希记录为新身份, 不冒充历史 A0 树)。
- 负向控制: 错误 profile → REFUSED; 运行时断言 torch==2.12.0+rocm7.14.1
  + gfx1100 在 boot 前拒绝; gpu_lifecycle --expect-arch 身份核验。
- 会话内 9 次服务器生命周期全部 rc=0, 全部 boot 日志核验 (发现并纠正
  一次 venv 拷贝激活路径错误 — 该错误运行已作废, 未进入任何证据)。

## A05 — 完整歌曲物理准入 (PASS, 8/8)

| 组合 | B3 音频/推理 | reference 音频/推理 |
|---|---|---|
| EN 短 | 41.9s / 36.8s | 40.8s / 122.0s |
| EN 长 | 164.8s / 140.7s | 159.9s / 398.1s |
| ZH 短 | 77.8s / 62.4s | 78.1s / 144.2s |
| ZH 长 | 155.0s / 134.7s | 173.1s / 188.3s |

全部 8 组: 自然双重 EOS (ABC eos + Semantic eos)、ODE32 实测一致、零截断、
独立音频解码校验、逐请求 sha256 收据。时长恒等 semantic_tokens×0.04 在
本会话全部 36+ 次生成复现。B3 相对 reference 提速 1.4–3.3× (聚合 RTF
0.852 ≈ 1.17× 实时)。

## A06 — 物理恢复与安全演练 (PASS)

真实 socket 中断 (25s)、服务端续算边界如实记录 (无 /abort_request;
中断槽位无收据、晚到工件不作为收据)、服务器存活并继续服务下一请求、
租约冲突拒绝 (外部 flock + 有界等待 rc=2)、verified stop + GPU 释放。
reports/rc806/A06_RECOVERY_DRILL.md。

## RC806 Gate 结论

- 关键 CPU 回归: PASS (本地 + exact-head CI 双重)
- 历史安全契约: PASS (行为级重证)
- W7900 runtime profile identity: PASS (双 profile)
- 物理生成准入: PASS (8/8 自然完整歌曲)
- **=> RC7.4 集成 Runtime GPU 实验准入条件满足 (本会话已执行)。**
- 正式合并: 仍需独立审阅、权利处置 (历史受限内容显示例外) 与所有者决策。
  Windows 物理行为 NOT_RUN。

## 移交

见 RC73C1_RC74_HANDOFF.md (evaluator 契约、运行时身份、负结果清单)。
