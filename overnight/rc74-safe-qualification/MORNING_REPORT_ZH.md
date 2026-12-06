# MORNING REPORT — RC7.4-SAFE（2026-12-06）

## 首要问题

**1. 持久化科研环境是否恢复？**
部分恢复。已证实 `/data` 从来没有独立持久卷，它只是容器 overlay；唯一持久挂载是 25GB NFS `/workspace`（已用 98%）。本次在 `/data` 重建了完整可运行环境（torch 2.12.0+rocm7.14.1 / gfx1100），把模型、补丁、依赖锁、清单、RCA 与全部数值/性能证据写入 `/workspace` git。模型与 VAE 以官方 revision 重新获取，SHA-256 与历史 pin **完全一致**。持久化演练：P1 新进程 PASS、P2 新工作区（从冻结 tarball+patch 重建源码）PASS、P4 checkpoint PASS；**P3 跨会话 NOT_RUN**（无法在容器内创建第二个会话），已如实标注。评测器无法恢复。

**2. 是否真正产生了合格的 B4-Safe？**
产生了**性能与采样保持合格**的 B4-Safe（S3 = rows1 GEMV + fused QKV + fused gate/up），数值位级一致、自然歌曲 PCM 位级一致。但**五项音乐质量未执行**，因此状态是 `B4_SAFE_PERFORMANCE_PASS_QUALITY_PENDING`，不是完整晋级。

**3. 相对真实匹配 B3 提速多少？**
- 自然歌曲聚合 AR：23.450 → 19.542 ms/token = **1.2001×**
- 独立真实权重 kernel 加权：**1.1345×**（未融合布局）/ **1.3504×**（融合布局）
- HTTP Server inference：68.714 → 59.135 s = **1.162×**
- HTTP Client E2E：68.745 → 59.164 s = **1.162×**
- 全流程（AR+NAR+VAE）聚合 RTF：1.0531 → 0.9139（**13.2% 改善**）
- 重复噪声约 0.7–1.1%，收益远高于噪声。

**4. 是否保持 Token 和 PCM 一致？**
是。4 个请求（EN/ZH × short/long）× S0/S3，另加 S1/S2 分解，共 **8/8 对**：ABC token 序列、semantic token 序列、WAV 文件、PCM16/PCM32 哈希全部一致，音频时长差 0.0s。HTTP server 路径同样输出**相同 WAV SHA**。自然双 EOS 12/12，ODE32 全部执行。

**5. 完整 Server/Client E2E 达到多少实时倍率？**
S3 Client RTF **0.9887**（≈1.011× 实时），S0 为 1.1488（0.870× 实时）；Server inference RTF 同为 0.9887。启动 24s，峰值显存 server 15.55GB（S3）/13.76GB（S0）。

**6. 五项音乐质量是否全部完成？**
否，**0/5**。`m-a-p/WildSongBench` 在 huggingface.co 与 hf-mirror 均 404，GitHub 搜索 0 结果，主机内无 `wsb_metrics` bundle，官方 192-prompt roster 不可得。未用任何历史分数冒充本轮结果。

**7. 是否具备 RC7.5 正式准入资格？**
否。准入裁决 **NOT_GRANTED**，candidate 状态 `B4_SAFE_PERFORMANCE_PASS_QUALITY_PENDING`。阻塞项：五项质量 0/5、稳定性只做到 3 连续请求（取消/超时未测）、无第二主机。

**8. B4-Graph 的数值及 RNG 问题取得何种进展？**
- 证实历史 D1/B4 数值异常是**测量 bug**：`replay_step()` 后仍读取 `prefill()` 的 logits，真实 replay logits 从未被暴露（STALE_BUFFER）。
- 修复：可选 `SGLANG_YUE2_CAPTURE_LOGITS=1` 图内 logits 缓冲；harness 在不可观测时**fail-closed**，不再使用 stale tensor。
- 修复后的 eager D2 vs B3：96 步 **max_abs=0.0 位级一致**，1.1448×。
- Sampler RNG 矩阵：同种子新实例一致、复用不重播种会分叉、重播种后恢复一致、不同种子不同——全部符合预期。
- step graph 在重建树上 `MEASUREMENT_UNOBSERVABLE`（DeepSelect 不支持 gfx1100）；first-divergence / 反事实干预 **NOT_RUN**，Graph 仍为 RESEARCH_ONLY。

**9. PR42 是否已形成安全的拆分集成候选？**
已拆为四个独立 Draft PR（RECOVER / PERF3-SAFE / CAUSE3-GRAPH / RC807-R.2）。ER-01 修正了 20.836→16.315 的口径（整段 AR，不是 semantic-only）、AR+NAR RTF≠Server E2E、36 行≠22 次 SONG；ER-02 修复观测 bug 与伪 ULP；ER-03 改为 PR-specific diff + 内容寻址证据、无硬编码 READY；ER-04 worker 独立 10/10 通过并接入 CI，但**生产 GEN_WORKER 未接线**（历史入口只在 armA tar 内，评测器缺失）。未关闭任何历史 PR，未合并 PR42。

**10. 最大剩余阻塞是什么？**
官方 WildSongBench 评测器与 192-prompt 数据集不可得（质量 0/5），其次是无跨会话/第二主机持久化证明与 NFS 容量。

---

## 1. Performance Scoreboard

| Metric | B3 (S0) | B4-Safe (S3) | Improvement | Scope |
|---|---:|---:|---:|---|
| Kernel weighted GEMV | 10.349 ms/tok | 9.122 ms/tok | 1.134× | unfused layout, cold |
| Kernel weighted fused layout | 10.586 ms/tok | 7.839 ms/tok | 1.350× | fused shapes, cold |
| ABC ms/token | 21.404 | 17.598 | 1.216× | 4 requests |
| Semantic ms/token | 24.285 | 20.334 | 1.194× | 4 requests |
| Aggregate AR ms/token | 23.450 | 19.542 | **1.200×** | token-weighted |
| AR+NAR RTF | 1.0253 | 0.8866 | 13.52% | in-process |
| Full pipeline RTF | 1.0531 | 0.9139 | 13.22% | AR+NAR+VAE |
| Server inference RTF | 1.1488 | 0.9887 | 13.94% | HTTP |
| Client E2E RTF | 1.1488 | 0.9887 | 13.94% | HTTP monotonic |
| Client realtime speed | 0.870× | 1.011× | +16.2% | HTTP |
| Cold start (server boot) | 24.49 s | 24.03 s | — | one boot each |
| Warm P50 total | 100.99 s | 86.82 s | — | 4 requests |
| Warm P95 total | 250.61 s | 219.27 s | — | 4 requests |
| Peak VRAM (soak) | — | 12.84 GB alloc | — | 3 requests |
| Peak VRAM (server) | 13.76 GB | 15.55 GB | +1.8GB fused weights | reported |

## 2. Numerical Scoreboard

| Test | Result | Evidence |
|---|---|---|
| Real-weight GEMV (10 shapes) | rows1 ≡ rows4 **bitwise** | B4_SAFE_REAL_WEIGHT_NUMERICAL_GATE.json |
| Fused QKV | fused ≡ separate **bitwise** | same |
| Fused gate/up | fused ≡ separate **bitwise** | same |
| Full fixed trajectory | 96 steps × EN/ZH **bitwise** | B4_SAFE_FIXED_TRAJECTORY_REPLAY.json |
| Per-element ULP | 0 (all B4-Safe comparisons) | same |
| ABC token equality | 8/8 | SAMPLE_PRESERVATION_MATRIX.csv |
| Semantic token equality | 8/8 | same |
| PCM equality | 8/8 + server WAV identical | same + SERVER_CLIENT_E2E.json |
| Natural dual EOS | 12/12 | receipts |
| ODE32 | all songs | receipts |
| Runtime stability | 3/3 soak, 0 failure, VRAM −0.8MB | B4_SAFE_SOAK.json |
| HIP shuffle | 2-arg correct; 4-arg hazard reproduced | physical test PASS |

## 3. Recovery Scoreboard

| Asset | Status | Identity | Persistence |
|---|---|---|---|
| Model | EXACT_CONTENT_RECOVERED | sha256 matches official pin | re-download by revision |
| VAE | EXACT_CONTENT_RECOVERED | sha256 matches official pin | re-download by revision |
| B3 runtime | RECONSTRUCTED_NEW_IDENTITY | PR5 base + patch | patch + lock in git |
| B4-Safe runtime | FROZEN | runtime commit 9bab089 | patch in git |
| Evaluator | BLOCKED_MISSING_SOURCE | — | none |
| Historical traces | CONFIRMED_DATA_LOSS | — | summaries only |
| F02 assets | CONFIRMED_DATA_LOSS | — | scripts only |
| SONG receipts | SUMMARY_ONLY | — | committed report |
| armA tar | EXACT_RECOVERED | sha256 matches owner receipt | NFS |
| armB 384 WAV | EXACT_RECOVERED | per-file SHA manifest | NFS |

## 4. GitHub Delivery Scoreboard

| Mission | PR | Exact HEAD | CI | Status |
|---|---|---|---|---|
| RC7.4-RECOVER | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/43 | 587ed29 (evidence commit) | cpu-tests success | Draft, mergeable |
| RC7.4-PERF.3-SAFE | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/44 | b9c9fbc (evidence commit; final head in PR) | cpu-tests success | Draft, mergeable |
| RC7.4-CAUSE.3-GRAPH | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/45 | f00a5e9 | cpu-tests success | Draft, mergeable |
| RC807-R.2 | https://github.com/AIwork4me/YuE2-ROCm-Research/pull/46 | 42694ec | cpu-tests success (includes errata/worker/HIP static steps) | Draft, mergeable |

All four branches are based on `main`; PR42 was neither merged nor closed. The
only GitHub Actions run that failed to initialize was the standalone
`rc807r2-cpu.yml` added by the first push (0 jobs); it was removed and the same
tests were folded into the existing `cpu-tests` workflow, which now passes.

## 5. Resource accounting (measured/estimated)

- Campaign wall time: ~2h05m（22:56–01:00Z）。
- Active GPU time ≈ 38 min：kernel gate ~1m、trajectory ~1.2m、10 songs ~13m、4 long songs ~15m、soak ~3m、server 2×~1.5m、repeats ~2.5m、D2 harness ~2m。
- Idle/CPU documentation: remainder.
- Disk: model 7.26GB + VAE 0.53GB + venv ~8GB + JIT ~0.1GB + audio outputs ~0.5GB on `/data`; git delta < 2MB on `/workspace`.
- Failed/killed runs: 2 soak attempts killed by the tool process-group timeout (not runtime failures); 1 protocol-truncated en_long (abc cap 2048) excluded and rerun with 4096.
- GPU lease: exclusive use of `0xb06d0be3ca5604d6`; release recorded in GPU_LEASE_LEDGER.jsonl.

## 6. Bottom line

B4-Safe 是第一个在本机真实权重上同时通过**位级数值、固定轨迹、自然歌曲 Token/PCM 采样保持、真实 Server/Client E2E** 的加速 Runtime；但**不是** RC7.5 候选，因为五项官方音乐质量仍是 0/5。B3 继续保留为唯一“完整合格”基线。
