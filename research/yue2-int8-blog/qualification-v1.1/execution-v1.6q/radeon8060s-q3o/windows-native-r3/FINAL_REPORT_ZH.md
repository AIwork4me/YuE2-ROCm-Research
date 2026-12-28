# YuE2 INT8 1.6-Q-R3 最终报告 — Radeon 8060S Windows 原生 ROCm Q3O 全量评分

生成时间 2026-12-28T19:07:00Z。所有数字均来自 `windows-native-r3/` 证据文件（见 EVIDENCE_INDEX.md），缺失项记为 PENDING。

## 1. Windows 原生 ROCm 是否完成真实推理？
是。
Qwen3-Omni-30B-A3B-Instruct BF16 在 Windows 原生 ROCm 上完成了 384 首真实完整推理（冻结评测器在 WSL2 CPU 控制端逐字节不变，经本机 TCP 桥接调用 Windows GPU 工作进程）。

## 2. 最终 Windows / 驱动 / ROCm / PyTorch 版本
* Windows 26H2 (build 26300.10251), WSL2 WSL 2.7.10.0
* AMD 驱动 32.0.22032.6002 (2025-12-15)
* PyTorch 2.12.0+rocm7.14.1 / ROCm-HIP 7.14.60850 / Python 3.13.16（gfx1151 Windows wheel 仅有 cp313，故用 3.13.16 而非 3.12）

## 3. 8060S 是否真实参与 GPU 计算？
是：AMD Radeon(TM) 8060S Graphics，gcnArchName gfx1151，20 CU；WDDM committed 峰值 78.4 GiB，torch 峰值分配 62.7 GiB（Q3O_MEMORY_TIMELINE.csv）。

## 4. WSL2 历史数值异常是否在 Windows 复现？
重启前（长 uptime、重负载后）原生 Windows 复现了同一故障族（11/11 进程：`ceil(12148/100).long()`→1123218688、和减半、argmax 错误）；2026-12-27 21:58 重启后 8/8 独立进程 × 30 轮 × 76 项 CPU 对照全部通过。结论：故障是平台*状态*相关的，不是 kernel 或硬件固有缺陷。正式运行把 15 项平台 canary 绑定到每首回执（生成前后各一次），校验器拒绝 canary 未通过的回执。
证据：WINDOWS_PLATFORM_BASELINE.json、WINDOWS_NUMERICAL_VALIDATION.md；本轮 384/384 首回执 canary 全通过。

## 5. GPU 常驻层与流式层
42 层常驻 / 6 层流式（engine variant ROCM_PORTED_Q3O_SDPA_WIN_R3+HYBRID_DISK）。30/18、33/15、36/12、42/6 已验证可给出与全常驻相同的输出（B_p020_c1 全部 3.888888888888889/130 tokens）。

## 6. 是否使用 CPU Offload？
否。cpu_offload=False；仅 vision encoder 常驻 CPU 且从不执行。

## 7. Audio Tower 是否正确处理全部音频？
是：B_p020_c1.f32 12148 帧 → [1579, 2048]，GPU bf16 vs CPU bf16 rel_l2 0.01677；B_p112_c1.f32 36000 帧 → [4680, 2048]，GPU bf16 vs CPU bf16 rel_l2 0.01684。每次前向前用 CPU 整数参考校验 chunk 数与 after-CNN 长度（12148 帧 → 122 chunks → 1579 行）。
全部 384 首回执的 feature_frames == ceil(input_samples/160)，input_samples 与独立解码的完整音频长度逐一绑定。

## 8. Talker / Code2Wav / Vision 是否实际加载？
talker_loaded=False，code2wav_loaded=False（enable_audio_output=False，官方 __init__ 不实例化）；vision 已加载到 CPU（538631408 参数，device ['cpu']）但前向调用次数 0（音频路径不触达，hook 会在被调用时报错）。

## 9. 384 首 Q3O 评分是否全部完成？
384/384 有效（coverage_full=True，缺失 0，无效 0，单一 engine variant=True，单一 runtime fingerprint=True）。

## 10. Q3O 均值及七项子评分
* All 384：均值 4.702172，中位数 5.000000，标准差 0.564272，P5 3.625000，P95 5.000000，95% CI 4.621309 – 4.774462
  * vocal_timbre: 均值 4.824701，中位数 5.000000，std 0.566699，n=251（不适用 133）
  * vocal_gender: 均值 4.976744，中位数 5.000000，std 0.214825，n=258（不适用 126）
  * genre: 均值 4.549072，中位数 5.000000，std 0.895233，n=377（不适用 7）
  * mood: 均值 4.897906，中位数 5.000000，std 0.519990，n=382（不适用 2）
  * inst: 均值 4.661491，中位数 5.000000，std 0.889717，n=322（不适用 62）
  * tempo: 均值 4.838710，中位数 5.000000，std 0.521970，n=279（不适用 105）
  * key: 均值 0.650000，中位数 0.000000，std 1.328830，n=20（不适用 364）
* Selected 192：均值 4.709890，中位数 5.000000，95% CI 4.628486 – 4.783624

## 11. WildSongBench 五项最终成绩
| 集合 | PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O | 有效格 |
|---|---|---|---|---|---|---|
| All 384 | 17.755349% | 6.709830 | 0.501164 | 0.405755 | 4.702172 | 1920/1920 |
| Selected 192 | 8.410751% | 6.720979 | 0.503760 | 0.409897 | 4.709890 | 960/960 |
PER / SongBench / MuQ-MuLan / AllMusicCaps 复用 v1.5 正式数据并独立复算（Native PER 选优 192/192 不变）；Q3O 为本轮 Windows 原生真实评分。中英文分层与 bootstrap CI 见 WSB_LANGUAGE_BREAKDOWN.csv / WSB_BOOTSTRAP_CI.csv / Q3O_DISTRIBUTION.json。

## 12. 与历史 W7900D 同音频结果的差异
可比集合 223 首：分数完全一致 177 首，平均 |Δ| 0.062591，最大 |Δ| 0.916667，配对均值差 0.017109（95% CI [-0.0038889181057375983, 0.03818635869550472]），Pearson 0.963400。prompt tokens 完全一致 223 首。**不宣称跨设备严格等价**：自由文本推理在 bf16 kernel 差异下分叉；Windows 结果作为独立运行时协议单列，不混入历史成绩。

## 13. 全量耗时、平均单曲耗时与峰值内存
* 推理秒/首（引擎计时）：均值 137.3，P50 138.8，P95 221.5
* 全量墙钟 39242 s（10.90 h），尝试次数 1，重试 0
* 峰值：torch 分配 62.7 GiB，WDDM committed 78.4 GiB，工作进程私有字节 86.3 GiB

## 14. GitHub PR / HEAD SHA / 证据入口
PR #59（https://github.com/AIwork4me/YuE2-ROCm-Research/pull/59），分支 validation/yue2-int8-v16q-8060s-q3o；HEAD SHA 见 REMOTE_VERIFICATION.json 的 `head_sha`；证据入口：research/yue2-int8-blog/qualification-v1.1/execution-v1.6q/radeon8060s-q3o/windows-native-r3/EVIDENCE_INDEX.md。

## 15. 远端独立复算是否通过？
PASS（REMOTE_VERIFICATION.json：{"schema": "yue2-r3-remote-verification/1", "head_sha": "2b327712157386c4afc4cd7ad7aac779e07efdf5", "checks": {"sha256_manifest": {"passed": true, "n_listed": 55, "mismatched": [], "unlisted": []}, "q3o_score_recompute": {"passed": true, "rows": 384, "bad": []}, "candidate_identity_384": {"passed": true, "registry": 384, "bad": [], "runtime_fingerprints": ["53b4d5a1c4193ccd82be36904442d56e7b9f6c3b524daff6e55952df08b2eb88"], "engine_variants": ["ROCM_PORTED_Q3O_SDPA_WIN_R3+HYBRID_DISK"], "languages": {"zh": 188, "en": 196}}, "coverage_full": {"passed": true, "valid_complete": 384}, "selection_1）

## 16. AMD Blog 质量评分引用资格
具备：384/384 真实 Q3O 评分、五项 1920/1920 与 960/960、远端 clean-clone 复算通过、证据完整可复算。

## 校准（§9）
校准集 8 首 × 重复：全部逐位一致（Q3O_CALIBRATION.csv / Q3O_REPEATABILITY.json）。

