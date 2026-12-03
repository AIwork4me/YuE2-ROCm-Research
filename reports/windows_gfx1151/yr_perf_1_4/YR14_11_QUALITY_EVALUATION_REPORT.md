# YR14-11 官方质量评测

沿用 YR-PERF-1.0 预登记的 `ORIGINAL_PILOT_ROSTER.json`，12 个原创请求、两个种子和四个臂共 96 项。现有完整歌曲是基线复现，正式候选与 96-slot 配对尚待建立。

历史冻结发布表和 RC7 复现资料指定五项为 SongBench、PER、MuLan、AllMusicCaps 与 Q3O。完整官方 384 曲协议具有 PER 选优和模型固定值。现有 `scripts/run_official_eval.sh` 明确要求完整 384 曲回执。96-slot 评测需要保留原 frozen roster，按已批准的非劣效协议绑定同名指标和版本。

当前状态为 NOT_RUN。候选、盲听、官方评价及非劣效接受均待独立验核。历史 Q3O 的运行环境约束和 W7900 参考保持在原研究报告中。
