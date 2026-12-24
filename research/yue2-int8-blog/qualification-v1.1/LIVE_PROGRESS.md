# YuE2 INT8 1.2 — LIVE PROGRESS (B-only)

- **北京时间**: 2026-12-24 17:18:27 +08:00
- **UTC**: 2026-12-24T09:18:27Z
- **状态**: `RUNNING` / 阶段 `RUNNING`
- **当前任务**: WSB generation batch: B_p004_c1,B_p189_c0,B_p189_c1,B_p177_c0...
- **GPU**: GPU0 use=99% vram=20%
- **实验臂（唯一）**: `B` (INT8 H128 + fused HIP quant; B-only mode)
- **最后成功槽位**: `B_p004_c0`
- **下一槽位**: `B_p004_c1`
- **B 生成完成（本地有效）**: 5/384; 剩余 379; 新增 A 作业 0
- **GitHub 已验证 B 记录**: 9/384; 待发布 B 0
- **失败记录**: 0; 隔离槽位: 0
- **ASR 重复（B，全部后端）**: 36/1536
- **候选五项完整**: 5/5
- **候选指标值**: 41/1920 (PER 9, SongBench 9, MuQ-MuLan 9, AllMusicCaps 9, Q3O 5); 待补 metric×candidate 任务 0
- **Q3O 权重**: 70.53/70.53 GB (100.0%)
- **实测吞吐**: 8.97 首/小时 (mean 401.1 s/candidate)
- **仅生成 ETA（B）**: 42.23 小时 （剩余 379 槽位；不含评分）
- **最近故障**: NONE
- **最近自动修复**: supervisor started pid=137563 mode=B-only metrics=all_five

> 仅统计 arm=B；A/R 历史资料保留但不计入分母、ETA 或判定。缺失评分保持 PENDING，永不填零。
