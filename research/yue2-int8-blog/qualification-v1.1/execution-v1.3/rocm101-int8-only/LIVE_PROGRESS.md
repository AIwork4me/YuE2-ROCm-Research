# YuE2 INT8 1.3 — LIVE PROGRESS (B-only, execution-v1.3/rocm101-int8-only)

- **北京时间**: 2026-12-24 22:55:54 +08:00
- **UTC**: 2026-12-24T14:55:54Z
- **状态**: `RUNNING` / 阶段 `RUNNING`
- **当前任务**: WSB generation batch: B_p154_c1,B_p034_c0,B_p034_c1,B_p046_c0...
- **GPU**: GPU0 use=100% vram=45%
- **实验臂（唯一）**: `B` (INT8 H128 + fused HIP quant; B-only mode)
- **最后成功槽位**: `B_p183_c1`
- **下一槽位**: `B_p034_c1`
- **B 生成完成（本地有效）**: 6/384; 剩余 378; 新增 A 作业 0
- **GitHub 已验证 B 记录**: 6/384; 待发布 B 0
- **失败记录**: 0; 隔离槽位: 0
- **ASR 重复（B，全部后端）**: 16/1536
- **候选五项完整**: 4/6
- **候选指标值**: 20/1920 (PER 4, SongBench 4, MuQ-MuLan 4, AllMusicCaps 4, Q3O 4); 待补 metric×candidate 任务 10
- **Q3O 权重**: 70.53/70.53 GB (100.0%)
- **实测吞吐**: 17.38 首/小时 (mean 207.1 s/candidate)
- **仅生成 ETA（B）**: 21.75 小时 （剩余 378 槽位；不含评分）
- **最近故障**: NONE
- **最近自动修复**: supervisor started pid=438842 mode=B-only metrics=all_five

> 仅统计 arm=B；A/R 历史资料保留但不计入分母、ETA 或判定。缺失评分保持 PENDING，永不填零。
