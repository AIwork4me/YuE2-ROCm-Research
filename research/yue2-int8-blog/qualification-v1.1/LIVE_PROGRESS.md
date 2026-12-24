# YuE2 INT8 1.2 — LIVE PROGRESS (B-only)

- **北京时间**: 2026-12-24 18:39:50 +08:00
- **UTC**: 2026-12-24T10:39:50Z
- **状态**: `PUBLISHING` / 阶段 `PUBLISHING`
- **当前任务**: GitHub publish + remote readback verification
- **GPU**: GPU0 use=9% vram=74%
- **实验臂（唯一）**: `B` (INT8 H128 + fused HIP quant; B-only mode)
- **最后成功槽位**: `B_p116_c0`
- **下一槽位**: `B_p116_c1`
- **B 生成完成（本地有效）**: 13/384; 剩余 371; 新增 A 作业 0
- **GitHub 已验证 B 记录**: 17/384; 待发布 B 0
- **失败记录**: 0; 隔离槽位: 0
- **ASR 重复（B，全部后端）**: 68/1536
- **候选五项完整**: 13/13
- **候选指标值**: 81/1920 (PER 17, SongBench 17, MuQ-MuLan 17, AllMusicCaps 17, Q3O 13); 待补 metric×candidate 任务 0
- **Q3O 权重**: 70.53/70.53 GB (100.0%)
- **实测吞吐**: 11.67 首/小时 (mean 308.6 s/candidate)
- **仅生成 ETA（B）**: 31.8 小时 （剩余 371 槽位；不含评分）
- **最近故障**: NONE
- **最近自动修复**: incremental scoring rc=0 for 13 local candidates (per,songbench,mulan,allmusiccaps,q3o)

> 仅统计 arm=B；A/R 历史资料保留但不计入分母、ETA 或判定。缺失评分保持 PENDING，永不填零。
