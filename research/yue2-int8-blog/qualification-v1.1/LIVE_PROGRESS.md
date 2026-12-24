# YuE2 INT8 1.2 — LIVE PROGRESS

- **北京时间**: 2026-12-24 16:07:42 +08:00
- **UTC**: 2026-12-24T08:07:42Z
- **状态**: `STOPPED_BY_USER` / 阶段 `STOPPED_BY_USER`
- **当前任务**: GPU work stopped by user; supervisor and all GPU processes terminated
- **GPU**: GPU0 idle (use=0%, vram=0%)
- **当前聚焦实验臂**: `B` (INT8 H128 + fused HIP quant)
- **最后成功槽位**: `B_p004_c0`
- **下一槽位（恢复后）**: `B_p004_c1`
- **聚焦生成完成（本地有效）**: 5/384 (B 组)
- **聚焦生成剩余**: 379
- **全本地有效候选（含非聚焦保留）**: 10/768 (A 5, B 5, pairs 3/384)
- **GitHub 已验证唯一记录**: 20/768（发布后）
- **待发布**: 0
- **失败记录**: 0; 隔离槽位: 0
- **原生 ASR 重复**: 48/3072
- **聚焦候选五项完整**: 0/5
- **指标值**: 50/3840 (PER 12, SongBench 12, MuQ-MuLan 12, AllMusicCaps 12, Q3O 2)
- **Q3O 下载**: 70.53/70.53 GB (100.0%)
- **最近自动修复**: GPU work stopped cleanly by user; partial B_p004_c1 quarantined; completed evidence published

> GPU 工作已按用户要求停止；恢复命令：`source $YUE2_QUAL_STATE/env.sh && bash scripts/resume_full_campaign.sh`
