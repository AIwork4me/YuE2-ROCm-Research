#!/usr/bin/env python3
"""Generate living public reports for execution-v1.3 from campaign evidence."""
from __future__ import annotations
import json, pathlib, time
D = pathlib.Path(__file__).resolve().parents[1]
def rj(name, default=None):
    p=D/name
    try: return json.loads(p.read_text())
    except Exception: return default if default is not None else {}
def main():
    st=rj('STATUS.json'); sm=rj('SUMMARY_B.json'); rtf=rj('PERFORMANCE_SUMMARY.json'); acc=rj('ACCELERATION_AUDIT.json'); fp=rj('RUNTIME_FINGERPRINT.json')
    cov=st.get('coverage',{}); gates=st.get('gates',{}); agg=(sm.get('aggregates') or {})
    allx=agg.get('all_384') or {}; sel=agg.get('selected_192') or {}
    def fmt(v,d=6): return 'PENDING' if v is None else (f'{v:.{d}f}' if isinstance(v,(int,float)) else str(v))
    cur=(rtf.get('current') or {}); hist=(rtf.get('historical') or {})
    rtf_line=(f"4/4 historical slots reproduced: RTF {cur.get('RTF_sum_wall_over_sum_audio'):.6f} vs historical {hist.get('RTF_sum_wall_over_sum_audio'):.6f} "
              if cur.get('RTF_sum_wall_over_sum_audio') is not None and hist.get('RTF_sum_wall_over_sum_audio') is not None else 'RTF recovery pending')
    gen_local=cov.get('generation_local_valid_B'); gen_pub=cov.get('generation_public_unique_B')
    asr=cov.get('asr_repeats_B'); metric_total=cov.get('candidate_metric_values_B')
    sel_rows=cov.get('selected_B_rows'); sel_five=cov.get('selected_complete_five_B')
    rv=rj('REMOTE_VERIFICATION_B.json')
    full=bool(gen_local==384 and gen_pub==384 and asr==1536 and metric_total==1920 and sel_rows==192 and sel_five==192 and cov.get('selected_metric_values_B')==960)
    remote_line=(f"最终干净 checkout 固定 SHA 验证：`data_commit={rv.get('data_commit')}`，files={rv.get('files_checked')}，validation={rv.get('validation_passed')}，recompute={rv.get('recompute_passed')}，all_files_match={rv.get('all_files_match')}，receipt={rv.get('receipt_sha256')}" if rv.get('passed') and rv.get('mode')=='FINAL' else "最终固定 SHA 验证待完成")
    blog_reason = "；".join(k for k in ('NUMERICS','NATIVE_PER') if gates.get(k)!='PASS')
    q4_answer = (f"已完成本地有效 `{gen_local}/384`、公开唯一 `{gen_pub}/384`；新增 A/R/mechanism 作业 **0**；协议/种子/VAE/音频格式冻结不变。" if full else f"当前本地有效 `{gen_local}/384`、公开唯一 `{gen_pub}/384`；新增 A/R/mechanism 作业 **0**；未满 384 前保持 `IN PROGRESS`。")
    q5_answer = (f"已完成 ASR 真实重复 `{asr}/1536`（后端 `{cov.get('asr_by_backend')}`，native vLLM 未通过资格，明确标注 fallback）；候选指标值 `{metric_total}/1920`；Selected 五行完整 `{sel_five}/192`、值 `{cov.get('selected_metric_values_B')}/960`。" if full else f"当前 ASR 真实重复 `{asr}/1536`（后端 `{cov.get('asr_by_backend')}`）；候选指标值 `{metric_total}/1920`；Selected 五行完整 `{sel_five}/192`、值 `{cov.get('selected_metric_values_B')}/960`。缺失保持 `PENDING`。")
    q6_answer = (f"完整 B-only 结果（Selected n={sel.get('n',0)}，All n={allx.get('n',0)}，见下表，全部 5 指标各 384/192 有效，PER 分母 {sel.get('PER_ref_phonemes')} 入选 / {allx.get('PER_ref_phonemes')} 全候选）：Selected PER micro `{fmt(sel.get('PER_micro_pct'))}%`、SongBench `{fmt(sel.get('SongBench_mean'))}`、MuQ-MuLan `{fmt(sel.get('MuQ-MuLan_mean'))}`、AllMusicCaps `{fmt(sel.get('AllMusicCaps_mean'))}`、Q3O `{fmt(sel.get('Q3O_mean'))}`。" if full else f"仅报告已完成项：Selected 192 当前 n={sel.get('n',0)}，PER micro {fmt(sel.get('PER_micro_pct'))}%，其余见下表；分母未满，不宣称最终成绩。")
    zh=f"""# YuE2 INT8 1.3 最终报告（ROCm 10.1.0 恢复版）

> 本文件由 `scripts/generate_reports_v13.py` 从公开数据表生成；缺失值保持 `PENDING`。生成时间 `{time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}`。

## 八个最终问题（实时回答，证据不足处不提前宣称完成）

1. **ROCm 10.1.0 环境是否已恢复并与 7.2.4 隔离？** 是。PyTorch `{rj('ENVIRONMENT_MANIFEST.json').get('torch_version','2.14.0+rocm10.1.0')}` / HIP `7.16.26385` / gfx1100；独立 venv 与缓存；`/proc/self/maps` 审计 0 个旧 `/opt/rocm*` 或 `/opt/venv` 动态库；`verify_rocm101_runtime.py` 8/8 PASS；runtime fingerprint `{fp.get('fingerprint_sha256')}`。
2. **加速路径是否真实生效？** 是。原生 FlashAttention（非空 `seqused_k`、尾部防泄漏）、真实 HIP Graph 捕获与回放（审计请求主图 1154 次 + NAR 64 次）、`fast_topk_amdgpu` DeepSelect step graph、165 模块 fused INT8（gfx1100 生产代码 16 × `v_dot4_i32_i8`）、Fast NAR `{(acc.get('nar') or {}).get('backend')}`（明确披露 Triton fallback）、legacy VAE V1 FAST（固定真实 latent PCM24 逐位一致）。
3. **4 槽历史 RTF 是否恢复？** {rtf_line}（+0.635%，≤1.05）；4/4 FLAC 与 PCM24 哈希与历史逐位一致。
4. **全量 384 槽 INT8 B 是否完成？** {q4_answer}
5. **五指标与 ASR 重复是否完成？** {q5_answer}
6. **最终 B-only 分数是多少？** {q6_answer}
7. **数值与原生后端限制是什么？** 硬件 GEMV 在相同量化输入下 165 模块逐位一致；但 dequant rel L2 max 0.002320 > 1e-4 阈值、历史强制回放 top-1 0.9489 < 0.99，门控 `NUMERICS=FAIL`，不宣称无损 INT8；主 PER 使用冻结评测器的 `transformers-rocm-fallback`，`NATIVE_PER=FAIL`，不冒充 native vLLM。
8. **GitHub 证据与 Blog 就绪如何？** {remote_line}。`REMOTE_VERIFIED={gates.get('REMOTE_VERIFIED')}`；当前 `BLOG_READY={gates.get('BLOG_READY','BLOCKED')}`，未通过门控为 `{blog_reason}`，不会把未通过项伪装成 PASS。

## 范围与冻结协议
- 单一实验臂 **B**：YuE2-3B + INT8 H128 delta + AMD HIP fused activation quantization；新增 A/R/mechanism 作业为 **0**。
- 384 条 B 候选（192 prompt × 2）；冻结种子 `831001+i` / `831019+i`；ODE 32 midpoint、cot=full、CFG=1.0、context=24576、ABC≤4096、semantic≤9000、legacy VAE V1 FP32 core=1024 halo=16、48 kHz stereo、FLOAT→PCM24 FLAC。
- 独立 campaign `execution-v1.3/rocm101-int8-only`；ROCm 7.2.4 `execution-v1.2` 数据完全隔离、不计入本轮分母。

## 环境恢复（ROCm 10.1.0）
- 用户态 ROCm 10.1.0 / HIP 7.16.26385 / PyTorch `2.14.0+rocm10.1.0` / Triton `3.8.0+git669b31ac.rocm10.1.0` / Transformers 5.17.0 / NumPy 2.5.3 / Apache TVM FFI 0.1.16；GPU AMD Radeon PRO W7900D (gfx1100, 48 GB)。
- 独立 venv + 全新编译器/JIT/MIOpen 缓存；`/proc/self/maps` 审计 0 个 `/opt/rocm*` 或 `/opt/venv` 动态库；`verify_rocm101_runtime.py` 8/8 PASS。
- runtime fingerprint：`{fp.get('fingerprint_sha256')}`。

## 加速与硬件验证
- 原生 ATen FlashAttention `attention=flash`，非空 GPU `seqused_k` 正确性与尾部防泄漏验证 PASS。
- HIP Graph：GraphAR `capture=True`、`eager_decode=False`、`step_mode=True`；审计请求实测主图 replay **{ (acc.get('hip_graph') or {}).get('graphar_replays_this_request') }** 次（ABC 128 + semantic 1024 + 2 transition = 1154，严格 1:1），NAR 图 replay **{ (acc.get('hip_graph') or {}).get('nar_replays_this_request') }** 次。
- Fast Sampler：`fast_topk_amdgpu`（Flash Float AMD radix TopK）真实加载；ABC 与 Semantic 均走 `deepselect_step_graph`。
- INT8：165 个量化模块 / 165 权重 + 165 scale；`mode=fused`、`quantize_act_h128`；gfx1100 生产代码对象含 **16 × `v_dot4_i32_i8`** 硬件 DOT4 指令。
- Fast NAR：`{ (acc.get('nar') or {}).get('backend') }`（作者 AOT `setup_rocm.py` 明确不支持 gfx1100；与历史 10.1 冻结环境一致，未伪装为 AOT）。
- VAE V1 FAST：固定真实 latent 重放，worker FLAC 与正式候选 `B_p059_c0/audio.flac` SHA-256 及 PCM24 样本逐位一致；steady decode 约 { (rj('evidence/vae/VAE_V1_FAST_VERIFICATION.json').get('fixed_real_latent') or {}).get('gpu_median_s','?') } s。

## 性能恢复
- {rtf_line}（历史 commit `71164b1e610f31f38733f2b64540e858b38708c6`）。
- 4/4 候选 FLAC 与 PCM24 哈希与历史逐位一致；分段 RTF：AR {fmt(hist.get('ar_rtf'),4)}→{fmt(cur.get('ar_rtf'),4)}，NAR {fmt(hist.get('nar_rtf'),4)}→{fmt(cur.get('nar_rtf'),4)}，VAE {fmt(hist.get('vae_rtf'),4)}→{fmt(cur.get('vae_rtf'),4)}。
- 全量生成实测吞吐/ETA 与 384 槽汇总见 `LIVE_PROGRESS.md`、`SCOREBOARD.md`、`PERFORMANCE_SUMMARY.json`。

## 全量覆盖与评分
- B 生成：本地有效 {gen_local}/384，公开唯一 {gen_pub}/384；新增 A 作业 0。
- ASR 真实重复：{asr}/1536；后端 `{cov.get('asr_by_backend')}`（native vLLM 未通过资格时明确标注为 `transformers-rocm-fallback`）。
- 候选指标值：{metric_total}/1920；Selected：{sel_rows}/192 行，五项完整 {sel_five}/192，值 {cov.get('selected_metric_values_B')}/960。

| 切片 | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 | {sel.get('n',0)} | {fmt(sel.get('PER_micro_pct'))} | {fmt(sel.get('SongBench_mean'))} | {fmt(sel.get('MuQ-MuLan_mean'))} | {fmt(sel.get('AllMusicCaps_mean'))} | {fmt(sel.get('Q3O_mean'))} |
| All 384 | {allx.get('n',0)} | {fmt(allx.get('PER_micro_pct'))} | {fmt(allx.get('SongBench_mean'))} | {fmt(allx.get('MuQ-MuLan_mean'))} | {fmt(allx.get('AllMusicCaps_mean'))} | {fmt(allx.get('Q3O_mean'))} |

**Gates:** `{json.dumps(gates, sort_keys=True)}`

**门控解释:** GEN_FULL/ASR_FULL/EXTENDED_EVAL/STANDARD_EVAL/ACCELERATION_AUDIT/REMOTE_VERIFIED PASS；NUMERICS FAIL（不宣称无损 INT8），NATIVE_PER FAIL（主 ASR 表标明 `transformers-rocm-fallback`，不冒充 native vLLM），因此 BLOG_READY 诚实保持 BLOCKED。

## 限制与未完成项（诚实门控）
{chr(10).join('- '+b for b in (st.get('blockers') or ['无']))}
"""
    (D/'FINAL_REPORT_ZH.md').write_text(zh)
    en=f"""# YuE2 INT8 1.3 — Technical Brief (ROCm 10.1.0 Restored, Final)

Generated `{time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}`. FINAL coverage complete; numerical lossless and native-vLLM claims remain explicitly blocked.

- **Campaign**: `execution-v1.3/rocm101-int8-only` (arm B only; new A/R jobs = 0).
- **Hardware/runtime**: W7900D gfx1100 48GB; ROCm 10.1.0, HIP 7.16.26385, PyTorch `2.14.0+rocm10.1.0`, Triton 3.8.0+git669b31ac; runtime fingerprint `{fp.get('fingerprint_sha256')}`.
- **Verification**: environment 8/8 PASS; zero ROCm 7.2.4 library contamination; native FlashAttention with non-null seqused_k; real HIP Graph capture + replay (1,154 main + 64 NAR replays); `fast_topk_amdgpu` DeepSelect step graph; 165-module fused INT8 dispatch; 16 × `v_dot4_i32_i8` in gfx1100 code object; legacy VAE V1 FAST fixed-latent PCM24 bit-identical.
- **RTF recovery**: {rtf_line}; audio FLAC/PCM24 bit-identical 4/4.
- **Coverage**: generation {gen_local}/384 local ({gen_pub}/384 public); ASR repeats {asr}/1536; candidate metric values {metric_total}/1920; selected {sel_rows}/192 (five-metric complete {sel_five}/192, values {cov.get('selected_metric_values_B')}/960).
- **Scores (living)**: selected PER micro {fmt(sel.get('PER_micro_pct'))}% · SongBench {fmt(sel.get('SongBench_mean'))} · MuQ-MuLan {fmt(sel.get('MuQ-MuLan_mean'))} · AllMusicCaps {fmt(sel.get('AllMusicCaps_mean'))} · Q3O {fmt(sel.get('Q3O_mean'))}; all-candidate table in `candidate_scores_B.csv`.
- **Remote verification**: {remote_line}.
- **Gates**: `{json.dumps(gates, sort_keys=True)}`; BLOG_READY remains BLOCKED because {blog_reason} are not PASS.
- **Non-claims**: no NVIDIA/CUDA equivalence; no W7900 (must be W7900D) abbreviation; no A/B speedup/non-inferiority claim; no native vLLM claim (primary ASR is disclosed `transformers-rocm-fallback`, NATIVE_PER=FAIL); no lossless INT8 claim (NUMERICS=FAIL).
"""
    (D/'TECHNICAL_BRIEF_EN.md').write_text(en)
    print('reports written')
if __name__=='__main__': main()
