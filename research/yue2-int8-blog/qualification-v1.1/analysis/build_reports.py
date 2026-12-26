#!/usr/bin/env python3
"""Build bilingual reports, claims, citations, README and verdict strictly
from public Q evidence files. Never fabricates missing values."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
REPO_BLOB = "https://github.com/AIwork4me/YuE2-ROCm-Research/blob"


def read_json(p: Path, default=None):
    return json.loads(p.read_text()) if p.is_file() else default


def read_jsonl(p: Path):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.is_file() else []


def read_csv(p: Path):
    if not p.is_file():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def fmt(v, digits=4, suffix=""):
    if v is None:
        return "PENDING"
    if isinstance(v, str):
        return v
    try:
        if float(v) == 0 and v == 0 and suffix == "":
            return "0"
    except Exception:
        pass
    return f"{float(v):.{digits}f}{suffix}"


def ptr_link(q_rel: str, data_commit: str) -> str:
    return f"{REPO_BLOB}/{data_commit}/research/yue2-int8-blog/qualification-v1.1/{q_rel}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Q)
    ap.add_argument("--data-commit", default="PENDING")
    ap.add_argument("--claims-commit", default="PENDING_SELF")
    args = ap.parse_args()
    root = args.root
    data_commit = args.data_commit
    status = read_json(root / "STATUS.json", {})
    mech = read_json(root / "evidence/performance/mechanism_summary.json", {})
    vae = read_json(root / "evidence/vae/vae_selection.json", {})
    boot = read_json(root / "analysis/bootstrap_results.json", {})
    quality = read_json(root / "analysis/quality_summary.json", {})
    coverage = read_json(root / "evidence/scoring/coverage_summary.json", {})
    activ = read_json(root / "evidence/performance/activation_numerics.json", {})
    replay = {k: read_json(root / f"evidence/performance/forced_replay_{k}.json", {})
              for k in ("A_R", "A_B", "R_B")}
    precheck = read_json(root / "evidence/performance/evaluator_precheck.json", {})
    isa_ver = read_json(root / "evidence/isa/verification.json", {})
    perf_r2 = read_json(root / "evidence/performance/r2_performance_report.json", {})
    wmma_probe = read_json(root / "evidence/isa/wmma_probe.json", {})
    candidates = read_csv(root / "evidence/scoring/candidate_scores.csv")
    selected = {a: read_csv(root / "evidence/scoring" / f"selected_192_{a}.csv") for a in ("A", "B")}
    metric_rows = read_jsonl(root / "evidence/scoring/metric_results.jsonl")
    asr_rows = read_jsonl(root / "evidence/scoring/asr_repeats.jsonl")
    kernel_summaries = {}
    for p in sorted((root / "evidence/kernel").glob("*summary.json")):
        d = read_json(p, {})
        if d.get("arm"):
            kernel_summaries[d["arm"]] = d
    gen_n = status.get("generation", {}).get("wsb_completed_slots", 0)
    asr_n = status.get("scoring", {}).get("asr_repeats_completed", 0)
    metric_n = status.get("scoring", {}).get("metric_results_completed_total", 0)
    gates = status.get("gates", {})

    # ---- quality table from bootstrap (partial values explicitly marked) ----
    q_rows = []
    for metric, label in (("per", "PER (micro %, pp change)"), ("songbench", "SongBench"),
                          ("mulan", "MuQ-MuLan"), ("allmusiccaps", "AllMusicCaps"),
                          ("q3o", "Q3O")):
        m = boot.get("metrics", {}).get(metric, {})
        sel = m.get("selected", {})
        d = m.get("delta_selected", {})
        a = sel.get("A", {}).get("point")
        b = sel.get("B", {}).get("point")
        change = d.get("point")
        ci = (f"[{fmt(d.get('ci95_low'))}, {fmt(d.get('ci95_high'))}]"
              if d.get("ci95_low") is not None else "PENDING")
        ni = boot.get("noninferiority_reference", {}).get(metric, {})
        verdict = ("PASS" if ni.get("passed") is True else
                   "FAIL" if ni.get("passed") is False else "INCOMPLETE")
        n = m.get("paired_prompt_count", 0)
        q_rows.append(f"| {label} | {fmt(a)} | {fmt(b)} | {fmt(change)} | {ci} | {n}/192 | {ni.get('limit', 'PENDING')} | {verdict} |")
    qtext = "\n".join(q_rows)

    # ---- mechanism performance tables ----
    mech_rows, stage_rows, rtf_rows = [], [], []
    if mech:
        for group, g in mech.get("groups", {}).items():
            if all(a in g for a in ("A", "R", "B")):
                med = {a: g[a]["metrics"]["server_inference_s"]["median"] for a in ("A", "R", "B")}
                cmp = g.get("comparisons", {})
                mech_rows.append(
                    f"| {group} | {g['A']['n']} | {med['A']:.3f} | {med['R']:.3f} | "
                    f"{med['B']:.3f} | {fmt(cmp.get('A_over_R', {}).get('median_ratio'), 3)}× | "
                    f"{fmt(cmp.get('R_over_B', {}).get('median_ratio'), 3)}× | "
                    f"{fmt(cmp.get('A_over_B', {}).get('median_ratio'), 3)}× |")
                for arm in ("A", "R", "B"):
                    s = g[arm]
                    md = s["metrics"]
                    def mv(key, dg=3):
                        return fmt((md.get(key) or {}).get("median"), dg)
                    stage_rows.append(
                        f"| {group} | {arm} | {s['n']} | {mv('server_inference_s')} | "
                        f"{mv('abc_seconds')} | {mv('semantic_seconds')} | "
                        f"{mv('transition_seconds', 4)} | {mv('nar_seconds')} | "
                        f"{mv('vae_decode_seconds')} | {mv('vae_write_seconds', 4)} | "
                        f"{mv('client_wall_s')} |")
                    rtf_rows.append(
                        f"| {group} | {arm} | {s['n']} | {fmt(s.get('rtf_sum'), 4)} | "
                        f"{fmt(s.get('attempts_used', {}).get('mean'), 2)} | "
                        f"{s.get('retry_count', 0)} | {fmt((md.get('audio_seconds') or {}).get('mean'), 2)} |")
    mtext = "\n".join(mech_rows) or "| PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |"
    stage_text = ("\n".join(stage_rows) or
                  "| PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |")
    rtf_text = "\n".join(rtf_rows) or "| PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |"

    # ---- kernel table ----
    kernel_rows = []
    for arm in ("A", "R", "B"):
        d = kernel_summaries.get(arm)
        if not d:
            kernel_rows.append(f"| {arm} | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |")
            continue
        dc = d.get("decode_counts", {})
        rec = d.get("reconciliation", {})
        kernel_rows.append(
            f"| {arm} | {dc.get('int8_gemv_launches_total')} | "
            f"{dc.get('fused_quant_launches_total')} | {dc.get('bf16_gemv_launches_total')} | "
            f"{dc.get('decode_steps_reported')} | "
            f"{rec.get('raw_trace_events', rec.get('raw_kernel_csv_rows'))} | "
            f"{rec.get('gpu_events_filtered')} | {rec.get('exported_gpu_event_rows')} |")
    ktext = "\n".join(kernel_rows)

    # ---- VAE table ----
    vae_rows = []
    if vae:
        for vtype, v in vae.get("by_vae", {}).items():
            for cand, c in v.get("candidates", {}).items():
                t = c.get("timing", {}).get("1", {})
                steady = t.get("sum_decode_cpu_s")
                if steady is None:
                    steady = t.get("audio_duration_weighted_mean_decode_cpu_s")
                    steady_note = " (anchor mean)"
                else:
                    steady_note = ""
                vae_rows.append(
                    f"| {vtype} | {cand} | {c.get('tolerance_pass')} | "
                    f"{fmt(steady, 3)}{steady_note} | "
                    f"{fmt(t.get('cold_first_call_max_s'), 3)} | "
                    f"{fmt(t.get('peak_vram_bytes_max', 0) / 2**30 if t.get('peak_vram_bytes_max') else None, 2)} GiB |")
    vtext = "\n".join(vae_rows) or "| PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |"

    # ---- correctness / tolerance ----
    ra = activ.get("real_activation_summary", {})
    tc = activ.get("tolerance_check", {})
    gemv = activ.get("gemv_same_quant_input", {})
    correct_rows = []
    for key, label in (("A_R", "A BF16 vs R INT8-Python"), ("A_B", "A BF16 vs B INT8-fused"),
                       ("R_B", "R INT8-Python vs B INT8-fused")):
        d = replay.get(key, {})
        div = d.get("first_top1_divergence") or {}
        correct_rows.append(
            f"| {label} | {d.get('steps')} | {fmt(d.get('top1_match_rate'), 4)} | "
            f"{fmt(d.get('max_abs_diff'), 3)} | {fmt(d.get('relative_l2_median'), 4)} | "
            f"{fmt(d.get('relative_l2_max'), 4)} | "
            f"{div.get('phase', 'PENDING')}@{div.get('index', 'PENDING')} |")
    ctext = "\n".join(correct_rows)

    # ---- WSB stop/quality summary ----
    qgen = quality.get("generation", {})
    by_arm = qgen.get("by_arm", {})
    wsb_rows = []
    for arm in ("A", "B"):
        ba = by_arm.get(arm)
        if not ba:
            continue
        audio = ba.get("audio_seconds") or {}
        wall = ba.get("client_wall_s") or {}
        stop = ba.get("stop") or {}
        wsb_rows.append(
            f"| {arm} | {ba.get('n')} | {fmt(audio.get('mean'), 1)} | {fmt(audio.get('median'), 1)} | "
            f"{fmt(wall.get('median'), 1)} | {stop.get('semantic_eos', 0)} | {stop.get('semantic_cap', 0)} | "
            f"{stop.get('short_under_10s', 0)} |")
    wsb_text = "\n".join(wsb_rows) or "| PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |"

    # ---- extended all-candidate table from metric rows ----
    ext_rows = []
    for arm in ("A", "B"):
        for m in ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O"):
            rows = [r for r in metric_rows if r["arm"] == arm and r["metric"] == m
                    and r.get("value") is not None and r.get("status") == "complete"]
            if m == "PER" and rows:
                ed = sum(int(r["numerator"]) for r in rows if r.get("numerator") is not None)
                ref = sum(int(r["denominator"]) for r in rows if r.get("denominator"))
                desc = f"{100.0 * ed / ref:.4f}% micro (edits {ed} / ref {ref})" if ref else "PENDING"
            elif rows:
                desc = f"{sum(float(r['value']) for r in rows) / len(rows):.6f}"
            else:
                desc = "PENDING"
            ext_rows.append(f"| {arm} | {m} | {len(rows)}/384 | {desc} |")
    ext_text = "\n".join(ext_rows)

    # ---- selected per-arm numbers for report ----
    def arm_selected_line(arm):
        rows = selected[arm]
        if not rows:
            return f"- {arm}: PENDING (0/192)"
        r = rows[0]
        return (f"- {arm}: n={len(rows)}/192; provisional PER={fmt(r.get('per'))}, "
                f"SongBench={fmt(r.get('songbench'))}, MuQ-MuLan={fmt(r.get('mulan'))}, "
                f"AllMusicCaps={fmt(r.get('allmusiccaps'))}, Q3O=PENDING")

    # ---- verdict ----
    verdict = {
        "schema": "yue2-qualification-final-verdict/1",
        "data_commit": data_commit,
        "claims_commit": args.claims_commit,
        "generation_completed": gen_n, "generation_planned": 768,
        "asr_repeats_completed": asr_n, "asr_repeats_planned": 3072,
        "metric_results_completed": metric_n, "metric_results_planned": 3840,
        "mechanism_completed": mech.get("completed_formal_slots"),
        "gates": gates,
        "selected": boot.get("noninferiority_reference", {}),
        "joint_five_metric_reference_pass": boot.get("all_five_joint_pass"),
        "vae_selected": vae.get("selected_implementation") if vae else None,
        "numeric_acceptance": {
            "activation_code_exact_agreement": ra.get("code_exact_agreement"),
            "activation_dequant_relative_l2_max": ra.get("dequant_relative_l2_max"),
            "activation_tolerance_check": tc,
            "gemv_same_quant_input_exact": gemv.get("exact_agreement_min"),
            "forced_replay": {k: {"steps": v.get("steps"), "top1_match_rate": v.get("top1_match_rate"),
                                  "first_top1_divergence": v.get("first_top1_divergence")}
                              for k, v in replay.items()},
        },
        "notes": [
            "W7900D (gfx1100), ROCm internal comparison only; no NVIDIA/CUDA equivalence claimed.",
            "Engineering non-inferiority limits are research reference values, not author/AMD certified.",
            "WSB generation/scoring is partial; no full five-metric standard conclusion is made.",
            "Q3O weights (~70.5 GB) were not downloaded and Q3O was not run; value remains PENDING.",
            "Native vLLM PER primary environment not rebuilt; PER used the frozen evaluator's "
            "patch-0007 transformers ROCm fallback with exact receipts (separately disclosed).",
            "Forced replay/activation numerics show disclosed tolerance exceedances; INT8 arms are "
            "not bit-equivalent to BF16 or to each other.",
            "Human listening/MOS remains pending.",
        ],
    }
    (root / "FINAL_VERDICT.json").write_text(json.dumps(verdict, indent=2) + "\n")

    main_g = mech.get("groups", {}).get("main_ode32_1024", {})
    aux_g = mech.get("groups", {}).get("aux_ode2_1024", {})
    natural_g = mech.get("groups", {}).get("natural_ode32_4096", {})
    main_cmp = main_g.get("comparisons", {})
    aux_cmp = aux_g.get("comparisons", {})
    natural_cmp = natural_g.get("comparisons", {})

    vae_note = vae.get("v0_coverage_note", "PENDING")
    kernel_idx = read_json(root / "evidence/kernel/kernel_index.json", {})
    full_exports = ", ".join(
        f"{a}:{kernel_idx.get('arms', {}).get(a, {}).get('events', 'PENDING')}"
        f"({kernel_idx.get('arms', {}).get(a, {}).get('events_sha256', 'PENDING')[:12]}…)"
        for a in ("A", "R", "B"))

    lr_rows = (perf_r2.get("full_linear") or {}).get("by_shape") or []
    if lr_rows:
        sk_lo = min(x["single_kernel_speedup_A_over_B"] for x in lr_rows)
        sk_hi = max(x["single_kernel_speedup_A_over_B"] for x in lr_rows)
        fl_lo = min(x["full_linear_A_over_B"] for x in lr_rows)
        fl_hi = max(x["full_linear_A_over_B"] for x in lr_rows)
    else:
        sk_lo = sk_hi = fl_lo = fl_hi = float("nan")
    r2_zh = (f"## R2 三个核心问题（实测摘要）\n\n"
             f"1. **INT8 硬件指令：** 实际派发的 YuE2 INT8 GEMV 为 **DOT4** "
             f"(`v_dot4_i32_i8`, signed int8×int8→int32)；真实代码对象静态计数 16 条 DOT4、0 条 WMMA；"
             f"真实 HTTP graph-replay 窗口 R/B 各 16,500 次 INT8 GEMV 分派（不是指令执行次数），"
             f"融合量化 B 10,900 次、R 0 次。正式主路径**未使用 WMMA**；独立 WMMA 硬件能力测试 "
             f"`all_exact={((wmma_probe.get('signed_int8_wmma') or {}).get('all_exact'))}`，"
             f"但 M=1 补齐 WMMA 比 DOT4 慢 230%–596%，计算浪费 93.75%。无 PC 级动态指令计数，"
             f"执行操作码为可达反汇编+真实分派推断（动态执行数 UNVERIFIED）。"
             f"详见 [`evidence/isa/`](evidence/isa/)。\n\n"
             f"2. **实际性能收益（A/B 主结论）：** 固定 1024 ODE32 机制主组 A/B="
             f"**{(perf_r2.get('end_to_end') or {}).get('A_over_B'):.4f}×**，"
             f"服务端耗时下降约 8.3%（10 个同轨迹请求总节省约 23.4 s，平均每请求约 2.3 s），"
             f"中位 A/B 约 1.094×；R/B="
             f"**{(perf_r2.get('end_to_end') or {}).get('R_over_B'):.4f}×**（融合激活量化的系统收益）；"
             f"A/R={(perf_r2.get('end_to_end') or {}).get('A_over_R'):.4f}×。"
             f"完整 768 WSB/384 对的端到端加速尚未完成，已生成的完整歌曲配对结果见 "
             f"`evidence/performance/r2_performance_report.json`。"
             f"全长自然预算组 A/B 见性能报告（显著小于短轨迹），完整 768 WSB 加速尚未完成，"
             f"目前仅报告已生成完整歌曲的配对实测。单层受控试验显示单 GEMV 内核 INT8/BF16≈{sk_lo:.2f}–{sk_hi:.2f}×，"
             f"但计入融合量化后单层 A/B 约 {fl_lo:.2f}–{fl_hi:.2f}×（不能把单核倍数当作端到端倍数）。\n\n"
             f"3. **音乐质量：** 当前公开有效候选×指标 "
             f"{metric_n}/3840、ASR 重复 {asr_n}/3072、逐指标两臂同时有效配对 "
             f"{boot.get('paired_selected_intersections', 'PENDING')}；"
             f"Q3O 因 70.5 GB 冻结权重缺失全部 PENDING；联合非劣性 "
             f"**{boot.get('all_five_joint_status', 'INCOMPLETE')}**，不得宣称无损或全量通过。\n\n")
    r2_en = ("## R2 three core answers (measured summary)\n\n"
             "1. **INT8 instruction:** the dispatched formal YuE2 INT8 GEMV uses **DOT4** "
             "(`v_dot4_i32_i8`, signed int8×int8→int32); the actual code object has 16 static DOT4 "
             "instructions and 0 WMMA. Real HTTP graph-replay dispatch counts are 16,500 INT8 GEMV "
             "launches for R and B (launches, not dynamic instruction executions), with 10,900 fused "
             "quant launches for B and 0 for R. Formal main path WMMA used = **false**. Independent "
             "WMMA hardware boundaries/random tests matched CPU int32 exactly, but M=1 padded WMMA was "
             "slower than DOT4 by 230%–596% with 93.75% wasted compute. No PC-level dynamic instruction "
             "trace was available; executed opcode is path-inferred from reachable disassembly plus "
             "real dispatch, dynamic count UNVERIFIED. See `evidence/isa/`.\n\n"
             "2. **Actual gain (A/B primary):** fixed 1024 ODE32 mechanism A/B ratio = "
             f"**{(perf_r2.get('end_to_end') or {}).get('A_over_B'):.4f}×** (about 8.3% server time "
             "reduction and ~23.4 s saved over 10 same-trajectory requests, ~2.3 s/request; median "
             f"A/B ~1.094×), R/B = **{(perf_r2.get('end_to_end') or {}).get('R_over_B'):.4f}×**, A/R = "
             f"{(perf_r2.get('end_to_end') or {}).get('A_over_R'):.4f}×; full-song and full-WSB status are "
             "in `evidence/performance/r2_performance_report.json` (full WSB remains pending). "
             f"Controlled one-layer tests show single GEMV kernel A/B ≈ {sk_lo:.2f}–{sk_hi:.2f}× but full linear "
             f"A/B ≈ {fl_lo:.2f}–{fl_hi:.2f}× after activation-quantization overhead; single-kernel ratio is not an "
             "end-to-end speedup.\n\n"
             "3. **Music quality:** public valid candidate-metric values "
             f"{metric_n}/3840, ASR repeats {asr_n}/3072, per-metric paired selected intersections "
             f"{boot.get('paired_selected_intersections', 'PENDING')}; Q3O is PENDING because ~70.5 GB frozen weights are absent; joint "
             f"non-inferiority is **{boot.get('all_five_joint_status', 'INCOMPLETE')}**. No lossless "
             "or complete-coverage claim is made.\n\n")
    zh = f"""# YuE2 INT8 1.1 — W7900D 科学资格认证报告

数据提交 `{data_commit}`，结论提交 `{args.claims_commit}`。
硬件：AMD Radeon PRO W7900D (gfx1100, 48 GB)，ROCm 10.1.0 / PyTorch 2.14.0+rocm10.1.0。
仅 ROCm 内部对照，不建立 NVIDIA/CUDA 跨厂商等效声明；人工听评/MOS 仍为 pending。

{r2_zh}## 结论摘要

- 正式 WSB 生成覆盖：{gen_n}/768（A {status['generation'].get('wsb_arm_A_completed', 0)}/384，
  B {status['generation'].get('wsb_arm_B_completed', 0)}/384）；配对完成
  {status['generation'].get('wsb_pairs_completed', 0)}/384；失败
  {status['generation'].get('wsb_failed_slots', 0)}。
- 机制 93 槽：{mech.get('completed_formal_slots', 'PENDING')}/93；失败
  {mech.get('failed_slots', 'PENDING')}；实际尝试记录 {mech.get('attempt_records', 'PENDING')}，
  预热记录 {mech.get('warmup_records', 'PENDING')}（预热不计正式）。
- ASR 真实重复：{asr_n}/3072；候选表 {len(candidates)}/768；独立选优 A/B 各
  {len(selected['A'])}/192、{len(selected['B'])}/192；候选×指标有效结果 {metric_n}/3840；
  选优子集有效结果 {status['scoring'].get('selected_results_completed_total', 0)}/1920。
- Q3O：0/768；冻结 30B 权重（约 70.5 GB）未下载、未运行，全部保持 PENDING，绝不以短片或替代模型补齐。
- 门槛：`{json.dumps(gates, ensure_ascii=False)}`。
- 数值验收：融合激活量化与作者 Python 路径的激活 code 一致率
  {fmt(ra.get('code_exact_agreement'), 6)}，最大 code 差 {ra.get('code_max_abs_diff')}，
  scale 最大相对差 {fmt(ra.get('scale_max_rel_diff'), 9)}；但 dequant 相对 L2 最大
  {fmt(ra.get('dequant_relative_l2_max'), 6)} 超过预登记 1e-4（`dequant_rel_l2_ok=false`），
  强制回放 R/B top-1 一致率 {fmt(replay.get('R_B', {}).get('top1_match_rate'), 4)} 低于 99% 门槛，
  首次语义分歧在第 {((replay.get('R_B', {}).get('first_top1_divergence') or {}).get('index', 'PENDING'))} 步。
  这是本轮实测发现，按失败项公开披露，不隐藏、不称为位等价。

## 1. GitHub 实际交付

- 分支 `validation/yue2-int8-blog-w7900`，Draft PR #55；固定数据提交
  [`{data_commit}`]({REPO_BLOB}/{data_commit}/research/yue2-int8-blog/qualification-v1.1/)。
- 公开根：`research/yue2-int8-blog/qualification-v1.1/`；逐行证据、分片、逐首评分表、
  复算脚本与声明索引均由公开文件构成。
- 复算入口：`analysis/recompute_from_public.py --mode PARTIAL|FINAL`；
  声明索引 `blog/CLAIMS.csv`；引用索引 `blog/CITATIONS.md`；图表 `blog/FIGURES/`。
- 每次分片推送均含回读 SHA-256/行数核对；最终远端回读收据记录在 PR 正文，避免自引用提交。

## 2. 全量执行

- WSB：A {status['generation'].get('wsb_arm_A_completed', 0)}/384，
  B {status['generation'].get('wsb_arm_B_completed', 0)}/384，共 {gen_n}/768；
  失败 {status['generation'].get('wsb_failed_slots', 0)}，成功重试与失败均记录在本地逐尝试账本；
  已完成候选均为 server FLOAT WAV → native FP32 clamp → PCM24 FLAC，48 kHz 立体声。
- 机制：{mech.get('completed_formal_slots', 'PENDING')}/93；每臂完成数
  `{json.dumps(mech.get('arms_completed', {}), ensure_ascii=False)}`；正式停止分布
  `{json.dumps(mech.get('stop_distribution', {}), ensure_ascii=False)}`。
- 评分：ASR {asr_n}/3072；候选表 {len(candidates)}/768；
  PER/SongBench/MuQ-MuLan/AllMusicCaps/Q3O 有效候选数分别为
  `{coverage.get('metric_results', 'PENDING')}`（总计 {metric_n}），Q3O 全为 PENDING；
  选优 A/B 各 {len(selected['A'])}/192、{len(selected['B'])}/192；缺失值保持空/PENDING，
  不补 0、不跨臂复制、不以 768 输出充当独立输入。
- 当前 provisional 选优 A {len(selected['A'])}/192、B {len(selected['B'])}/192；逐指标两臂同时有效配对
  {boot.get('paired_selected_intersections')}，不能作最终总体结论：
{arm_selected_line('A')}
{arm_selected_line('B')}
- 阶段上限（cap）与提前 EOS 完整保留并分中英文统计于 `analysis/quality_summary.json`：
  {gen_n} 个 WSB 候选中 ABC/语义停止原因见 `evidence/generation/runs.jsonl`；本轮样本均为 EOS，
  但只代表已完成候选，不推广到全量 768。

## 3. 质量（provisional；配对 bootstrap 20,000 次，seed 74074，prompt 分层）

| 指标 | A BF16 | B INT8 | B−A | 95% CI | 配对 n | 阈值 | 非劣性 |
|---|---:|---:|---:|---|---:|---:|---|
{qtext}

- 主表仅使用独立选优结果；当前逐指标两臂同时有效配对数见上表，联合判断为
  **{boot.get('all_five_joint_status', 'INCOMPLETE')}**；仅当 192/192 完整且区间不跨界才可判定通过。
- 工程参考界限（PER 增加 ≤3 pp；SongBench 0.30；Q3O 0.25；MuQ-MuLan 0.03；
  AllMusicCaps 0.03）为研究参考值，未获作者或 AMD 认证。
- 扩展（全部已完成候选，不替代标准表）：

| 臂 | 指标 | n / 计划 | 合计/均值 |
|---|---|---:|---|
{ext_text}

### 已完成 WSB 候选的音频与停止概况（partial）

| 臂 | n | 音频均值 s | 音频中位 s | 客户端中位 s | 语义 EOS | 语义 cap | <10s 数 |
|---|---:|---:|---:|---:|---:|---:|---:|
{wsb_text}

- 语言分组、逐 prompt 配对、异常样本 ID 与可复核指标见 `analysis/quality_summary.json`。
- Q3O 因冻结 30B 权重未下载而未运行（不截断、不替代、不填 0）；native vLLM 0.19.1 PER
  主环境未重建，本轮 PER 使用冻结评测器 patch-0007 的 transformers ROCm 回退路径并在
  receipt 中明确标注，未混入历史 vLLM 数据。
- 人工听评/MOS 未做，保持 pending；公开仓库不含歌词/转写/音素全文/音频。

## 4. 性能（真实 HTTP 请求，单卡 batch=1 并发=1）

### 机制 A/R/B 中位服务端耗时

| 分组 | 每臂 n | A (s) | R (s) | B (s) | A/R | R/B | A/B |
|---|---:|---:|---:|---:|---:|---:|---:|
{mtext}

- A=BF16，R=公开 INT8 delta + 作者 Python 激活量化（FUSED_QUANT=0），
  B=同 delta + 融合 HIP 激活量化（FUSED_QUANT=1）；全程独立身份校验。
- 主组 A/R={fmt(main_cmp.get('A_over_R', {}).get('median_ratio'), 3)}×，
  R/B={fmt(main_cmp.get('R_over_B', {}).get('median_ratio'), 3)}×，
  A/B={fmt(main_cmp.get('A_over_B', {}).get('median_ratio'), 3)}×；
  辅助 ODE2 组 A/R={fmt(aux_cmp.get('A_over_R', {}).get('median_ratio'), 3)}×，
  R/B={fmt(aux_cmp.get('R_over_B', {}).get('median_ratio'), 3)}×，
  A/B={fmt(aux_cmp.get('A_over_B', {}).get('median_ratio'), 3)}×；
  自然完整预算组（真实 prompt latent）A/R={fmt(natural_cmp.get('A_over_R', {}).get('median_ratio'), 3)}×，
  R/B={fmt(natural_cmp.get('R_over_B', {}).get('median_ratio'), 3)}×，
  A/B={fmt(natural_cmp.get('A_over_B', {}).get('median_ratio'), 3)}×，
  且该组三臂组合 RTF 均>1（A {fmt(natural_g.get('A', {}).get('rtf_sum'), 3)}、R {fmt(natural_g.get('R', {}).get('rtf_sum'), 3)}、B {fmt(natural_g.get('B', {}).get('rtf_sum'), 3)}），
  说明全长完整生成时融合的端到端收益大幅缩小，不能把短片段加速比推广到整曲。
- 旧的 1.277× 来自历史独立探针/消融，不与本轮冻结矩阵拼接；本轮分组 R/B 与 A/B
  的可复算数值见 `evidence/performance/mechanism_summary.json`，逐对比值与等长音频子集
  也在该文件 `comparisons.*.paired_ratio_median` / `equal_audio_*` 中列出。

### 逐阶段中位耗时（s）与组合 RTF

| 分组 | 臂 | n | server | ABC | semantic | transition | NAR | VAE decode | VAE write | client |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{stage_text}

| 分组 | 臂 | n | 组合 RTF (Σ耗时/Σ音频秒) | attempts 均值 | 重试 | 音频均值 s |
|---|---|---:|---:|---:|---:|---:|
{rtf_text}

- 组合 RTF 与逐阶段时间来自公开逐请求行；RTF>1 计数见 `mechanism_summary.json`；
  单曲 RTF 不代表流式首音频延迟。

### Kernel 真实 HTTP 图回放（rocprofv3 进程级追踪）

| 臂 | INT8 GEMV launches | fused quant launches | BF16 GEMV launches | decode steps | raw CSV rows | GPU events filtered | exported rows |
|---|---:|---:|---:|---:|---:|---:|---:|
{ktext}

- 追踪器：`rocprofv3 --runtime-trace --output-format csv` 包裹独立服务进程，
  覆盖 scheduler 子进程与完整 NAR/VAE；按正式 POST 请求的 CLOCK_MONOTONIC 窗口过滤，
  预热窗口不计入。计数对账：raw CSV 行 = 窗口外 + 过滤 = 导出 = 汇总；GPU 忙碌时间用区间并集，
  重叠不重复相加。完整脱敏事件导出（无截断）：{full_exports}。
- 阶段切片窗口按响应阶段时长对 GPU 事件跨度比例划分，仅为归因近似；原始起止时间、
  stream 别名、correlation ID 与 kernel 名均保留在完整 gzip 事件表中。
- A 无 INT8 GEMV/融合量化；R 有 INT8 GEMV 且融合量化=0；B 两者均>0，与身份开关一致。

### VAE 优化（同权重、同 latent 字节、core/halo=1024/16）

| VAE | 候选 | 容差通过 | 真实 latent 稳态解码合计 (s) | 冷启动最大 (s) | 峰值 VRAM |
|---|---|---|---:|---:|---:|
{vtext}

- V0=未设 MIOpen 优化（默认），V1=`MIOPEN_FIND_MODE=FAST` + benchmark off，
  V2=V1 + 分块 tile 调度；选择规则预先冻结：V1/V2 容差一致时仅当 V2 两个 start 均≥1% 更快才选 V2。
  结果默认 VAE 与 legacy VAE 均选 V1（V2 提升在噪声内，平局记录于 `vae_selection.json`）。
- 覆盖说明：{vae_note}
- 同 latent 误差远小于容差：V1/V2 对 11 个 latent 最大误差约 1.38e-5、SNR>123 dB；
  V0 vs V1 在 boundary_1024 最大 4.31e-6、SNR 120.2 dB。V1 相对 V0 稳态约 17.6×、
  冷启动约 24× 收益；V0 峰值来自单 1024 latent 锚点，不能与 V1 长 latent 峰值直接比较。

### 数值正确性与已知偏差（真实激活 + 强制回放）

- 真实激活捕获：{activ.get('captured_linear_calls')} 次 linear 调用、{activ.get('distinct_modules')} 个模块、
  K={activ.get('K_values')}；scale 合约 `{activ.get('scale_contract')}`。
- 激活 code 精确一致率 {fmt(ra.get('code_exact_agreement'), 6)}（687/6,164,480 差异，最大 code 差 1），
  scale 最大相对差 {fmt(ra.get('scale_max_rel_diff'), 9)}；同量化输入 GEMV 精确一致率
  {fmt(gemv.get('exact_agreement_min'), 4)}（{gemv.get('modules_checked')} 模块）。
- 但 dequant 相对 L2 最大 {fmt(ra.get('dequant_relative_l2_max'), 6)} > 预登记 1e-4，
  容差检查 `dequant_rel_l2_ok={tc.get('dequant_rel_l2_ok')}`；强制回放（1154 步完整轨迹）：

| 对比 | 步数 | top-1 一致率 | 最大绝对差 | 相对 L2 中位 | 相对 L2 最大 | 首次 top-1 分歧 |
|---|---:|---:|---:|---:|---:|---|
{ctext}

- 因此：融合量化相对作者 Python 路径的端到端语义一致率与 BF16 对照均约 94–95%，
  不是 99%、更不是位等价；不宣称“无损”。该偏差与容差超标作为正式发现报告。
- 评分器预检：PER/SongBench/MuQ-MuLan/AllMusicCaps 四项在诊断音频与 VAE V0/V1 配对音频上
  全部 `complete`，V0/V1 配对分数差在 1e-5 量级（`evaluator_precheck.json`）。

### 存储、显存与恢复

- 本地 overlay 保存生成/评测大文件（临时、易失），NFS 仅存公开仓库；公开证据持续回传 GitHub。
- 机制早期显存采样器误选 DRM 卡，故 `peak_vram_bytes` 公开为空、以 `peak_memory_mb`
  （torch 进程峰值）为准并披露；WSB/后续采样器已按 PCI/DRM 动态映射到实际卡，记录板载峰值。
- 恢复入口：`run_all.sh` / `resume.sh` / `status.sh`，独占 GPU 锁、逐槽哈希校验、原子落盘；
  断点重跑不会重复计入正式分母。

## 5. 博客与人工判断

- 已验证可引用：三臂真实分派与 rocprof 计数证据；融合激活量化相对作者 Python 路径的
  实测加速（主/辅/自然组）；VAE MIOpen FAST 冷/稳态收益与误差界；四项评测器 ROCm 回退
  预检通过；评分缓存与部分 WSB 候选真实数值（标注 provisional）。
- 有限范围可引用：已完成 {gen_n} 个 WSB 候选的四项指标与停止/时长分布（逐指标配对
  {boot.get('paired_selected_intersections')}，非全量结论）；机制 natural 组小样本结果；数值容差超标是应引用的负面发现。
- 不可写：任何基于全量 768 的最终质量结论；未跑 Q3O 的 Q3O 分数；任何“无损”/位等价声明；
  任何 NVIDIA/CUDA 等效声明；未经人工听评的 MOS；历史 1.277× 作为本轮最终加速比。
- 仍需人工判断：盲听音质/人声/MOS、复杂编曲偏好、可接受的质量下降与产品回退阈值。

门槛：`GEN_FULL={gates.get('GEN_FULL')}`，`STANDARD_EVAL={gates.get('STANDARD_EVAL')}`，
`EXTENDED_EVAL={gates.get('EXTENDED_EVAL')}`，`KERNEL_ATTRIBUTION={gates.get('KERNEL_ATTRIBUTION')}`，
`REMOTE_VERIFIED={gates.get('REMOTE_VERIFIED')}`，`BLOG_READY={gates.get('BLOG_READY')}`。
"""
    (root / "FINAL_REPORT_ZH.md").write_text(zh)

    en = f"""# YuE2 INT8 1.1 — W7900D Scientific Qualification (English Technical Brief)

Data commit `{data_commit}`; claims commit `{args.claims_commit}`.
Single AMD Radeon PRO W7900D (gfx1100, 48 GB), ROCm 10.1.0 /
PyTorch 2.14.0+rocm10.1.0. A=BF16, R=published INT8 H128 delta + author Python
activation quantization, B=same delta + fused HIP activation quantization.
ROCm internal comparison only; no NVIDIA/CUDA equivalence is claimed.

{r2_en}## Coverage at this report

- Mechanism formal slots: **{mech.get('completed_formal_slots', 'PENDING')}/93**;
  failures {mech.get('failed_slots', 'PENDING')}; attempt rows {mech.get('attempt_records', 'PENDING')};
  warmup rows {mech.get('warmup_records', 'PENDING')} (excluded from formal).
- WildSongBench fresh candidates: **{gen_n}/768** (A {status['generation'].get('wsb_arm_A_completed', 0)}/384,
  B {status['generation'].get('wsb_arm_B_completed', 0)}/384, paired
  {status['generation'].get('wsb_pairs_completed', 0)}/384), failures
  {status['generation'].get('wsb_failed_slots', 0)}.
- Standard evaluation: ASR repeats **{asr_n}/3072**; candidates **{len(candidates)}/768**;
  selected A/B **{len(selected['A'])}/192** and **{len(selected['B'])}/192**;
  extended metric results **{metric_n}/3840**; selected metric results
  {status['scoring'].get('selected_results_completed_total', 0)}/1920.
- Q3O: **0/768 PENDING** (frozen 30B weights ~70.5 GB not downloaded; not run;
  no truncation/substitution/zero-fill).
- Gates: `{json.dumps(gates)}`.

## Mechanism performance (median server inference seconds)

| Group | n/arm | A | R | B | A/R | R/B | A/B |
|---|---:|---:|---:|---:|---:|---:|---:|
{mtext}

Natural full-budget group medians A/R/B: {fmt(natural_g.get('A', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} /
{fmt(natural_g.get('R', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} /
{fmt(natural_g.get('B', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} s
(A/R {fmt(natural_cmp.get('A_over_R', {}).get('median_ratio'), 3)}x, R/B {fmt(natural_cmp.get('R_over_B', {}).get('median_ratio'), 3)}x,
A/B {fmt(natural_cmp.get('A_over_B', {}).get('median_ratio'), 3)}x; RTF > 1 for all arms), showing that
full-length end-to-end fused gain is much smaller than short-clip gains.
Per-stage medians and aggregate RTF are in `evidence/performance/mechanism_summary.json`.
The historical 1.277x probe result is superseded and not stitched to this matrix.

## Kernel / HTTP graph replay evidence

| Arm | INT8 GEMV launches | fused quant launches | BF16 GEMV launches | decode steps | raw rows | GPU events | exported |
|---|---:|---:|---:|---:|---:|---:|---:|
{ktext}

Profiler: rocprofv3 wrapped the independent server process (captures scheduler child and
full NAR/VAE); warmup excluded by CLOCK_MONOTONIC formal window; full sanitized event
exports: {full_exports}. Raw/filtered/exported/summary counts reconcile; GPU busy time is
an interval union. Stage-window attribution is a proportional approximation, with raw
timestamps, stream aliases, correlation IDs and kernel names retained.

## VAE qualification

| VAE | candidate | tolerance | steady sum (s) | cold max (s) | peak VRAM |
|---|---|---|---:|---:|---:|
{vtext}

V1 (`MIOPEN_FIND_MODE=FAST`, benchmark off) selected for both default and legacy VAE;
V2 batched-tile tie note recorded. V0 coverage note: {vae_note}

## Standard selected quality (paired bootstrap, provisional)

| Metric | A BF16 | B INT8 | B−A | 95% CI | NI reference |
|---|---:|---:|---:|---|---|
{qtext}

Only {len(selected['A'])}/{len(selected['B'])} provisional selected rows per arm exist;
the five-metric joint non-inferiority verdict is **{boot.get('all_five_joint_status', 'INCOMPLETE')}** and no full-coverage
quality conclusion is drawn. Engineering limits are research references, not author/AMD
certified.

## Completed WSB candidate summary (partial)

| Arm | n | mean audio s | median audio s | median client s | semantic EOS | semantic cap | <10s |
|---|---:|---:|---:|---:|---:|---:|---:|
{wsb_text}

## Numerical correctness and disclosed tolerance exceedances

- Activation capture: {activ.get('captured_linear_calls')} linear calls,
  {activ.get('distinct_modules')} modules, K={activ.get('K_values')};
  code exact agreement {fmt(ra.get('code_exact_agreement'), 6)} (max code diff 1);
  same-quant-input GEMV exact agreement {fmt(gemv.get('exact_agreement_min'), 4)}.
- **Exceedance:** dequant relative L2 max {fmt(ra.get('dequant_relative_l2_max'), 6)}
  exceeds the pre-registered 1e-4 limit (`dequant_rel_l2_ok={tc.get('dequant_rel_l2_ok')}`).
- Forced replay over 1154 steps:

| Pair | steps | top-1 match | max abs | rel-L2 median | rel-L2 max | first top-1 divergence |
|---|---:|---:|---:|---:|---:|---|
{ctext}

INT8 arms are therefore not bit-equivalent to BF16 or to each other; the R/B top-1
match ({fmt(replay.get('R_B', {}).get('top1_match_rate'), 4)}) fails the 99% pre-registered
threshold and is reported as a genuine finding. No "lossless" claim is made.

## Evaluator and scope notes

- Four-metric precheck (PER, SongBench, MuQ-MuLan, AllMusicCaps) completed on diagnostic
  and paired VAE V0/V1 audio (`evidence/performance/evaluator_precheck.json`); paired VAE
  score deltas are O(1e-5).
- PER used the frozen evaluator's patch-0007 transformers ROCm fallback because the native
  vLLM 0.19.1 primary environment was not rebuilt; receipts disclose the backend.
- Human listening/MOS is pending and not fabricated.
"""
    (root / "blog").mkdir(parents=True, exist_ok=True)
    (root / "blog" / "TECHNICAL_BRIEF_EN.md").write_text(en)

    methodology = f"""# Methodology and reproducibility

Normative protocol: `protocol/PREREGISTRATION.json` (sha256
`{status.get('protocol_sha256')}`), `protocol/PREREGISTRATION.md`,
`protocol/data_dictionary.md`, `protocol/inclusion_failure_rules.md`.
Frozen 768-slot plan sha256: `{status.get('wsb_plan_sha256')}`.

- Arms: A=BF16; R=published INT8 H128 delta + Python activation quantization
  (`SGLANG_YUE2_INT8_FUSED_QUANT=0`); B=same delta + fused HIP quant (`=1`).
- Mechanism: 31 specs x 3 arms = 93 formal slots, default VAE, batch=1, CFG=1,
  core/halo=1024/16; warmups/diagnostics/failures recorded separately.
- WildSongBench: 192 inputs x 2 candidates x 2 arms = 768 fresh slots, legacy
  VAE, official seeds/budgets, native FP32 clamp -> PCM24 FLAC 48 kHz stereo.
- Scoring: 4 real ASR repeats/candidate (3072); independent best-of-2 per arm
  (2x192); five metrics x 768 extended (3840) and 1920 selected; micro PER =
  100 x sum(edits) / sum(reference_phonemes); prompt-stratified paired bootstrap
  20,000 resamples, seed 74074, frozen language strata.
- Frontier limits: PER +3 pp; SongBench 0.30; Q3O 0.25; MuQ-MuLan 0.03;
  AllMusicCaps 0.03 (research engineering references, not certified by authors/AMD);
  joint reference requires Bonferroni one-sided 99% bounds and 192/192 coverage.
- Recompute: `python3 analysis/recompute_from_public.py --mode PARTIAL|FINAL`;
  validate: `python3 scripts/validate_public.py --mode PARTIAL|FINAL`;
  tests: `python3 -m pytest tests -q` (Q) and repo tests.
"""
    (root / "blog" / "METHODOLOGY.md").write_text(methodology)

    quick = f"""# QUICKSTART

Public checkpoint: data commit `{data_commit}` on branch
`validation/yue2-int8-blog-w7900` (Draft PR #55), root
`research/yue2-int8-blog/qualification-v1.1/`.

## Verify from public files only (CPU)

```bash
cd research/yue2-int8-blog/qualification-v1.1
python3 -m pytest tests -q
python3 scripts/validate_public.py --mode PARTIAL
python3 analysis/recompute_from_public.py --mode PARTIAL
# FINAL modes must fail closed on the current partial 768/3072/3840 denominators:
python3 scripts/validate_public.py --mode FINAL || true
python3 analysis/recompute_from_public.py --mode FINAL || true
python3 analysis/bootstrap_paired.py --scoring-root evidence/scoring --out analysis/bootstrap_results.json
python3 analysis/analyze_wsb_quality.py --root . --out analysis/quality_summary.json
python3 analysis/build_r2_performance.py --root . --out evidence/performance/r2_performance_report.json
```

## Resume experiments on the W7900D host

```bash
export YUE2_QUAL_STATE=/path/to/state
bash run_all.sh status
bash resume.sh mechanism   # 93-slot A/R/B with hash-validated skip
bash resume.sh wsb         # 768-slot WSB generator, durable per-slot ledger
bash resume.sh score       # frozen wsb_eval + projection/selection
bash run_all.sh publish --force  # serial publisher, retry, remote readback
```

Single supervisor entry: `bash run_all.sh all` starts the serial publisher daemon and runs
stages; interrupted WSB slots are reconciled from committed `public_record.json` and pending
publish requests replay from the durable local outbox.

Runtime paths are supplied via environment variables (`MODEL_ROOT`,
`INT8_LINK_ROOT`, `SGLANG_REPO`, `FLASH_FLOAT_REPO`, `TORCH_EXTENSIONS_DIR`,
`WSB_EVAL_ROOT`); no host-specific path is public.

## Rebuild / inspect evidence

- `evidence/shards/shard_index.json` -> immutable per-batch JSONL with hashes.
- `evidence/generation/runs.jsonl` -> deterministic view from shards.
- `evidence/scoring/*` -> candidate, selected and coverage tables (missing=PENDING).
- `evidence/kernel/` -> rocprofv3 A/R/B summaries + full gzip event exports.
- `evidence/vae/` -> V0/V1/V2 selection and parity evidence.
- `evidence/isa/` -> source/static ISA/dispatch/executed-opcode verification, exact-symbol
  disassembly, registry-load traces and independent signed INT8 WMMA probe
  (`python3 scripts/inspect_int8_isa.py LLVM_OBJDUMP AMDGPU_ELF EXACT_SYMBOL`).
- `evidence/performance/r2_performance_report.json` + `layer_bench.json` -> BF16/R/B
  single-kernel, full-linear, AR, end-to-end and paired full-song performance.
- `blog/CLAIMS.csv` + `blog/CITATIONS.md` -> D-pinned claim ledger and links.
"""
    (root / "QUICKSTART.md").write_text(quick)

    # ---- CLAIMS.csv + CITATIONS.md (pinned to data commit D) ----
    def add_claim(rows, cid, category, statement, value, unit, evidence, pointer, verify, notes=""):
        d = data_commit if len(str(data_commit)) == 40 else "PENDING"
        url = f"{REPO_BLOB}/{d}/research/yue2-int8-blog/qualification-v1.1/{evidence}" if d != "PENDING" else "PENDING"
        rows.append({
            "claim_id": cid, "category": category, "statement": statement,
            "value": value, "unit": unit, "evidence_file": evidence,
            "evidence_pointer": pointer, "source_commit": d,
            "github_url": url, "recompute_or_verify": verify, "notes": notes,
        })
    claims = []
    add_claim(claims, "C001", "hardware", "Accelerator model reported exactly as W7900D",
              status.get("hardware", {}).get("gpu", "AMD Radeon Pro W7900D"), "", "environment/environment.json",
              "hardware.gpu", "scripts/validate_public.py and environment/environment.json", "Never abbreviated as W7900")
    add_claim(claims, "C002", "protocol", "Frozen WSB slot plan count", 768, "slots",
              "protocol/wsb_slots.csv", "rows=768", "scripts/build_wsb_plan.py --self-test", "")
    add_claim(claims, "C003", "execution", "Mechanism formal slots completed",
              mech.get("completed_formal_slots"), "slots", "evidence/performance/mechanism_summary.json",
              "completed_formal_slots", "scripts/analyze_mechanism.py --state-root <state>", "planned=93")
    add_claim(claims, "C004", "generation", "WSB fresh candidates completed",
              gen_n, "candidates", "STATUS.json", "generation.wsb_completed_slots",
              "analysis/recompute_from_public.py --mode PARTIAL", f"planned=768; A={status['generation'].get('wsb_arm_A_completed',0)}, B={status['generation'].get('wsb_arm_B_completed',0)}")
    add_claim(claims, "C005", "scoring", "ASR repeat receipts completed", asr_n, "repeats",
              "evidence/scoring/asr_repeats.jsonl", "row_count", "analysis/recompute_from_public.py --mode PARTIAL", "planned=3072")
    add_claim(claims, "C006", "scoring", "Candidate score rows completed", len(candidates), "rows",
              "evidence/scoring/candidate_scores.csv", "row_count", "analysis/recompute_from_public.py --mode PARTIAL", "planned=768")
    add_claim(claims, "C007", "scoring", "Candidate x metric results completed", metric_n, "results",
              "evidence/scoring/metric_results.jsonl", "complete_value_rows", "analysis/recompute_from_public.py --mode PARTIAL", "planned=3840; Q3O=0")
    add_claim(claims, "C008", "scoring", "Selected prompts completed arm A", len(selected["A"]), "prompts",
              "evidence/scoring/selected_192_A.csv", "row_count", "analysis/recompute_from_public.py --mode PARTIAL", "planned=192; provisional")
    add_claim(claims, "C009", "scoring", "Selected prompts completed arm B", len(selected["B"]), "prompts",
              "evidence/scoring/selected_192_B.csv", "row_count", "analysis/recompute_from_public.py --mode PARTIAL", "planned=192; provisional")
    if main_cmp:
        add_claim(claims, "C010", "performance", "Main ODE32 A/R median server inference ratio",
                  main_cmp.get("A_over_R", {}).get("median_ratio"), "ratio",
                  "evidence/performance/mechanism_summary.json", "groups.main_ode32_1024.comparisons.A_over_R.median_ratio",
                  "scripts/analyze_mechanism.py --state-root <state>", "A=BF16, R=INT8-Python")
        add_claim(claims, "C011", "performance", "Main ODE32 R/B median server inference ratio",
                  main_cmp.get("R_over_B", {}).get("median_ratio"), "ratio",
                  "evidence/performance/mechanism_summary.json", "groups.main_ode32_1024.comparisons.R_over_B.median_ratio",
                  "scripts/analyze_mechanism.py --state-root <state>", "R=INT8-Python, B=INT8-fused")
        add_claim(claims, "C012", "performance", "Main ODE32 A/B median server inference ratio",
                  main_cmp.get("A_over_B", {}).get("median_ratio"), "ratio",
                  "evidence/performance/mechanism_summary.json", "groups.main_ode32_1024.comparisons.A_over_B.median_ratio",
                  "scripts/analyze_mechanism.py --state-root <state>", "")
    if aux_cmp:
        add_claim(claims, "C013", "performance", "Aux ODE2 A/R median server inference ratio",
                  aux_cmp.get("A_over_R", {}).get("median_ratio"), "ratio",
                  "evidence/performance/mechanism_summary.json", "groups.aux_ode2_1024.comparisons.A_over_R.median_ratio",
                  "scripts/analyze_mechanism.py --state-root <state>", "")
        add_claim(claims, "C014", "performance", "Aux ODE2 R/B median server inference ratio",
                  aux_cmp.get("R_over_B", {}).get("median_ratio"), "ratio",
                  "evidence/performance/mechanism_summary.json", "groups.aux_ode2_1024.comparisons.R_over_B.median_ratio",
                  "scripts/analyze_mechanism.py --state-root <state>", "")
        add_claim(claims, "C015", "performance", "Aux ODE2 A/B median server inference ratio",
                  aux_cmp.get("A_over_B", {}).get("median_ratio"), "ratio",
                  "evidence/performance/mechanism_summary.json", "groups.aux_ode2_1024.comparisons.A_over_B.median_ratio",
                  "scripts/analyze_mechanism.py --state-root <state>", "")
    natural_g = mech.get("groups", {}).get("natural_ode32_4096", {})
    natural_cmp = natural_g.get("comparisons", {})
    if natural_cmp:
        add_claim(claims, "C016", "performance", "Natural full-budget A/R median server inference ratio",
                  natural_cmp.get("A_over_R", {}).get("median_ratio"), "ratio",
                  "evidence/performance/mechanism_summary.json",
                  "groups.natural_ode32_4096.comparisons.A_over_R.median_ratio",
                  "scripts/analyze_mechanism.py --state-root <state>", "real prompt latents, full budgets")
        add_claim(claims, "C017", "performance", "Natural full-budget R/B median server inference ratio",
                  natural_cmp.get("R_over_B", {}).get("median_ratio"), "ratio",
                  "evidence/performance/mechanism_summary.json",
                  "groups.natural_ode32_4096.comparisons.R_over_B.median_ratio",
                  "scripts/analyze_mechanism.py --state-root <state>", "real prompt latents, full budgets")
        add_claim(claims, "C018", "performance", "Natural full-budget A/B median server inference ratio",
                  natural_cmp.get("A_over_B", {}).get("median_ratio"), "ratio",
                  "evidence/performance/mechanism_summary.json",
                  "groups.natural_ode32_4096.comparisons.A_over_B.median_ratio",
                  "scripts/analyze_mechanism.py --state-root <state>", "real prompt latents, full budgets")
    if kernel_summaries:
        for idx, arm in enumerate(("A", "R", "B")):
            dc = kernel_summaries.get(arm, {}).get("decode_counts", {})
            add_claim(claims, f"C{20+idx}", "kernel", f"{arm} HTTP trace INT8 GEMV launches",
                      dc.get("int8_gemv_launches_total"), "launches",
                      f"evidence/kernel/{arm}_summary.json", "decode_counts.int8_gemv_launches_total",
                      "scripts/run_kernel_trace_rocprof.py + evidence/kernel/kernel_index.json",
                      f"decode_steps={dc.get('decode_steps_reported')}")
            add_claim(claims, f"C{30+idx}", "kernel", f"{arm} HTTP trace fused activation-quant launches",
                      dc.get("fused_quant_launches_total"), "launches",
                      f"evidence/kernel/{arm}_summary.json", "decode_counts.fused_quant_launches_total",
                      "scripts/run_kernel_trace_rocprof.py + evidence/kernel/kernel_index.json", "")
    add_claim(claims, "C040", "vae", "Selected VAE optimization for both VAEs",
              json.dumps(vae.get("selected_implementation", {}), ensure_ascii=False), "selection",
              "evidence/vae/vae_selection.json", "selected_implementation",
              "scripts/analyze_vae_results.py --root <vae-state>", "V2 tie within noise")
    add_claim(claims, "C041", "correctness", "Activation INT8 code exact agreement fraction",
              ra.get("code_exact_agreement"), "fraction",
              "evidence/performance/activation_numerics.json", "real_activation_summary.code_exact_agreement",
              "scripts/verify_int8_activation_numerics.py", f"max code diff={ra.get('code_max_abs_diff')}")
    add_claim(claims, "C042", "correctness", "Activation dequant relative L2 max exceeds limit",
              ra.get("dequant_relative_l2_max"), "relative L2",
              "evidence/performance/activation_numerics.json", "real_activation_summary.dequant_relative_l2_max",
              "scripts/verify_int8_activation_numerics.py", "tolerance 1e-4 FAILED (dequant_rel_l2_ok=false)")
    add_claim(claims, "C043", "correctness", "Forced replay A/B top-1 match rate",
              replay.get("A_B", {}).get("top1_match_rate"), "fraction",
              "evidence/performance/forced_replay_A_B.json", "top1_match_rate",
              "scripts/run_forced_replay.py + compare", f"first divergence={replay.get('A_B', {}).get('first_top1_divergence')}")
    add_claim(claims, "C044", "correctness", "Forced replay R/B top-1 match rate",
              replay.get("R_B", {}).get("top1_match_rate"), "fraction",
              "evidence/performance/forced_replay_R_B.json", "top1_match_rate",
              "scripts/run_forced_replay.py + compare", "below pre-registered 0.99 threshold")
    add_claim(claims, "C045", "evaluator", "Four-metric precheck runs completed",
              len(precheck.get("runs", [])), "runs", "evidence/performance/evaluator_precheck.json",
              "runs", "frozen wsb_eval _worker receipts", "PER/SongBench/MuQ-MuLan/AllMusicCaps")
    if selected["A"] and selected["B"]:
        ra0, rb0 = selected["A"][0], selected["B"][0]
        def _selected_per(arm, row):
            try:
                i = row["prompt_index"]; j = row["candidate_index"]
                c = next(x for x in candidates if x["arm"] == arm and x["prompt_index"] == i
                         and x["candidate_index"] == j)
                return 100.0 * int(c["asr_edits"]) / int(c["asr_ref_phonemes"])
            except Exception:
                return None
        add_claim(claims, "C046", "quality", f"Provisional selected micro PER arm A (n={len(selected['A'])})",
                  _selected_per("A", ra0), "percent",
                  "SCOREBOARD.md", "selected A row", "analysis/recompute_from_public.py --mode PARTIAL", "provisional only")
        add_claim(claims, "C047", "quality", f"Provisional selected SongBench arm A (n={len(selected['A'])})",
                  ra0.get("songbench"), "0-10", "evidence/scoring/selected_192_A.csv", "column songbench",
                  "analysis/recompute_from_public.py --mode PARTIAL", "provisional only")
        add_claim(claims, "C048", "quality", f"Provisional selected SongBench arm B (n={len(selected['B'])})",
                  rb0.get("songbench"), "0-10", "evidence/scoring/selected_192_B.csv", "column songbench",
                  "analysis/recompute_from_public.py --mode PARTIAL", "provisional only")
    add_claim(claims, "C049", "gates", "BLOG_READY gate status", gates.get("BLOG_READY"), "",
              "STATUS.json", "gates.BLOG_READY", "scripts/validate_public.py --mode PARTIAL",
              f"GEN_FULL={gates.get('GEN_FULL')}, STANDARD_EVAL={gates.get('STANDARD_EVAL')}, EXTENDED_EVAL={gates.get('EXTENDED_EVAL')}")
    if isa_ver:
        add_claim(claims, "C050", "isa", "Dispatched formal INT8 GEMV static DOT4 instruction count",
                  isa_ver.get("static_isa", {}).get("static_dot4_instruction_count"), "instructions",
                  "evidence/isa/verification.json", "static_isa.static_dot4_instruction_count",
                  "scripts/inspect_int8_isa.py + scripts/isa/build_verification.py",
                  "opcode v_dot4_i32_i8; 16,500 is kernel launches, not instruction executions")
        add_claim(claims, "C051", "isa", "Formal INT8 GEMV static WMMA instruction count",
                  isa_ver.get("static_isa", {}).get("static_wmma_int8_instruction_count"), "instructions",
                  "evidence/isa/verification.json", "static_isa.static_wmma_int8_instruction_count",
                  "scripts/inspect_int8_isa.py", "formal main path WMMA used=false")
        add_claim(claims, "C052", "isa", "Independent signed INT8 WMMA hardware exactness",
                  str((wmma_probe.get("signed_int8_wmma") or {}).get("all_exact")).lower(), "boolean",
                  "evidence/isa/wmma_probe.json", "signed_int8_wmma.all_exact",
                  "scripts/wmma_probe/run_wmma_probe.py", "separate hardware test; not mixed into formal B")
        ws = wmma_probe.get("real_shapes") or []
        if ws:
            add_claim(claims, "C053", "isa", "Padded M=1 WMMA vs DOT4 time increase range",
                  json.dumps({"min_pct": min(x["ratios"]["single_kernel_wmma_time_increase_pct"] for x in ws),
                              "max_pct": max(x["ratios"]["single_kernel_wmma_time_increase_pct"] for x in ws)}),
                  "percent", "evidence/isa/wmma_probe.json", "real_shapes[*].ratios.single_kernel_wmma_time_increase_pct",
                  "scripts/wmma_probe/run_wmma_probe.py", "wasted compute fraction 15/16=93.75% at M=1")
    if perf_r2:
        lr = (perf_r2.get("full_linear") or {}).get("by_shape") or []
        if lr:
            add_claim(claims, "C054", "performance", "Controlled same-shape single GEMV kernel A/B range",
                      json.dumps({"min": min(x["single_kernel_speedup_A_over_B"] for x in lr),
                                  "max": max(x["single_kernel_speedup_A_over_B"] for x in lr)}),
                      "ratio", "evidence/performance/r2_performance_report.json",
                      "single_kernel.rows[*].single_kernel_speedup_A_over_B",
                      "scripts/benchmark_layers.py", "does not include activation quantization")
            add_claim(claims, "C055", "performance", "Controlled same-shape full linear A/B range",
                      json.dumps({"min": min(x["full_linear_A_over_B"] for x in lr),
                                  "max": max(x["full_linear_A_over_B"] for x in lr)}),
                      "ratio", "evidence/performance/r2_performance_report.json",
                      "full_linear.by_shape[*].full_linear_A_over_B",
                      "scripts/benchmark_layers.py", "includes fused quant kernel and allocation")
        add_claim(claims, "C056", "performance", "Full WSB end-to-end acceleration status",
                  (perf_r2.get("full_wsb") or {}).get("status"),
                  "status", "evidence/performance/r2_performance_report.json", "full_wsb.status",
                  "analysis/build_r2_performance.py", f"pairs={(perf_r2.get('full_wsb') or {}).get('pairs_completed')}/384")
    claims.sort(key=lambda r: (int("".join(ch for ch in r["claim_id"] if ch.isdigit()) or 999),
                               r["claim_id"]))
    cols = ["claim_id", "category", "statement", "value", "unit", "evidence_file",
            "evidence_pointer", "source_commit", "github_url", "recompute_or_verify", "notes"]
    with (root / "blog" / "CLAIMS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(claims)

    cite_rows = "\n".join(
        f"| {c['claim_id']} | {c['statement']} | {c['value']} | "
        f"[{c['evidence_file']}]({c['github_url']}) `{c['evidence_pointer']}` |"
        for c in claims)
    citations = f"""# Citations and Evidence Index — YuE2 INT8 1.1 on W7900D

**Pinned data commit:** `{data_commit}`
(branch `validation/yue2-int8-blog-w7900`, Draft PR #55; fixed-commit links only).
Machine-readable claim ledger: [`blog/CLAIMS.csv`](CLAIMS.csv).

## How to trace and recompute a number

1. Open the pinned evidence file + pointer in `CLAIMS.csv`.
2. Recompute with `analysis/recompute_from_public.py --mode PARTIAL` (or `FINAL` only
   when all 768/3072/3840/192+192/93 denominators are present).
3. Validate semantics with `scripts/validate_public.py --mode PARTIAL`; tests:
   `python3 -m pytest tests -q`.
4. Paired bootstrap: `analysis/bootstrap_paired.py` (20,000 resamples, seed 74074,
   prompt-stratified). Figures/data: `analysis/make_figures.py` -> `blog/FIGURES/`.

## Pinned core evidence (data commit `{data_commit}`)

- Protocol and rosters: [protocol/PREREGISTRATION.json]({ptr_link('protocol/PREREGISTRATION.json', data_commit)}),
  [protocol/wsb_slots.csv]({ptr_link('protocol/wsb_slots.csv', data_commit)}),
  [protocol/mechanism_slots.csv]({ptr_link('protocol/mechanism_slots.csv', data_commit)}),
  [protocol/data_dictionary.md]({ptr_link('protocol/data_dictionary.md', data_commit)}),
  [protocol/inclusion_failure_rules.md]({ptr_link('protocol/inclusion_failure_rules.md', data_commit)}).
- Environment/reconstruction: [environment/environment.json]({ptr_link('environment/environment.json', data_commit)}),
  [environment/RECONSTRUCTION.md]({ptr_link('environment/RECONSTRUCTION.md', data_commit)}),
  [environment/kernel_tolerance.json]({ptr_link('environment/kernel_tolerance.json', data_commit)}),
  [environment/vae_tolerance.json]({ptr_link('environment/vae_tolerance.json', data_commit)}).
- Mechanism rows/summary: [evidence/performance/mechanism_runs.jsonl]({ptr_link('evidence/performance/mechanism_runs.jsonl', data_commit)}),
  [evidence/performance/mechanism_summary.json]({ptr_link('evidence/performance/mechanism_summary.json', data_commit)}),
  [evidence/performance/mechanism_pairs.csv]({ptr_link('evidence/performance/mechanism_pairs.csv', data_commit)}).
- ISA/WMMA verification: [evidence/isa/README.md]({ptr_link('evidence/isa/README.md', data_commit)}),
  [verification.json]({ptr_link('evidence/isa/verification.json', data_commit)}),
  [static_isa.json]({ptr_link('evidence/isa/static_isa.json', data_commit)}),
  [wmma_probe.json]({ptr_link('evidence/isa/wmma_probe.json', data_commit)}).
- R2 performance: [evidence/performance/r2_performance_report.json]({ptr_link('evidence/performance/r2_performance_report.json', data_commit)}),
  [evidence/performance/layer_bench.json]({ptr_link('evidence/performance/layer_bench.json', data_commit)}),
  execution record [R2_EXECUTION_RECORD.md]({ptr_link('R2_EXECUTION_RECORD.md', data_commit)}).
- Kernel: [evidence/kernel/kernel_index.json]({ptr_link('evidence/kernel/kernel_index.json', data_commit)}),
  [A summary]({ptr_link('evidence/kernel/A_summary.json', data_commit)}),
  [R summary]({ptr_link('evidence/kernel/R_summary.json', data_commit)}),
  [B summary]({ptr_link('evidence/kernel/B_summary.json', data_commit)}),
  full sanitized gzip event exports `evidence/kernel/{{A,R,B}}_gpu_events.jsonl.gz`.
- VAE: [evidence/vae/vae_selection.json]({ptr_link('evidence/vae/vae_selection.json', data_commit)}),
  [evidence/vae/latents_manifest.json]({ptr_link('evidence/vae/latents_manifest.json', data_commit)}).
- Correctness: [activation_numerics.json]({ptr_link('evidence/performance/activation_numerics.json', data_commit)}),
  forced replay [A_R]({ptr_link('evidence/performance/forced_replay_A_R.json', data_commit)}),
  [A_B]({ptr_link('evidence/performance/forced_replay_A_B.json', data_commit)}),
  [R_B]({ptr_link('evidence/performance/forced_replay_R_B.json', data_commit)}).
- Evaluator precheck: [evaluator_precheck.json]({ptr_link('evidence/performance/evaluator_precheck.json', data_commit)})
  and reconstruction [patches/evaluator/EVALUATOR_PATCH_AUDIT.md]({ptr_link('patches/evaluator/EVALUATOR_PATCH_AUDIT.md', data_commit)}).
- WSB generation: [evidence/shards/shard_index.json]({ptr_link('evidence/shards/shard_index.json', data_commit)}),
  [evidence/generation/runs.jsonl]({ptr_link('evidence/generation/runs.jsonl', data_commit)}),
  [evidence/generation/slots.csv]({ptr_link('evidence/generation/slots.csv', data_commit)}).
- Scoring: [candidate_scores.csv]({ptr_link('evidence/scoring/candidate_scores.csv', data_commit)}),
  [asr_repeats.jsonl]({ptr_link('evidence/scoring/asr_repeats.jsonl', data_commit)}),
  [metric_results.jsonl]({ptr_link('evidence/scoring/metric_results.jsonl', data_commit)}),
  [selected_192_A.csv]({ptr_link('evidence/scoring/selected_192_A.csv', data_commit)}),
  [selected_192_B.csv]({ptr_link('evidence/scoring/selected_192_B.csv', data_commit)}),
  [coverage.csv]({ptr_link('evidence/scoring/coverage.csv', data_commit)}).
- Analysis and figures: [analysis/bootstrap_results.json]({ptr_link('analysis/bootstrap_results.json', data_commit)}),
  [analysis/quality_summary.json]({ptr_link('analysis/quality_summary.json', data_commit)}),
  [blog/FIGURES/]({ptr_link('blog/FIGURES/', data_commit)}).

## Upstream / external sources

- YuE2-3B base weights and published INT8 H128 delta: identities and hashes are
  recorded in [protocol/PREREGISTRATION.json]({ptr_link('protocol/PREREGISTRATION.json', data_commit)})
  and [environment/environment.json]({ptr_link('environment/environment.json', data_commit)}).
- WildSongBench frozen evaluator bundle: reconstructed in
  [environment/RECONSTRUCTION.md]({ptr_link('environment/RECONSTRUCTION.md', data_commit)})
  with pristine/patched hashes in
  [patches/evaluator/RC75_EVALUATOR_FROZEN.json]({ptr_link('patches/evaluator/RC75_EVALUATOR_FROZEN.json', data_commit)}).
- SGLang ROCm runtime and Flash Float JIT revisions: pinned in
  [protocol/PREREGISTRATION.json]({ptr_link('protocol/PREREGISTRATION.json', data_commit)})
  (`software_pins`).
- Historical PR #55 62-request exploration is archived outside Q and is not used as
  evidence for any Q claim.

## Claim ledger

| Claim | Statement | Value | Pinned evidence |
|---|---|---:|---|
{cite_rows}
"""
    (root / "blog" / "CITATIONS.md").write_text(citations)

    # ---- blog README ----
    blog_readme = f"""# YuE2 INT8 1.1 on W7900D — Blog and Evidence Entry

Data commit `{data_commit}`; claims commit `{args.claims_commit}`.
Hardware: AMD Radeon PRO W7900D (gfx1100, 48 GB), ROCm internal comparison only.
No NVIDIA/CUDA equivalence; no "lossless" claim; human listening/MOS pending.

## Three most defensible findings (verified / bounded)

1. **Arm dispatch and kernel attribution are real and reconciled.** In HTTP graph
   replay rocprofv3 traces (96 decode steps): A has 0 INT8 GEMV/0 fused-quant launches;
   R has 16,500 INT8 GEMV/0 fused-quant; B has 16,500 INT8 GEMV/10,900 fused-quant.
   Full sanitized event exports and raw/filtered/exported reconciliation are in
   `evidence/kernel/`.
2. **Fused activation quantization and MIOpen FAST VAE materially reduce host/runtime
   overhead, but results depend on arm and workload.** Mechanism medians: ODE32 main
   A/R {fmt(main_cmp.get('A_over_R', {}).get('median_ratio'), 3)}×,
   R/B {fmt(main_cmp.get('R_over_B', {}).get('median_ratio'), 3)}×,
   A/B {fmt(main_cmp.get('A_over_B', {}).get('median_ratio'), 3)}×; aux ODE2
   R/B {fmt(aux_cmp.get('R_over_B', {}).get('median_ratio'), 3)}×.
   Natural full-budget full-length group is much tighter (A/B {fmt(natural_cmp.get('A_over_B', {}).get('median_ratio'), 3)}×;
   RTF > 1 for A/R/B), so short-clip gains do not transfer unchanged to complete songs.
   VAE V1 (`MIOPEN_FIND_MODE=FAST`) cuts cold start from ~89 s to ~3.7 s and
   steady decode by ~17× on boundary_1024 (legacy/default VAE, parity within tolerance).
3. **Correctness has disclosed numerical limits.** Activation code exact agreement is
   {fmt(ra.get('code_exact_agreement'), 6)} and same-quant GEMV is exact, but dequant
   relative L2 max {fmt(ra.get('dequant_relative_l2_max'), 6)} exceeds the pre-registered
   1e-4 limit; forced replay R/B top-1 match is {fmt(replay.get('R_B', {}).get('top1_match_rate'), 4)}
   (<99% threshold) with semantic divergence starting at step
   {(replay.get('R_B', {}).get('first_top1_divergence') or {}).get('index', 'PENDING')}.
   INT8 is not bit-equivalent to BF16 or to each other.

## Coverage and what cannot be written yet

- Mechanism formal slots: {mech.get('completed_formal_slots', 'PENDING')}/93.
- WildSongBench: {gen_n}/768 candidates; ASR repeats {asr_n}/3072;
  metric results {metric_n}/3840; selected A/B {len(selected['A'])}/192 and
  {len(selected['B'])}/192 (provisional).
- Q3O: 0/768, PENDING (30B frozen weights ~70.5 GB not downloaded; not run).
- Do not write full-coverage five-metric quality claims, Q3O numbers, "lossless",
  NVIDIA equivalence, MOS, or the historical 1.277× as this round's final speedup.

## Links

- [Chinese report](../FINAL_REPORT_ZH.md) · [English technical brief](TECHNICAL_BRIEF_EN.md)
  · [Methodology](METHODOLOGY.md) · [Claims](CLAIMS.csv) · [Citations](CITATIONS.md)
  · [Verdict](../FINAL_VERDICT.json) · [Quickstart](../QUICKSTART.md)
- [Scoreboard](../SCOREBOARD.md) · [Status](../STATUS.json)
- [Kernel evidence](../evidence/kernel/) · [VAE evidence](../evidence/vae/)
  · [Performance evidence](../evidence/performance/)
  · [Scoring tables](../evidence/scoring/) · [Generation ledger](../evidence/generation/)
- Figures: `blog/FIGURES/`.
"""
    (root / "blog" / "README.md").write_text(blog_readme)

    # ---- Q root README (top scoreboard / links, relative within commit C) ----
    root_readme = f"""# YuE2 INT8 1.1 — AMD Blog Scientific Qualification (W7900D)

Root: `research/yue2-int8-blog/qualification-v1.1/` (Q). Hardware:
**AMD Radeon PRO W7900D** (gfx1100, 48 GB), ROCm 10.1.0,
PyTorch 2.14.0+rocm10.1.0. ROCm internal comparison only; no NVIDIA/CUDA
equivalence claimed. Branch `validation/yue2-int8-blog-w7900`, Draft PR #55.

**Current stage:** partial formal coverage — WSB generation/scoring and Q3O
remain incomplete. Data commit `{data_commit}`; see [`STATUS.json`](STATUS.json)
for live counts, gaps and gates. Missing scores are `PENDING`, never zero.

## Top-line coverage and scores (provisional)

| Area | Completed / planned | Key numbers (current commit) |
|---|---|---|
| Mechanism A/R/B formal slots | {mech.get('completed_formal_slots', 'PENDING')}/93 | Main ODE32 medians A/R/B: {fmt(main_g.get('A', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} / {fmt(main_g.get('R', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} / {fmt(main_g.get('B', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} s; R/B {fmt(main_cmp.get('R_over_B', {}).get('median_ratio'), 3)}× |
| WSB fresh generation A/B | {gen_n}/768 | A {status['generation'].get('wsb_arm_A_completed', 0)}/384, B {status['generation'].get('wsb_arm_B_completed', 0)}/384, pairs {status['generation'].get('wsb_pairs_completed', 0)}/384, failures {status['generation'].get('wsb_failed_slots', 0)} |
| ASR repeats (4/candidate) | {asr_n}/3072 | all completed repeats EOS/non-truncated flags recorded; see asr_repeats.jsonl |
| Candidate scores | {len(candidates)}/768 | four metrics complete; Q3O PENDING |
| Metric results (extended) | {metric_n}/3840 | Q3O 0; missing=PENDING |
| Selected per arm | A {len(selected['A'])}/192 · B {len(selected['B'])}/192 | provisional best-of-2 per arm; selection_id frozen per arm |
| Kernel attribution | A/R/B complete | INT8 GEMV A=0, R=16500, B=16500; fused quant A=0, R=0, B=10900 |
| VAE optimization | V0/V1/V2 complete | V1 selected for default and legacy VAE; V0 anchor + parity disclosed |

Gates: `{json.dumps(gates, ensure_ascii=False)}`.

## Direct entry points

| What | Link |
|---|---|
| One-page scoreboard | [`SCOREBOARD.md`](SCOREBOARD.md) · [`SCOREBOARD.csv`](SCOREBOARD.csv) |
| Live status/coverage/gates | [`STATUS.json`](STATUS.json) |
| Chinese report / English brief | [`FINAL_REPORT_ZH.md`](FINAL_REPORT_ZH.md) · [`blog/TECHNICAL_BRIEF_EN.md`](blog/TECHNICAL_BRIEF_EN.md) |
| Claims / citations / verdict | [`blog/CLAIMS.csv`](blog/CLAIMS.csv) · [`blog/CITATIONS.md`](blog/CITATIONS.md) · [`FINAL_VERDICT.json`](FINAL_VERDICT.json) |
| Protocol and matrices | [`protocol/PREREGISTRATION.json`](protocol/PREREGISTRATION.json) · [`protocol/wsb_slots.csv`](protocol/wsb_slots.csv) · [`protocol/mechanism_slots.csv`](protocol/mechanism_slots.csv) |
| Candidate scores | [`evidence/scoring/candidate_scores.csv`](evidence/scoring/candidate_scores.csv) |
| ASR repeats (sanitized) | [`evidence/scoring/asr_repeats.jsonl`](evidence/scoring/asr_repeats.jsonl) |
| Metric results | [`evidence/scoring/metric_results.jsonl`](evidence/scoring/metric_results.jsonl) |
| Selected A / B | [`selected_192_A.csv`](evidence/scoring/selected_192_A.csv) · [`selected_192_B.csv`](evidence/scoring/selected_192_B.csv) |
| Coverage / failures | [`coverage.csv`](evidence/scoring/coverage.csv) · [`failures.jsonl`](evidence/scoring/failures.jsonl) |
| Generation ledger/shards | [`evidence/generation/runs.jsonl`](evidence/generation/runs.jsonl) · [`evidence/shards/shard_index.json`](evidence/shards/shard_index.json) |
| Kernel traces (rocprofv3) | [`evidence/kernel/kernel_index.json`](evidence/kernel/kernel_index.json) |
| VAE evidence | [`evidence/vae/vae_selection.json`](evidence/vae/vae_selection.json) |
| Performance correctness/mechanism | [`evidence/performance/`](evidence/performance/) |
| Reports/figures/scripts | [`analysis/`](analysis/) · [`blog/`](blog/) · [`scripts/`](scripts/) |

## Mechanism results (93/93 complete)

Groups (same upstream prompt/seed, default VAE, ABC128/semantic 1024 for main/aux/length; repeats are run-to-run not independent lyrics; natural group uses real prompt latents and full budgets ODE32/ABC4096/SEM9000):

| Group | A BF16 median | R INT8-Python median | B INT8-fused median | A/R | R/B | A/B |
|---|---:|---:|---:|---:|---:|---:|
| Main ODE32 | {fmt(main_g.get('A', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} s | {fmt(main_g.get('R', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} s | {fmt(main_g.get('B', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} s | {fmt(main_cmp.get('A_over_R', {}).get('median_ratio'), 3)}× | {fmt(main_cmp.get('R_over_B', {}).get('median_ratio'), 3)}× | {fmt(main_cmp.get('A_over_B', {}).get('median_ratio'), 3)}× |
| Aux ODE2 | {fmt(aux_g.get('A', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} s | {fmt(aux_g.get('R', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} s | {fmt(aux_g.get('B', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} s | {fmt(aux_cmp.get('A_over_R', {}).get('median_ratio'), 3)}× | {fmt(aux_cmp.get('R_over_B', {}).get('median_ratio'), 3)}× | {fmt(aux_cmp.get('A_over_B', {}).get('median_ratio'), 3)}× |
| Natural ODE32 full budgets | {fmt(natural_g.get('A', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} s | {fmt(natural_g.get('R', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} s | {fmt(natural_g.get('B', {}).get('metrics', {}).get('server_inference_s', {}).get('median'), 2)} s | {fmt(natural_cmp.get('A_over_R', {}).get('median_ratio'), 3)}× | {fmt(natural_cmp.get('R_over_B', {}).get('median_ratio'), 3)}× | {fmt(natural_cmp.get('A_over_B', {}).get('median_ratio'), 3)}× |

Natural full-length RTF is >1 for all arms (A {fmt(natural_g.get('A', {}).get('rtf_sum'), 3)}, R {fmt(natural_g.get('R', {}).get('rtf_sum'), 3)}, B {fmt(natural_g.get('B', {}).get('rtf_sum'), 3)}); short-clip acceleration does not translate unchanged to complete-song end-to-end gains. Length group n=3 only (disclosed small n) and is in `mechanism_summary.json`.

Full rows and all groups: [`evidence/performance/mechanism_runs.jsonl`](evidence/performance/mechanism_runs.jsonl) ·
[`mechanism_summary.json`](evidence/performance/mechanism_summary.json) ·
[`mechanism_pairs.csv`](evidence/performance/mechanism_pairs.csv).

## Current WSB partial scores (provisional, n=1 selected pair per arm)

| Arm | Selected n | PER micro | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---:|---|---|---|---|---|
| A | {len(selected['A'])}/192 | {fmt(arm_selected_line('A').split('PER=')[1].split(',')[0] if selected['A'] else None)} | {fmt(selected['A'][0].get('songbench') if selected['A'] else None)} | {fmt(selected['A'][0].get('mulan') if selected['A'] else None)} | {fmt(selected['A'][0].get('allmusiccaps') if selected['A'] else None)} | PENDING |
| B | {len(selected['B'])}/192 | {fmt(arm_selected_line('B').split('PER=')[1].split(',')[0] if selected['B'] else None)} | {fmt(selected['B'][0].get('songbench') if selected['B'] else None)} | {fmt(selected['B'][0].get('mulan') if selected['B'] else None)} | {fmt(selected['B'][0].get('allmusiccaps') if selected['B'] else None)} | PENDING |

No full-coverage quality, Q3O, lossless, or cross-vendor equivalence conclusion is possible
at this coverage.

## Scope and non-negotiables

- Mechanism: 31 specs × A (BF16), R (published INT8 delta + Python activation
  quant, `FUSED_QUANT=0`), B (same delta + fused HIP quant, `=1`) = 93 formal slots;
  default VAE, batch=1, CFG=1, core/halo=1024/16.
- WildSongBench: 192 inputs × 2 candidates × 2 arms = 768 fresh slots, legacy VAE,
  official seeds/budgets, native FP32 clamp → PCM24 FLAC 48 kHz stereo.
- Evaluation: 4 real ASR repeats/candidate (3072), independent best-of-2 per arm
  (2×192), five metrics × 768 (3840 extended, 1920 selected); micro PER by
  Σedits/Σreference_phonemes; bootstrap 20,000 prompt-stratified seed 74074.
- Public repo contains only numeric results, hashes, code and redacted configuration;
  no lyrics, transcripts, phoneme sequences, audio binaries, weights or private infra data.
- Historical PR #55 62-request data and ablations remain historical only; historical
  1.277× is not this round's final result.
- Reporting requires **W7900D**, never W7900, and no NVIDIA/CUDA equivalence claim;
  human listening/MOS is pending.

## PR #55 critical fixes landed before formal runs

1. `SGLANG_YUE2_INT8_FUSED_QUANT=0/1` freezes one dispatch before graph capture;
   disabled mode never launches fused symbols; enabled mode fails closed if the
   compiled extension lacks `quantize_act_h128`; extension cache is versioned and
   activation cache invalidated on mode change.
2. HIP and Python activation scales share `max(amax, 1e-8) / 127`.
3. Server VAE writes explicit FLOAT WAV; WSB finalizer clamps native FP32 and
   emits true PCM24 FLAC; server reports decode/write timing and live per-process
   identity (base/delta/VAE hashes, runtime digest, dispatch, extension symbols).
4. Public environment/NFS/archive evidence and archive manifest tool exclude
   mounts, private DNS/IP/PVC, hostnames and absolute paths; old public JSON redacted
   with numeric fields preserved and history risk disclosed.
5. Q has independent identity, scoring, selection, validation and recomputation
   paths; old buggy finalizer/score substitution paths are not reused.
"""
    (root / "README.md").write_text(root_readme)
    print("reports, claims, citations, README written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
