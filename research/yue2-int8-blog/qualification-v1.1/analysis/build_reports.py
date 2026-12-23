#!/usr/bin/env python3
"""Build bilingual reports and verdict from actual Q evidence only."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

Q = Path(__file__).resolve().parents[1]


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
    return f"{float(v):.{digits}f}{suffix}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Q)
    ap.add_argument("--data-commit", default="PENDING")
    ap.add_argument("--claims-commit", default="PENDING")
    args = ap.parse_args()
    root = args.root
    status = read_json(root / "STATUS.json", {})
    mech = read_json(root / "evidence/performance/mechanism_summary.json", {})
    vae = read_json(root / "evidence/vae/vae_selection.json", {})
    boot = read_json(root / "analysis/bootstrap_results.json", {})
    quality = read_json(root / "analysis/quality_summary.json", {})
    coverage = read_json(root / "evidence/scoring/coverage_summary.json", {})
    kernel_summaries = {}
    for p in sorted((root / "evidence/kernel").glob("*summary.json")):
        d = read_json(p, {})
        if d.get("arm"):
            kernel_summaries[d["arm"]] = d
    gen_n = status.get("generation", {}).get("wsb_completed_slots", 0)
    asr_n = status.get("scoring", {}).get("asr_repeats_completed", 0)
    metric_n = status.get("scoring", {}).get("metric_results_completed_total", 0)
    gates = status.get("gates", {})
    # quality rows from bootstrap/selected
    rows_zh = []
    rows_en = []
    for metric, label in (("per", "PER (pp / micro %)"), ("songbench", "SongBench"),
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
                   "FAIL" if ni.get("passed") is False else "PENDING")
        rows_zh.append(f"| {label} | {fmt(a)} | {fmt(b)} | {fmt(change)} | {ci} | {verdict} |")
    mech_txt = []
    if mech:
        for group, g in mech.get("groups", {}).items():
            if all(a in g for a in ("A", "R", "B")):
                med = {a: g[a]["metrics"]["server_inference_s"]["median"] for a in ("A", "R", "B")}
                cmp = g.get("comparisons", {})
                mech_txt.append(
                    f"| {group} | {g['A']['n']} | {med['A']:.3f} | {med['R']:.3f} | "
                    f"{med['B']:.3f} | {fmt(cmp.get('A_over_R', {}).get('median_ratio'), 3)}× | "
                    f"{fmt(cmp.get('R_over_B', {}).get('median_ratio'), 3)}× | "
                    f"{fmt(cmp.get('A_over_B', {}).get('median_ratio'), 3)}× |")
    vae_txt = []
    if vae:
        for vtype, v in vae.get("by_vae", {}).items():
            for cand, c in v.get("candidates", {}).items():
                t = c.get("timing", {}).get("1", {})
                vae_txt.append(
                    f"| {vtype} | {cand} | {c.get('tolerance_pass')} | "
                    f"{fmt(t.get('sum_decode_cpu_s_real_latents'), 3)} s | "
                    f"{fmt(t.get('cold_first_call_max_s'), 3)} s | "
                    f"{fmt(t.get('peak_vram_bytes_max', 0) / 2**30 if t.get('peak_vram_bytes_max') else None, 2)} GiB |")
    kernel_txt = []
    for arm in ("A", "R", "B"):
        d = kernel_summaries.get(arm)
        if not d:
            kernel_txt.append(f"| {arm} | PENDING | PENDING | PENDING | PENDING |")
            continue
        dc = d.get("decode_counts", {})
        rec = d.get("reconciliation", {})
        kernel_txt.append(
            f"| {arm} | {dc.get('int8_gemv_launches_total')} | "
            f"{dc.get('fused_quant_launches_total')} | {dc.get('decode_steps_reported')} | "
            f"{rec.get('gpu_events_filtered')} |")
    qtext = "\n".join(rows_zh)
    mtext = "\n".join(mech_txt) or "| PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |"
    vtext = "\n".join(vae_txt) or "| PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |"
    ktext = "\n".join(kernel_txt)
    verdict = {
        "schema": "yue2-qualification-final-verdict/1",
        "data_commit": args.data_commit,
        "claims_commit": args.claims_commit,
        "generation_completed": gen_n, "generation_planned": 768,
        "asr_repeats_completed": asr_n, "asr_repeats_planned": 3072,
        "metric_results_completed": metric_n, "metric_results_planned": 3840,
        "mechanism_completed": mech.get("completed_formal_slots"),
        "gates": gates,
        "selected": boot.get("noninferiority_reference", {}),
        "joint_five_metric_reference_pass": boot.get("all_five_joint_pass"),
        "vae_selected": vae.get("selected_implementation") if vae else None,
        "notes": [
            "W7900D (gfx1100), ROCm internal comparison only; no NVIDIA/CUDA equivalence claimed.",
            "Engineering non-inferiority limits are research reference values, not author/AMD certified.",
            "Human listening/MOS remains pending.",
        ],
    }
    (root / "FINAL_VERDICT.json").write_text(json.dumps(verdict, indent=2) + "\n")
    zh = f"""# YuE2 INT8 1.1 — W7900D 科学资格认证报告

数据提交 `{args.data_commit}`，结论提交 `{args.claims_commit}`。

## 结论摘要

- 正式 WSB 生成覆盖：{gen_n}/768；机制 93 槽：{mech.get('completed_formal_slots', 'PENDING')}/93；
  ASR 重复：{asr_n}/3072；五项候选×指标有效结果：{metric_n}/3840。
- 门槛状态：`{json.dumps(gates, ensure_ascii=False)}`。
- GPU 为 AMD Radeon PRO W7900D (gfx1100)，仅 ROCm 内部对照，不建立 NVIDIA/CUDA 跨厂商等效声明。
- 非劣性界限为工程参考值，未获作者或 AMD 认证；人工听评/MOS 仍为 pending。

## 1. GitHub 实际交付

- 分支 `validation/yue2-int8-blog-w7900`，Draft PR #55；所有公开数字可在
  `research/yue2-int8-blog/qualification-v1.1/` 下找到，公共复算入口
  `analysis/recompute_from_public.py --mode PARTIAL|FINAL`。
- 逐首生成记录 `evidence/generation/runs.jsonl`，分片索引
  `evidence/shards/shard_index.json`，评分表 `evidence/scoring/*`。

## 2. 全量执行

- WSB: A {status['generation'].get('wsb_arm_A_completed', 0)}/384，
  B {status['generation'].get('wsb_arm_B_completed', 0)}/384，
  配对 {status['generation'].get('wsb_pairs_completed', 0)}/384，
  失败 {status['generation'].get('wsb_failed_slots', 0)}，重试均记录在逐尝试账本。
- ASR: {asr_n}/3072；候选表 {coverage.get('candidates', 0)}/768；
  选中 A/B 各 {status['scoring'].get('selected_A_completed', 0)}/192 /
  {status['scoring'].get('selected_B_completed', 0)}/192；指标行 {metric_n}/3840。
- 缺失项均保留空值/PENDING，不补 0、不跨臂代填。

## 3. 质量（主表：标准独立选优，配对 bootstrap 20,000 次，seed 74074，按 prompt 分层）

| 指标 | A BF16 | B INT8 | B−A | 95% CI | 非劣性参考 |
|---|---:|---:|---:|---|---|
{qtext}

说明：PER 差值单位为百分点（micro PER 按 100×Σedits/Σreference_phonemes 重算）；
其余指标为配对均值差。完整结果见 `analysis/bootstrap_results.json`。
历史论文/作者数值仅作历史背景，不与本轮同口径拼接。

## 4. 性能（真实 HTTP 请求，单卡 batch=1 并发=1）

### 机制 A/R/B 中位服务端耗时

| 分组 | 每臂 n | A (s) | R (s) | B (s) | A/R | R/B | A/B |
|---|---:|---:|---:|---:|---:|---:|---:|
{mtext}

- 旧的 1.277× 为四步独立探针/历史消融结果，不再作为最终数字；本轮冻结矩阵给出
  分组的 R/B 加速比与差异原因（见 `evidence/performance/mechanism_summary.json`）。
- Kernel 真实 HTTP 图回放（torch.profiler GPU 事件，区间并集去重）：

| 臂 | INT8 GEMV launches | fused quant launches | reported decode steps | GPU events |
|---|---:|---:|---:|---:|
{ktext}

### VAE 优化（同权重、同输入字节、core/halo=1024/16）

| VAE | 候选 | 容差通过 | 真实 latent 稳态解码合计 | 冷启动最大 | 板载峰值 |
|---|---|---|---:|---:|---:|
{vtext}

### 存储、显存与恢复

- 工作卷：本地 overlay 与 NFS 分卷；临时大文件在本地卷，公开分片持续回传 GitHub。
- 恢复入口 `run_all.sh`/`resume.sh`/`status.sh`，受控中断与哈希校验、GPU 独占锁已实现。
- 峰值显存与逐阶段数据见 `evidence/performance/mechanism_runs.jsonl` 与生成记录。

## 5. 博客与人工判断

- 可引用：机制三臂真实运行分派与计数、融合激活量化相对作者 Python 路径的实测加速、
  VAE MIOpen FAST 冷/稳态收益、评分器缓存与吞吐实测（见对应证据文件）。
- 不可/暂不可写：任何未经本轮全量 768 与标准选优五指标闭环的最终质量结论；
  未完成 Q3O 前的 Q3O 数值；任何“无损”或 NVIDIA 等效声明。
- 人工听评仍需按 `blog/listening`/盲听协议执行，不虚构人类反馈。

门槛：`GEN_FULL={gates.get('GEN_FULL')}`，`STANDARD_EVAL={gates.get('STANDARD_EVAL')}`，
`EXTENDED_EVAL={gates.get('EXTENDED_EVAL')}`，`KERNEL_ATTRIBUTION={gates.get('KERNEL_ATTRIBUTION')}`，
`REMOTE_VERIFIED={gates.get('REMOTE_VERIFIED')}`，`BLOG_READY={gates.get('BLOG_READY')}`。
"""
    en = f"""# YuE2 INT8 1.1 — W7900D Scientific Qualification (English Technical Brief)

Data commit `{args.data_commit}`, claims commit `{args.claims_commit}`.

## Scope

Single AMD Radeon PRO W7900D (gfx1100, 48 GB), ROCm 10.1.0 /
PyTorch 2.14.0+rocm10.1.0. BF16 (A), published INT8 H128 delta + author Python
activation quantization (R), same delta + fused HIP activation quantization (B).
No NVIDIA/CUDA equivalence is claimed.

## Coverage at this report

- Mechanism slots: {mech.get('completed_formal_slots', 'PENDING')}/93.
- WildSongBench fresh candidates: {gen_n}/768 (A {status['generation'].get('wsb_arm_A_completed', 0)}/384,
  B {status['generation'].get('wsb_arm_B_completed', 0)}/384, paired {status['generation'].get('wsb_pairs_completed', 0)}/384).
- ASR repeats: {asr_n}/3072; metric candidate results: {metric_n}/3840.
- Gates: `{json.dumps(gates)}`.

## Mechanism performance (median server inference seconds)

| Group | n/arm | A | R | B | A/R | R/B | A/B |
|---|---:|---:|---:|---:|---:|---:|---:|
{mtext}

## Kernel / HTTP graph replay evidence

| Arm | INT8 GEMV launches | fused quant launches | decode steps | GPU events |
|---|---:|---:|---:|---:|
{ktext}

## VAE qualification

| VAE | candidate | tolerance | steady sum | cold max | peak VRAM |
|---|---|---|---:|---:|---:|
{vtext}

## Standard selected quality (paired bootstrap)

| Metric | A BF16 | B INT8 | B−A | 95% CI | NI reference |
|---|---:|---:|---:|---|---|
{qtext}

Engineering NI limits (PER +3 pp; SongBench 0.30; Q3O 0.25; MuLan 0.03;
AllMusicCaps 0.03) are research reference values, not author/AMD-certified.
Human listening/MOS is pending and not fabricated.
"""
    (root / "FINAL_REPORT_ZH.md").write_text(zh)
    (root / "blog" / "TECHNICAL_BRIEF_EN.md").write_text(en)
    (root / "blog" / "METHODOLOGY.md").write_text(
        "# Methodology\n\nSee `protocol/PREREGISTRATION.md`, "
        "`protocol/data_dictionary.md`, `protocol/inclusion_failure_rules.md`, "
        "`environment/RECONSTRUCTION.md` and `analysis/recompute_from_public.py`.\n")
    (root / "QUICKSTART.md").write_text(
        "# QUICKSTART\n\n"
        "```bash\n"
        "export YUE2_QUAL_STATE=/path/to/state\n"
        "bash run_all.sh status\n"
        "bash resume.sh mechanism\n"
        "bash resume.sh wsb\n"
        "bash resume.sh score\n"
        "python3 analysis/recompute_from_public.py --mode PARTIAL\n"
        "python3 scripts/validate_public.py --mode PARTIAL\n"
        "```\n")
    print("reports written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
