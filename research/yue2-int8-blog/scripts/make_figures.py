#!/usr/bin/env python3
"""Regenerate all blog figures from public numeric evidence."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "yue2-int8-blog"
import matplotlib.pyplot as plt
import numpy as np


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        return float(v)
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True, help="research/yue2-int8-blog directory")
    args = ap.parse_args()
    pkg = Path(args.package)
    fig_dir = pkg / "blog" / "FIGURES"
    data_dir = fig_dir / "data"
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    rows = load_csv(pkg / "evidence" / "formal" / "formal_requests_public.csv")
    # ---- Figure 1: 40.96s stage breakdown ---------------------------------
    groups_order = ["short_ode2_en", "short_ode2_zh", "short_ode32_en", "short_ode32_zh"]
    stage_means = []
    for g in groups_order:
        for variant in ("bf16", "int8"):
            sub = [r for r in rows if r["group"] == g and r["variant"] == variant
                   and fnum(r.get("audio_duration_s")) is not None
                   and abs(fnum(r["audio_duration_s"]) - 40.958667) < 0.05]
            if not sub:
                continue
            vals = {}
            for k in ("abc_seconds", "semantic_seconds", "nar_seconds", "vae_seconds"):
                vals[k] = float(np.mean([fnum(r[k]) for r in sub]))
            vals.update({"group": g, "variant": variant, "n": len(sub)})
            stage_means.append(vals)
    if stage_means:
        with (data_dir / "fig1_stage_breakdown_40s.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(stage_means[0].keys()))
            w.writeheader(); w.writerows(stage_means)
        labels = [f"{r['group'].replace('short_', '')}\n{r['variant']}" for r in stage_means]
        abc = [r["abc_seconds"] for r in stage_means]
        sem = [r["semantic_seconds"] for r in stage_means]
        nar = [r["nar_seconds"] for r in stage_means]
        vae = [r["vae_seconds"] for r in stage_means]
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(x, abc, label="ABC (AR plan)")
        ax.bar(x, sem, bottom=abc, label="Semantic decode (AR)")
        b2 = [a + b for a, b in zip(abc, sem)]
        ax.bar(x, nar, bottom=b2, label="NAR ODE")
        b3 = [a + b for a, b in zip(b2, nar)]
        ax.bar(x, vae, bottom=b3, label="VAE decode")
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylabel("seconds")
        ax.set_title("40.96 s request stage time (W7900D, 31-seed paired design)")
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(fig_dir / "fig1_stage_breakdown_40s.png", dpi=160)
        fig.savefig(fig_dir / "fig1_stage_breakdown_40s.svg", metadata={"Date": None, "Creator": None})
        plt.close(fig)

    # ---- Figure 2: paired speedup ----------------------------------------
    pw_path = pkg / "evidence" / "formal" / "pairwise_comparison.csv"
    if pw_path.exists():
        pw = load_csv(pw_path)
        metrics = ["server_inference_s", "client_wall_s", "ar_total_seconds",
                   "semantic_seconds", "nar_seconds", "vae_seconds", "semantic_ms_per_token"]
        med = []
        for m in metrics:
            vals = [fnum(r.get(f"ratio_bf16_over_int8_{m}")) for r in pw]
            vals = [v for v in vals if v is not None]
            med.append({"metric": m, "n": len(vals),
                        "median_ratio_bf16_over_int8": float(np.median(vals)) if vals else None,
                        "mean_ratio": float(np.mean(vals)) if vals else None})
        with (data_dir / "fig2_paired_speedup.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(med[0].keys())); w.writeheader(); w.writerows(med)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        names = [r["metric"].replace("_seconds", "").replace("_s", "") for r in med]
        vals = [r["median_ratio_bf16_over_int8"] or 0 for r in med]
        bars = ax.barh(names, vals, color=["#3b82f6" if v >= 1 else "#ef4444" for v in vals])
        ax.axvline(1.0, color="black", linestyle="--", linewidth=1)
        for b, v in zip(bars, vals):
            ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}x", va="center", fontsize=8)
        ax.set_xlabel("median paired ratio BF16 / INT8 (>1 means INT8 faster)")
        ax.set_title("Paired BF16 vs INT8 ratios (62 formal requests)")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout(); fig.savefig(fig_dir / "fig2_paired_speedup.png", dpi=160)
        fig.savefig(fig_dir / "fig2_paired_speedup.svg", metadata={"Date": None, "Creator": None})
        plt.close(fig)

    # ---- Figure 3: peak memory -------------------------------------------
    mem_rows = []
    for variant in ("bf16", "int8"):
        sub = [r for r in rows if r["variant"] == variant]
        if not sub:
            continue
        mem_rows.append({
            "variant": variant, "n": len(sub),
            "torch_peak_memory_mb_mean": float(np.mean([fnum(r["torch_peak_memory_mb"]) for r in sub])),
            "torch_peak_memory_mb_max": float(np.max([fnum(r["torch_peak_memory_mb"]) for r in sub])),
            "board_vram_gib_mean": float(np.mean([fnum(r["peak_vram_sysfs_bytes"]) / (1024 ** 3) for r in sub])),
            "board_vram_gib_max": float(np.max([fnum(r["peak_vram_sysfs_bytes"]) / (1024 ** 3) for r in sub])),
        })
    if mem_rows:
        with (data_dir / "fig3_peak_memory.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(mem_rows[0].keys())); w.writeheader(); w.writerows(mem_rows)
        x = np.arange(len(mem_rows)); width = 0.35
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(x - width / 2, [r["torch_peak_memory_mb_mean"] / 1024 for r in mem_rows], width,
               label="torch peak reserved (GiB mean)")
        ax.bar(x + width / 2, [r["board_vram_gib_mean"] for r in mem_rows], width,
               label="board VRAM sysfs peak (GiB mean)")
        ax.set_xticks(x); ax.set_xticklabels([r["variant"] for r in mem_rows])
        ax.set_ylabel("GiB"); ax.set_title("Peak GPU memory by variant")
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(fig_dir / "fig3_peak_memory.png", dpi=160)
        fig.savefig(fig_dir / "fig3_peak_memory.svg", metadata={"Date": None, "Creator": None})
        plt.close(fig)

    # ---- Figure 4: audio duration and early EOS --------------------------
    gstats = []
    groups = sorted({r["group"] for r in rows})
    for g in groups:
        for variant in ("bf16", "int8"):
            sub = [r for r in rows if r["group"] == g and r["variant"] == variant]
            if not sub:
                continue
            durs = [fnum(r["audio_duration_s"]) for r in sub]
            eos = sum(1 for r in sub if str(r.get("early_eos")).lower() == "true")
            gstats.append({"group": g, "variant": variant, "n": len(sub),
                           "audio_s_mean": float(np.mean(durs)), "audio_s_min": float(np.min(durs)),
                           "audio_s_max": float(np.max(durs)), "early_eos": eos})
    if gstats:
        with (data_dir / "fig4_audio_duration.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(gstats[0].keys())); w.writeheader(); w.writerows(gstats)
        labels = [f"{r['group'].replace('_ode', chr(10) + 'ode')}\n{r['variant']}" for r in gstats]
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(12, 5))
        bars = ax.bar(x, [r["audio_s_mean"] for r in gstats],
                      color=["#60a5fa" if r["variant"] == "bf16" else "#f59e0b" for r in gstats])
        for b, r in zip(bars, gstats):
            if r["early_eos"]:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2,
                        f"EOS {r['early_eos']}/{r['n']}", ha="center", fontsize=7, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7, rotation=30, ha="right")
        ax.set_ylabel("audio duration (s)")
        ax.set_title("Actual generated audio duration and early EOS by group")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(fig_dir / "fig4_audio_duration_eos.png", dpi=160)
        fig.savefig(fig_dir / "fig4_audio_duration_eos.svg", metadata={"Date": None, "Creator": None})
        plt.close(fig)

    # ---- Figure 5: kernel microbenchmark ---------------------------------
    kmp = pkg / "evidence" / "kernel" / "kernel_microbench.csv"
    if kmp.exists():
        km = load_csv(kmp)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        x = np.arange(len(km)); w = 0.35
        ax.bar(x - w / 2, [fnum(r["bf16_jit_gemv_gbs"]) for r in km], w, label="BF16 JIT GEMV")
        ax.bar(x + w / 2, [fnum(r["int8_gemv_gbs"]) for r in km], w, label="INT8 block GEMV")
        ax.set_xticks(x); ax.set_xticklabels([f"{r['shape']}\n{r['n']}x{r['k']}" for r in km], fontsize=8)
        ax.set_ylabel("effective bytes / s (GB/s)")
        ax.set_title("Decode GEMV microbenchmark on W7900D")
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(fig_dir / "fig5_kernel_microbench.png", dpi=160)
        fig.savefig(fig_dir / "fig5_kernel_microbench.svg", metadata={"Date": None, "Creator": None})
        plt.close(fig)

    # ---- Figure 6: VAE MIOpen ablation -----------------------------------
    vae_rows = []
    vp = pkg / "evidence" / "ablations" / "vae_miopen_summary.json"
    if vp.exists():
        vj = json.loads(vp.read_text(encoding="utf-8"))
        vae_rows = vj.get("runs", [])
    if vae_rows:
        with (data_dir / "fig6_vae_miopen.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(vae_rows[0].keys())); w.writeheader(); w.writerows(vae_rows)
        labels = [r["label"] for r in vae_rows]
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(x - 0.2, [r["first_call_seconds"] for r in vae_rows], 0.4, label="first call")
        ax.bar(x + 0.2, [r["steady_seconds"] for r in vae_rows], 0.4, label="steady state")
        ax.set_yscale("log")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("seconds (log scale)")
        ax.set_title("YuE2 VAE decode MIOpen configuration ablation")
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(fig_dir / "fig6_vae_miopen.png", dpi=160)
        fig.savefig(fig_dir / "fig6_vae_miopen.svg", metadata={"Date": None, "Creator": None})
        plt.close(fig)
    print("figures written to", fig_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
