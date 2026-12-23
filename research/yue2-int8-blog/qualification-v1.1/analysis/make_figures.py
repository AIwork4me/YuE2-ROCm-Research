#!/usr/bin/env python3
"""Generate figures/data for Q from public evidence (matplotlib, CPU only)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Q = Path(__file__).resolve().parents[1]


def read_json(path: Path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text())


def read_csv(path: Path):
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Q)
    args = ap.parse_args()
    root = args.root
    fig_dir = root / "blog" / "FIGURES"
    data_dir = fig_dir / "data"
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    summary = read_json(root / "evidence/performance/mechanism_summary.json")
    if summary:
        rows = []
        for group, g in summary.get("groups", {}).items():
            if "comparisons" in g:
                for pair, c in g["comparisons"].items():
                    rows.append({"group": group, "comparison": pair,
                                 "median_ratio": c.get("median_ratio"),
                                 "time_reduction_pct": c.get("time_reduction_pct"),
                                 "n": c.get("n_pairs")})
        if rows:
            with (data_dir / "fig_mechanism_ratios.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
            groups = sorted({r["group"] for r in rows})
            pairs = ["A_over_R", "R_over_B", "A_over_B"]
            x = list(range(len(groups)))
            width = 0.25
            fig, ax = plt.subplots(figsize=(9, 4.5))
            for k, pair in enumerate(pairs):
                vals = []
                for g in groups:
                    m = next((r for r in rows if r["group"] == g and r["comparison"] == pair), None)
                    vals.append(float(m["median_ratio"]) if m and m["median_ratio"] else 0)
                ax.bar([i + (k - 1) * width for i in x], vals, width, label=pair)
            ax.axhline(1.0, color="black", linewidth=0.8)
            ax.set_xticks(x); ax.set_xticklabels([g.replace("_", "\n") for g in groups], fontsize=8)
            ax.set_ylabel("median server-time ratio (baseline / candidate)")
            ax.set_title("YuE2 mechanism A/R/B server-time ratios (provisional)")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(fig_dir / "fig_mechanism_ratios.svg")
            fig.savefig(fig_dir / "fig_mechanism_ratios.png", dpi=150)
            plt.close(fig)
    vae = read_json(root / "evidence/vae/vae_selection.json")
    if vae:
        rows = []
        for vtype, v in vae.get("by_vae", {}).items():
            for cand, c in v.get("candidates", {}).items():
                t = c.get("timing", {}).get("1", {})
                sum_s = t.get("sum_decode_cpu_s")
                if sum_s is None:
                    sum_s = t.get("audio_duration_weighted_mean_decode_cpu_s")
                rows.append({"vae": vtype, "candidate": cand,
                             "tolerance_pass": c.get("tolerance_pass"),
                             "sum_decode_cpu_s": sum_s,
                             "audio_weighted_s": t.get("audio_duration_weighted_mean_decode_cpu_s"),
                             "peak_vram_bytes": t.get("peak_vram_bytes_max")})
        if rows:
            with (data_dir / "fig_vae_timing.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
            labels = [f"{r['vae']}/{r['candidate']}" for r in rows]
            vals = [float(r["sum_decode_cpu_s"] or 0) for r in rows]
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(labels, vals)
            ax.set_ylabel("sum steady decode time over real latents (s)")
            ax.set_title("VAE candidate decode time (same inputs/core/halo)")
            ax.tick_params(axis="x", labelrotation=30)
            fig.tight_layout()
            fig.savefig(fig_dir / "fig_vae_timing.svg")
            fig.savefig(fig_dir / "fig_vae_timing.png", dpi=150)
            plt.close(fig)
    # kernel launch count figure (rocprofv3 HTTP trace)
    kdir = root / "evidence/kernel"
    krows = []
    for arm in ("A", "R", "B"):
        kp = kdir / f"{arm}_summary.json"
        if kp.is_file():
            d = json.loads(kp.read_text())
            dc = d.get("decode_counts", {})
            krows.append({"arm": arm,
                          "int8_gemv": dc.get("int8_gemv_launches_total") or 0,
                          "fused_quant": dc.get("fused_quant_launches_total") or 0,
                          "bf16_gemv": dc.get("bf16_gemv_launches_total") or 0})
    if krows:
        with (data_dir / "fig_kernel_counts.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(krows[0]))
            w.writeheader(); w.writerows(krows)
        arms = [r["arm"] for r in krows]
        x = list(range(len(arms)))
        fig, ax = plt.subplots(figsize=(7, 4))
        for k, off in (("int8_gemv", -0.2), ("fused_quant", 0.0), ("bf16_gemv", 0.2)):
            ax.bar([i + off for i in x], [r[k] for r in krows], 0.2, label=k)
        ax.set_xticks(x); ax.set_xticklabels(arms)
        ax.set_ylabel("launches in formal HTTP window")
        ax.set_title("rocprofv3 HTTP graph-replay kernel launch counts")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_kernel_counts.svg")
        fig.savefig(fig_dir / "fig_kernel_counts.png", dpi=150)
        plt.close(fig)
    # coverage figure from status
    status_path = root / "STATUS.json"
    if status_path.is_file():
        st = json.loads(status_path.read_text())
        gen = st.get("generation", {})
        sc = st.get("scoring", {})
        labels = ["mechanism", "WSB gen", "ASR", "metric", "sel A", "sel B"]
        vals = [gen.get("mechanism_completed", 0) / 93.0,
                gen.get("wsb_completed_slots", 0) / 768.0,
                sc.get("asr_repeats_completed", 0) / 3072.0,
                sc.get("metric_results_completed_total", 0) / 3840.0,
                sc.get("selected_A_completed", 0) / 192.0,
                sc.get("selected_B_completed", 0) / 192.0]
        crows = [{"stage": l, "fraction": v} for l, v in zip(labels, vals)]
        with (data_dir / "fig_coverage.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["stage", "fraction"])
            w.writeheader(); w.writerows(crows)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.bar(labels, [100 * v for v in vals])
        ax.set_ylabel("completed % of planned denominator")
        ax.set_ylim(0, 100)
        ax.set_title("Qualification coverage at this commit")
        ax.tick_params(axis="x", labelrotation=25)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_coverage.svg")
        fig.savefig(fig_dir / "fig_coverage.png", dpi=150)
        plt.close(fig)
    print("figures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
