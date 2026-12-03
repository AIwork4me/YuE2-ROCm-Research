"""Plot audited host stage measurements using the same wall boundary."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(scoreboard, output):
    with scoreboard.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["status"] == "BASELINE_OBSERVED"]
    rows.sort(key=lambda row: (row["slot"], row["environment"]))
    labels = [f"{r['slot']} · {'Native' if r['environment'].startswith('Windows') else 'WSL2'}"
              for r in rows]
    categories = [
        ("ABC AR", "abc_ar_seconds", "#9eabc0"),
        ("Semantic AR", "semantic_ar_seconds", "#315da6"),
        ("NAR steps", "nar_step_wall_seconds", "#cf6847"),
        ("VAE decode", "vae_seconds", "#358476"),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.1), layout="constrained")
    offset = [0.0] * len(rows)
    for title, field, color in categories:
        time = [float(row[field]) for row in rows]
        ax.barh(labels, time, left=offset, color=color, label=title, height=0.64)
        offset = [a + b for a, b in zip(offset, time)]
    total = [float(row["wall_seconds"]) for row in rows]
    ax.barh(labels, [a - b for a, b in zip(total, offset)], left=offset,
            color="#d6dce5", label="Unattributed wall time", height=0.64)
    ax.set_xlabel("Process start to exit after WAV write (seconds)")
    ax.set_title("YR-PERF-1.4 cold-start baselines on Radeon 8060S", loc="left")
    ax.set_xlim(0, max(total) * 1.15)
    for i, row in enumerate(rows):
        ax.text(total[i] + 5, i, f"{total[i]:.1f} s", va="center", color="#172339", fontsize=9)
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, -0.34), ncol=3, frameon=False)
    fig.savefig(output, dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scoreboard", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.scoreboard, args.output)
