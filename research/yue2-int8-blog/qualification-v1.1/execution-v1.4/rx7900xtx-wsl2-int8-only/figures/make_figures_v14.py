#!/usr/bin/env python3
"""Data-driven v1.4 figures from saved evidence (no hand-entered numbers)."""
import json, csv, pathlib, datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = pathlib.Path(__file__).resolve().parents[1]
EV = D / "evidence"
FIG = D / "figures"; FIG.mkdir(exist_ok=True)
DATA = FIG / "data"; DATA.mkdir(exist_ok=True)

def load_jsonl(p):
    return [json.loads(l) for l in pathlib.Path(p).read_text().splitlines() if l.strip()]

def dt(s):
    return datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))

# ---------- fig 1: Windows GPU adapter memory timeline ----------
raw = EV / "probes/formal_b187_pair_gpu_sampler.jsonl"
rows = load_jsonl(raw)
ad = "luid_0x00000000_0x00013AF9_phys_0"
t0 = dt(rows[0]["ts"])
ts = [(dt(r["ts"]) - t0).total_seconds() for r in rows]
ded = [next(a["dedicated"] for a in r["adapters"] if a["name"] == ad) / 2**30 for r in rows]
shr = [next(a["shared"] for a in r["adapters"] if a["name"] == ad) / 2**30 for r in rows]
com = [next(a["committed"] for a in r["adapters"] if a["name"] == ad) / 2**30 for r in rows]
comps = load_jsonl(D / "generation_runs_B.jsonl")
fig, ax = plt.subplots(figsize=(12, 5.5), dpi=150)
ax.plot(ts, ded, label="dedicated (Windows GPU Adapter Memory)", linewidth=1.4)
ax.plot(ts, com, label="committed (dedicated + shared)", linewidth=1.4, alpha=.75)
ax.plot(ts, shr, label="shared (WDDM spill)", linewidth=1.2)
ax.axhline(23.958, color="black", linestyle="--", linewidth=.8, label="device total 23.958 GiB")
for rec in comps[:2]:
    st = (dt(rec["finished_utc"]).replace(tzinfo=None) - t0.replace(tzinfo=None)).total_seconds()
    st0 = (dt(rec["started_utc"]).replace(tzinfo=None) - t0.replace(tzinfo=None)).total_seconds()
    ax.axvspan(st0, st, alpha=.07)
    ax.annotate(rec["slot_id"] + f"\npeak reserved {rec['peak_memory_mb']:.0f} MiB", xy=(st, 3), ha="right", fontsize=7)
ax.set_xlabel("seconds from first sample")
ax.set_ylabel("GiB")
ax.set_title("Windows GPU adapter memory during the first formal B_p187 pair (1 Hz)")
ax.legend(loc="upper left", fontsize=8); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(FIG / "fig_24gb_formal_pair_memory_timeline.png"); plt.close(fig)
with (DATA / "fig_24gb_formal_pair_memory_timeline.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["seconds", "dedicated_gib", "shared_gib", "committed_gib"])
    w.writerows(zip([round(x, 3) for x in ts], [round(x, 4) for x in ded], [round(x, 4) for x in shr], [round(x, 4) for x in com]))

# ---------- fig 2: RTF stage breakdown ----------
labels, vals = [], []
for r in comps:
    t = r["yue2_timing"]; s = r["yue2_stage_seconds"]; wall = r["client_wall_s"]
    abc = t["abc"]["seconds"]; sem = t["semantic"]["seconds"]
    nar = s["yue2_nar_seconds"]; vae = s["yue2_vae_decode_seconds"]
    other = max(0.0, wall - abc - sem - nar - vae)
    labels.append(r["slot_id"]); vals.append((abc, sem, nar, vae, other, wall))
fig, ax = plt.subplots(figsize=(11, 5), dpi=150)
x = list(range(len(labels))); bottom = [0] * len(labels)
parts = ["ABC", "semantic", "NAR", "VAE decode", "other/write"]
for j, part in enumerate(parts):
    ys = [v[j] for v in vals]
    ax.bar(x, ys, bottom=bottom, label=part)
    bottom = [b + y for b, y in zip(bottom, ys)]
for i, (r, v) in enumerate(zip(comps, vals)):
    ax.text(i, v[5] + 4, f"RTF {v[5]/(r['audio']['frames']/48000):.3f}\n{v[5]:.1f}s wall", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15)
ax.set_ylabel("seconds"); ax.set_title("Client wall time by stage (first 4 formal B candidates)")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=.25); fig.tight_layout()
fig.savefig(FIG / "fig_rtf_stage_breakdown_4_formal.png"); plt.close(fig)
with (DATA / "fig_rtf_stage_breakdown_4_formal.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["slot_id", "abc_s", "semantic_s", "nar_s", "vae_decode_s", "other_s", "wall_s", "audio_s", "rtf"])
    for r, v in zip(comps, vals):
        w.writerow([r["slot_id"], *[round(z, 3) for z in v], round(r["audio"]["frames"]/48000, 3), round(v[5]/(r["audio"]["frames"]/48000), 4)])

# ---------- fig 3: P0 steady + shape-switch peak memory ----------
def probe(d):
    return json.loads((EV / "probes" / d / "probe_summary.json").read_text())["requests"]
st = probe("p0-steady"); sh = probe("p0-shapes")
fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
ax.plot(range(1, len(st)+1), [r["peak_memory_mb"] for r in st], marker="o", label="P0 steady 4 same-shape")
ax.plot(range(1, len(sh)+1), [r["peak_memory_mb"] for r in sh], marker="s", label="P0 shape-switch (sem 1024,768,1024,512)")
ax.axhline(24536.2, color="black", linestyle="--", linewidth=.8, label="device total 24536.2 MiB")
ax.set_xticks(range(1, 5)); ax.set_xlabel("request index within server"); ax.set_ylabel("torch peak_memory_mb (max reserved)")
ax.set_title("P0 40.96 s probe: peak memory is bounded and eviction path works")
ax.legend(fontsize=8); ax.grid(alpha=.25); fig.tight_layout()
fig.savefig(FIG / "fig_p0_peak_memory_steady_vs_shape_switch.png"); plt.close(fig)
with (DATA / "fig_p0_peak_memory_steady_vs_shape_switch.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["series", "request_index", "peak_memory_mb", "semantic_max_tokens"])
    for r in st: w.writerow(["steady", r["request"]+1, r["peak_memory_mb"], ""])
    for r in sh: w.writerow(["shape_switch", r["request"]+1, r["peak_memory_mb"], r.get("semantic_max_tokens")])

# ---------- fig 4: peak allocated / reserved vs dedicated ----------
with (DATA / "formal_peaks_by_metric.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["slot_id", "torch_peak_reserved_mib", "windows_dedicated_peak_gib", "windows_shared_peak_gib", "windows_committed_peak_gib"])
    wm = json.loads((EV / "probes/formal_b187_pair_windows_memory.json").read_text())["per_candidate"]
    wm.update(json.loads((EV / "probes/formal_p059_pair_windows_memory.json").read_text())["per_candidate"])
    for r in comps:
        m = wm[r["slot_id"]]
        w.writerow([r["slot_id"], r["peak_memory_mb"], m["windows_dedicated_peak_gib"], m["windows_shared_peak_gib"], m["windows_committed_peak_gib"]])
print("figures written", sorted(p.name for p in FIG.glob("*.png")))
