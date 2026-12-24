"""Figure 1 of the manuscript, from results_extended.json and the .tflite files. Usage: python make_figure.py"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(H, "results_extended.json")))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
BLUE, GREY, ORANGE = "#1F4E79", "#BFC7CF", "#C55A11"
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw={"width_ratios": [1.12, 1], "wspace": 0.34})
rows = [("Float32\nbaseline", "baseline"), ("50% pruned", "pruned"), ("INT8,\nper-channel", "int8"), ("INT8,\nper-tensor", "int8_per_tensor")]
for i, (_, k) in enumerate(rows):
    w = sum(t["bytes"] for t in d["single"]["tensors"][k]); n = os.path.getsize(os.path.join(H, k + ".tflite"))
    a.barh(i, w, color=BLUE, height=.52, label="Weights and biases" if i == 0 else None)
    a.barh(i, n - w, left=w, color=GREY, height=.52, label="Other file content" if i == 0 else None)
    a.text(0, i - .34, str(w), color=BLUE, ha="left", va="bottom", fontsize=7.5); a.text(w + (n - w) / 2, i, f"{n - w:,}", ha="center", va="center", fontsize=7.5)
    a.text(n + 50, i, f"{n:,}", va="center", fontsize=7.5, fontweight="bold")
a.set_yticks(range(4), [r[0] for r in rows]); a.set_ylim(3.5, -.75); a.set_xlim(0, 3700); a.set_xticks([0, 1000, 2000, 3000], ["0", "1,000", "2,000", "3,000"]); a.set_xlabel("File size (bytes)")
a.legend(loc="lower center", bbox_to_anchor=(.45, 1.0), ncols=2, fontsize=7.5, handlelength=1.2, columnspacing=1.2)
s = d["sizes"]; x = [r["params"] for r in s]
b.axhline(0, color="black", lw=.8); b.axvline(161, color="#8a8a8a", lw=.8, ls=":")
b.plot(x, [100 * (r["int8"] / r["float"] - 1) for r in s], "o-", ms=3, lw=1.2, color=ORANGE, label="Per-channel")
b.plot(x, [100 * (r["int8_per_tensor"] / r["float"] - 1) for r in s], "s--", ms=3, lw=1.2, color=BLUE, label="Per-tensor")
b.set_xscale("log"); b.set_xticks([30, 100, 300, 1000, 3000], ["30", "100", "300", "1,000", "3,000"]); b.minorticks_off()
b.set_ylim(-72, 30); b.text(150, -66, "161 parameters", fontsize=7.5, color="#555555", rotation=90, va="bottom", ha="right")
b.set_xlabel("Network parameters"); b.set_ylabel("INT8 file size change (%)")
b.legend(loc="lower center", bbox_to_anchor=(.45, 1.0), ncols=2, fontsize=7.5, handlelength=1.8, columnspacing=1.2)
for ax, l, dx in ((a, "a", -.3), (b, "b", -.26)): ax.text(dx, 1.06, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.savefig(os.path.join(H, "figure1.png"), dpi=300, bbox_inches="tight", pad_inches=.04)
