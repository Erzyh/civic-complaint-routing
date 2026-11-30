"""Figure for the revised manuscript: adjusted accuracy (with 95% CI) and Macro F1 per corpus and system."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "analysis" / "v2" / "v2_summary.json").read_text(encoding="utf-8"))
OUT = ROOT / "manuscript" / "figures" / "results_v2.pdf"

CORPORA = [("gwangmyeong_filtered", "GWM-C"), ("gwangmyeong_full", "GWM-K"),
           ("chungnam_electronic", "CN-E"), ("chungnam_sinmungo", "CN-S")]
SYSTEMS = [("s0", "S0 Majority"), ("s2", "S2 Ontology only"), ("s3", "S3 LLM only"), ("s4", "S4 Ontology + LLM")]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # validated categorical slots 1-4
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"

# Same typeface as the paper and Figures 1-2: Linux Libertine via LaTeX (Type 1 fonts in the PDF)
plt.rcParams.update({"text.usetex": True,
                     "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{libertine}\usepackage[libertine]{newtxmath}",
                     "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True)
x = np.arange(len(CORPORA))
w = 0.2
for ax, metric, title in ((axes[0], "adjusted_acc", r"(A) Adjusted accuracy (95\% CI)"),
                          (axes[1], "macro_f1", "(B) Macro F1")):
    for k, ((sid, name), col) in enumerate(zip(SYSTEMS, COLORS)):
        vals = [S[c]["systems"][sid][metric] for c, _ in CORPORA]
        pos = x + (k - 1.5) * w
        ax.bar(pos, vals, w, color=col, edgecolor="white", linewidth=1.0, label=name, zorder=3)
        if metric == "adjusted_acc":
            lo = [v - S[c]["systems"][sid]["adjusted_ci"][0] for v, (c, _) in zip(vals, CORPORA)]
            hi = [S[c]["systems"][sid]["adjusted_ci"][1] - v for v, (c, _) in zip(vals, CORPORA)]
            ax.errorbar(pos, vals, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5, zorder=4)
    ax.set_title(title, loc="left", fontsize=8.5, color=INK)
    ax.set_xticks(x, [n for _, n in CORPORA])
    ax.set_ylim(0, 0.7 if metric == "adjusted_acc" else 0.4)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")
print(OUT)
