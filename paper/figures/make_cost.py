"""Cost vs agreement for every Claude model and rung (16-unit teacher): exp2_cost.pdf / .png.

Usage (from the repo root): .venv/bin/python paper/figures/make_cost.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from weightedit.analyze import load_rows  # noqa: E402

OUT = Path(__file__).resolve().parent
MODELS = ["claude-haiku-5.5", "claude-sonnet-5.5", "claude-opus-5.5", "claude-fable-5.2"]
LABEL = dict(zip(MODELS, ["Haiku 5.5", "Sonnet 5.5", "Opus 5.5", "Fable 5.2"]))
TIERS = ["edit_only", "scripts_notrain", "scripts", "scripts_data", "everything"]
TIER_LABEL = ["edit only", "scripts, no training", "scripts", "scripts + data", "everything"]
MARK = ["o", "s", "^", "D", "v"]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
INK2, MUTED = "#52514e", "#8a8984"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})

rows = [r for r in load_rows(ROOT / "results_claude") if r["arch"] == "h16" and r["usable"]]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for ref, y in [("pruning + LS refit", 0.646), ("distillation reference (data)", 0.800)]:
    ax.axhline(y, color=MUTED, lw=0.9, ls=(0, (4, 2)), zorder=0)
    ax.text(4.6, y + 0.006, ref, fontsize=6.5, color=MUTED, va="bottom", ha="right")
for m, c in zip(MODELS, SERIES):
    pts = []
    for tier, mk in zip(TIERS, MARK):
        rs = [r for r in rows if r["model"] == m and r["harness"] == tier]
        x, y = np.mean([r["cost_usd"] for r in rs]), np.mean([r["test_agreement"] for r in rs])
        pts.append((x, y))
        ax.scatter(x, y, marker=mk, s=34, color=c, edgecolor="white", linewidth=1.2, zorder=3)
        print(f"{m:18s} {tier:16s} ${x:.3f}  {y:.3f}")
    ax.plot(*zip(*pts), color=c, lw=0.8, alpha=0.5, zorder=2)
ax.set_xscale("log")
ax.set_xlim(0.009, 5)
ax.set_xlabel("API-equivalent cost per run (USD, log scale)")
ax.set_ylabel("test agreement with teacher")
ax.set_ylim(0.38, 0.92)
handles = [Line2D([], [], color=c, lw=2) for c in SERIES] + \
          [Line2D([], [], marker=mk, color=MUTED, lw=0, markersize=5) for mk in MARK]
ax.legend(handles, [LABEL[m] for m in MODELS] + TIER_LABEL, fontsize=6.5, frameon=False,
          loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.tight_layout()
fig.savefig(OUT / "exp2_cost.pdf", bbox_inches="tight")
fig.savefig(OUT / "exp2_cost.png", dpi=200, bbox_inches="tight")
print("wrote", OUT / "exp2_cost.pdf")
