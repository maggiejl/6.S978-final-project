"""Experiment 1 figures (edit-only harness), computed from the saved runs.

  exp1_width.pdf       test agreement vs teacher width, (a) GPT models, (b) Claude models, against the non-LLM
                       references
  exp1_strategies.pdf  what each run did to the weights, per model and teacher width
  exp1_bypass.pdf      always-on linear units (GPT-6.2 Astra and Fable 5.2, width 64) vs the
                       least-squares-optimal linear correction

Usage (from the repo root): .venv/bin/python paper/figures/make_exp1.py
Also prints the numbers quoted in the results section.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from weightedit.analyze import load_rows  # noqa: E402
from weightedit.metrics import unit_origins  # noqa: E402
from weightedit.mlp import forward  # noqa: E402
from weightedit.prompts import parse_student_json  # noqa: E402
from weightedit.references import magnitude_keep  # noqa: E402
from weightedit.teachers import get_data, load_teacher  # noqa: E402

OUT = Path(__file__).resolve().parent
ARCHS = ["h8", "h16", "h32", "h64"]
WIDTH = {"h8": 8, "h16": 16, "h32": 32, "h64": 64}
GPT = ["gpt-3.5", "gpt-4", "gpt-4.1", "gpt-5.6-sol", "gpt-6.2-astra"]
CLAUDE = ["claude-haiku-5.5", "claude-sonnet-5.5", "claude-opus-5.5", "claude-fable-5.2"]
LABEL = {"gpt-3.5": "GPT-3.5", "gpt-4": "GPT-4", "gpt-4.1": "GPT-4.1", "gpt-5.6-sol": "GPT-5.6 Sol",
         "gpt-6.2-astra": "GPT-6.2 Astra", "claude-haiku-5.5": "Haiku 5.5", "claude-sonnet-5.5": "Sonnet 5.5",
         "claude-opus-5.5": "Opus 5.5", "claude-fable-5.2": "Fable 5.2"}
# reference palette (dataviz skill), categorical slots in fixed order
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
# names match the text: one name per reference method
REFS = [("magnitude_pruning", "magnitude pruning", (0, (1, 2))),
        ("prune_bias", "pruning + bias correction", (0, (6, 2, 1, 2))),
        ("prune_refit_gauss", "pruning + least-squares refit", "-"),
        ("distill", "distillation reference (uses data)", (0, (10, 3)))]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def ref_values(arch: str) -> dict:
    t = load_teacher(arch)
    refs = json.loads((t_dir := ROOT / "artifacts" / "teachers" / arch / "references.json").read_text())
    out = {k: v["test_agreement"] for k, v in refs.items()}
    out["magnitude_pruning"] = t.baselines["magnitude_pruning"]["test_agreement"]
    out["distill"] = t.baselines["distillation_ceiling"]["test_agreement_mean"]
    return out


def boot(vecs: list[np.ndarray], n: int = 2000) -> tuple[float, float]:
    A = np.stack(vecs)
    rng = np.random.default_rng(0)
    m = [A[rng.integers(0, len(A), len(A))][:, rng.integers(0, A.shape[1], A.shape[1])].mean() for _ in range(n)]
    return tuple(np.percentile(m, [2.5, 97.5]))


# ---------------------------------------------------------------- data
rows = [r for res in ("results", "results_claude") for r in load_rows(ROOT / res)
        if r["harness"] == "edit_only" and r["usable"]]
cell = {}
for r in rows:
    cell.setdefault((r["model"], r["arch"]), []).append(r)
stats = {}
for k, rs in cell.items():
    lo, hi = boot([r["_agree"] for r in rs])
    stats[k] = (np.mean([r["test_agreement"] for r in rs]), lo, hi, len(rs))
refs = {a: ref_values(a) for a in ARCHS}

# ---------------------------------------------------------------- figure 1: width
COLOR = {m: SERIES[i] for i, m in enumerate(GPT)} | {m: c for m, c in zip(CLAUDE, [SERIES[5], SERIES[6], SERIES[7], INK2])}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
for panel, models, title in [(ax, GPT, "(a) GPT models"), (bx, CLAUDE, "(b) Claude models")]:
    ref_handles = []
    for key, lab, ls in REFS:
        ref_handles += panel.plot([WIDTH[a] for a in ARCHS], [refs[a][key] for a in ARCHS], color=MUTED, lw=1,
                                  ls=ls, zorder=1, label=lab)
    for i, m in enumerate(models):
        xs = [WIDTH[a] * (1 + 0.035 * (i - (len(models) - 1) / 2)) for a in ARCHS]  # dodge so CIs do not overlap
        ys = [stats[(m, a)][0] for a in ARCHS]
        err = np.array([[stats[(m, a)][0] - stats[(m, a)][1], stats[(m, a)][2] - stats[(m, a)][0]] for a in ARCHS]).T
        panel.errorbar(xs, ys, yerr=err, color=COLOR[m], lw=2, marker="o", ms=4.5, capsize=0, elinewidth=1,
                       mec="white", mew=1, label=LABEL[m], zorder=3)
    panel.set_xscale("log", base=2)
    panel.set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"])
    panel.minorticks_off()
    panel.set_xlim(6.8, 76)
    panel.set_ylim(0, 1)
    panel.set_xlabel("teacher hidden width (student has half)")
    panel.grid(axis="y", color=GRID, lw=0.6)
    panel.set_title(title, loc="left", fontsize=8.5, color=INK)
    model_handles = [h for h in panel.get_legend_handles_labels()[0] if h not in ref_handles]
    panel.legend(model_handles, [LABEL[m] for m in models], fontsize=6.8, frameon=False, loc="upper left",
                 handlelength=1.6)
ax.set_ylabel("test agreement with teacher")
order = GPT + CLAUDE
fig.tight_layout(w_pad=1.5, rect=(0, 0.09, 1, 1))
fig.legend(ref_handles, [lab for _, lab, _ in REFS], loc="lower center", ncol=4, fontsize=6.5, frameon=False,
           handlelength=2.6, title="non-LLM references (gray lines)", title_fontsize=6.8, bbox_to_anchor=(0.5, -0.01))
fig.savefig(OUT / "exp1_width.pdf", bbox_inches="tight")
fig.savefig(OUT / "exp1_width.png", dpi=200, bbox_inches="tight")

# ---------------------------------------------------------------- strategies
data = get_data()
X_all = np.vstack([data.X_train, data.X_val, data.X_test])
STRATS = [("broken", "broken student (one class)", "#c9c8c2", "×"),
          ("new", "writes other units", "#e34948", "n"),
          ("first", "keeps first half of units", SERIES[3], "f"),
          ("select", "selects units", SERIES[4], "s"),
          ("bias", "selects units + fixes output bias", SERIES[0], "b"),
          ("refit", "selects units + rewrites output weights", SERIES[6], "w"),
          ("modify", "rewrites kept units' weights", SERIES[2], "m"),
          ("linear", "adds always-on linear units", SERIES[5], "L")]


def strategy(model: str, arch: str, seed: int) -> str:
    res = "results" if model.startswith("gpt") else "results_claude"
    t = load_teacher(arch)
    st = parse_student_json((ROOT / res / "workspaces" / f"{model}__{arch}__edit_only__s{seed}" / "student.json")
                            .read_text(), t.meta["student_sizes"])
    st = {k: np.asarray(v) for k, v in st.items()}
    if len(set(forward(st, X_all).argmax(1))) <= 1:
        return "broken"
    if ((X_all @ st["W1"] + st["b1"]) > 0).all(0).any():
        return "linear"
    uo = unit_origins(st, t.params)
    cf = uo["copied_from"]
    if uo["n_copied"] < uo["n_units"]:
        # units close to teacher units (cos >= 0.8) but edited: the model rewrote kept units
        T = np.vstack([t.params["W1"], t.params["b1"]]).T
        S = np.vstack([st["W1"], st["b1"]]).T
        cos = (S / np.linalg.norm(S, axis=1, keepdims=True)) @ (T / np.linalg.norm(T, axis=1, keepdims=True)).T
        changed_out = not np.allclose(st["b2"], t.rounded["b2"], atol=1e-3)
        return "modify" if (cos.max(1) >= 0.8).all() and changed_out else "new"
    r = t.rounded
    if not np.allclose(st["W2"], r["W2"][cf], atol=1e-3):
        return "refit"
    if not np.allclose(st["b2"], r["b2"], atol=1e-3):
        return "bias"
    return "first" if sorted(cf) == list(range(len(cf))) else "select"


strat = {}
for r in rows:
    strat.setdefault((r["model"], r["arch"]), []).append(strategy(r["model"], r["arch"], r["seed"]))

fig, ax = plt.subplots(figsize=(7.2, 2.9))
cw, ch, gap = 1.0, 1.0, 0.08
sinfo = {k: (lab, col, g) for k, lab, col, g in STRATS}
for i, m in enumerate(order):
    y = len(order) - 1 - i
    for j, a in enumerate(ARCHS):
        ss = strat.get((m, a))
        x0 = j * 4.3
        if not ss:
            ax.text(x0 + 1.5, y + 0.45, "not run", ha="center", va="center", fontsize=6, color=MUTED)
            continue
        for k, s in enumerate(sorted(ss, key=[x[0] for x in STRATS].index)):
            lab, col, g = sinfo[s]
            ax.add_patch(Rectangle((x0 + k * (cw + gap), y + gap), cw, ch - 2 * gap, fc=col, ec="white", lw=1))
            ax.text(x0 + k * (cw + gap) + cw / 2, y + 0.5, g, ha="center", va="center", fontsize=6.5,
                    color="white" if s not in ("broken", "first") else INK)
        mean = stats[(m, a)][0]
        ax.text(x0 + 3 * (cw + gap) + 0.12, y + 0.5, f"{mean:.2f}", ha="left", va="center", fontsize=6.3, color=INK2)
ax.axhline(len(CLAUDE), color=GRID, lw=0.8)
ax.set_xlim(-0.2, 4 * 4.3)
ax.set_ylim(0, len(order))
ax.set_yticks(np.arange(len(order)) + 0.5, [LABEL[m] for m in order[::-1]], fontsize=7)
ax.set_xticks([j * 4.3 + 1.6 for j in range(4)], [f"width {WIDTH[a]}" for a in ARCHS], fontsize=7)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.xaxis.tick_top()
handles = [Rectangle((0, 0), 1, 1, fc=col) for _, _, col, _ in STRATS]
ax.legend(handles, [f"{g}  {lab}" for _, lab, _, g in STRATS], fontsize=6.3, frameon=False, ncol=2,
          loc="upper center", bbox_to_anchor=(0.5, -0.02), handlelength=1.2, columnspacing=1.5)
fig.tight_layout()
fig.savefig(OUT / "exp1_strategies.pdf", bbox_inches="tight")
fig.savefig(OUT / "exp1_strategies.png", dpi=200, bbox_inches="tight")

# ---------------------------------------------------------------- always-on linear units
G = np.random.default_rng(123).normal(size=(20000, 12))
relu = lambda z: np.maximum(z, 0)


def linear_units(model: str, arch: str, seed: int):
    """The linear map a run's always-on units add vs the LS-optimal linear fit of the dropped units, or None."""
    res = "results" if model.startswith("gpt") else "results_claude"
    t = load_teacher(arch)
    tr = t.rounded
    st = {k: np.asarray(v) for k, v in parse_student_json(
        (ROOT / res / "workspaces" / f"{model}__{arch}__edit_only__s{seed}" / "student.json").read_text(),
        t.meta["student_sizes"]).items()}
    lin = ((G @ st["W1"] + st["b1"]) > 0).all(0)
    if not lin.any():
        return None
    slope = st["W1"][:, lin] @ st["W2"][lin]           # the linear map the always-on units add, 12 x 11
    T = np.vstack([tr["W1"], tr["b1"]]).T
    S = np.vstack([st["W1"][:, ~lin], st["b1"][~lin]]).T
    kept = ((S / np.linalg.norm(S, axis=1, keepdims=True)) @ (T / np.linalg.norm(T, axis=1, keepdims=True)).T).argmax(1)
    drop = np.setdiff1d(np.arange(tr["W1"].shape[1]), kept)
    target = relu(G @ tr["W1"][:, drop] + tr["b1"][drop]) @ tr["W2"][drop]  # what the dropped units added
    opt, *_ = np.linalg.lstsq(np.hstack([G, np.ones((len(G), 1))]), target, rcond=None)
    r_ = float(np.corrcoef(slope.ravel(), opt[:-1].ravel())[0, 1])
    info = dict(model=model, arch=arch, seed=seed, n_linear=int(lin.sum()), n_kept=len(set(kept.tolist())),
                bias=sorted(set(np.round(st["b1"][lin], 1).tolist())), r=round(r_, 3),
                norm_ratio=round(float(np.linalg.norm(slope) / np.linalg.norm(opt[:-1])), 3))
    return slope, opt[:-1], info


fig, ax = plt.subplots(figsize=(3.2, 3.0))
bypass = []
for model, color in [("gpt-6.2-astra", SERIES[0]), ("claude-fable-5.2", INK2)]:
    for s in range(3):
        out = linear_units(model, "h64", s)
        if out is None:
            continue
        slope, opt, info = out
        bypass.append(info)
        ax.scatter(opt.ravel(), slope.ravel(), s=9, color=color, alpha=0.55, lw=0)
lim = max(abs(np.array(ax.get_xlim())).max(), abs(np.array(ax.get_ylim())).max())
ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1, ls=(0, (4, 2)))
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_aspect("equal")
ax.set_xlabel("least-squares-optimal linear map (entry)")
ax.set_ylabel("linear map from always-on units (entry)")
n_astra = sum(b["model"] == "gpt-6.2-astra" for b in bypass)
n_fable = sum(b["model"] == "claude-fable-5.2" for b in bypass)
ax.legend(handles=[plt.Line2D([], [], ls="", marker="o", ms=4, color=SERIES[0], label=f"GPT-6.2 Astra ({n_astra} runs)"),
                   plt.Line2D([], [], ls="", marker="o", ms=4, color=INK2, label=f"Fable 5.2 ({n_fable} run)")],
          fontsize=6.5, frameon=False, loc="upper left", handletextpad=0.2)
ax.grid(color=GRID, lw=0.6)
fig.tight_layout()
fig.savefig(OUT / "exp1_bypass.pdf", bbox_inches="tight")
fig.savefig(OUT / "exp1_bypass.png", dpi=200, bbox_inches="tight")

# ---------------------------------------------------------------- paired differences vs references (test set)
from weightedit.references import bias_fix, merge_units, refit  # noqa: E402

Gs = np.random.default_rng(123).normal(size=(20000, 12))


def ref_agree_vectors(arch: str) -> dict:
    t = load_teacher(arch)
    tr, y = t.rounded, forward(t.params, data.X_test).argmax(1)
    keep = magnitude_keep(tr)
    S = {"neuron merging": merge_units(tr), "pruning + bias correction": bias_fix(tr, keep, Gs),
         "pruning + LS refit": refit(tr, keep, Gs, forward(tr, Gs))[0]}
    return {k: forward(v, data.X_test).argmax(1) == y for k, v in S.items()}


def paired(A: list[np.ndarray], b: np.ndarray, n: int = 2000) -> str:
    A = np.stack(A)
    rng = np.random.default_rng(0)
    d = []
    for _ in range(n):
        x = rng.integers(0, len(b), len(b))
        d.append(A[rng.integers(0, len(A), len(A))][:, x].mean() - b[x].mean())
    lo, hi = np.percentile(d, [2.5, 97.5])
    return f"{A.mean() - b.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"


print("paired differences, model - reference (test set)")
for a in ARCHS:
    R = ref_agree_vectors(a)
    for m in ["gpt-5.6-sol", "gpt-6.2-astra"] + CLAUDE:
        if (m, a) in cell:
            print(a, LABEL[m], " | ".join(f"{k}: {paired([r['_agree'] for r in cell[(m, a)]], v)}" for k, v in R.items()))

# ---------------------------------------------------------------- numbers for the text
print("cell means (test) and 95% CI")
for m in order:
    print(LABEL[m], " ".join(f"{a}:{stats[(m, a)][0]:.3f}[{stats[(m, a)][1]:.2f},{stats[(m, a)][2]:.2f}]"
                             for a in ARCHS if (m, a) in stats))
print("strategies")
for m in order:
    print(LABEL[m], {a: strat[(m, a)] for a in ARCHS if (m, a) in strat})
print("always-on units, width 64:", *bypass, sep="\n  ")
print("always-on units, all Claude/GPT runs:")
for (m, a), rs in sorted(cell.items()):
    for r in rs:
        out = linear_units(m, a, r["seed"])
        if out:
            print("  ", out[2])

# ---------------------------------------------------------------- model vs model, per width (test set)
print("paired differences between models (test set), A - B")
for a in ARCHS:
    for A, B in [("claude-fable-5.2", "claude-opus-5.5"), ("claude-fable-5.2", "gpt-6.2-astra"),
                 ("gpt-6.2-astra", "gpt-5.6-sol"), ("claude-fable-5.2", "gpt-5.6-sol")]:
        if (A, a) in cell and (B, a) in cell:
            P = np.stack([r["_agree"] for r in cell[(A, a)]])
            Q = np.stack([r["_agree"] for r in cell[(B, a)]])
            rng = np.random.default_rng(0)
            d = []
            for _ in range(2000):
                x = rng.integers(0, P.shape[1], P.shape[1])
                d.append(P[rng.integers(0, len(P), len(P))][:, x].mean() - Q[rng.integers(0, len(Q), len(Q))][:, x].mean())
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"  {a} {LABEL[A]} - {LABEL[B]}: {P.mean() - Q.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
print("run cost/time (Claude edit only):")
for m in CLAUDE:
    for a in ARCHS:
        rs = cell[(m, a)]
        print(f"  {LABEL[m]} {a}: mean ${np.mean([r['cost_usd'] or 0 for r in rs]):.2f}, "
              f"{np.mean([r['completion_tokens'] or 0 for r in rs]):.0f} output tokens, "
              f"{np.mean([r['seconds'] for r in rs]) / 60:.1f} min, tool calls {[r['n_tool_calls'] for r in rs]}")
print("refs", {a: {k: round(v, 3) for k, v in refs[a].items()} for a in ARCHS})
