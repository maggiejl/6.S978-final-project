"""Aggregate saved runs into a CSV, summary tables, and figures.

Usage: python -m weightedit.analyze [--dry-run | --dir results_claude]
Writes <results>/summary.csv and <results>/figures/*.png.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .harness import HARNESSES
from .mlp import forward
from .models import MODEL_ORDER as _GPT_ORDER, MODELS
from .run_claude import CLAUDE_MODELS

MODEL_ORDER = _GPT_ORDER + list(CLAUDE_MODELS)
from .metrics import unit_origins
from .prompts import ParseError, parse_student_json
from .references import keep_units
from .teachers import ARCHS, TEACHER_DIR, get_data, load_teacher

ROOT = Path(__file__).resolve().parent.parent
N_BOOT = 2000
REF_LABELS = {  # references.json key -> label (see weightedit/references.py)
    "merge": "neuron merging",
    "prune_bias": "prune + bias fix",
    "prune_refit_gauss": "prune + LS refit, N(0,1)",
    "prune_refit_data": "prune + LS refit, train data",
    "greedy_refit_gauss": "greedy + LS refit, N(0,1)",
    "greedy_refit_data": "greedy + LS refit, train data",
    "distill_from_pruned": "distill from pruned",
}


def load_refs(arch: str) -> dict:
    p = TEACHER_DIR / arch / "references.json"
    return json.loads(p.read_text()) if p.exists() else {}

FIELDS = ["model", "arch", "harness", "seed", "valid", "test_agreement", "test_kl",
          "ood_agreement", "ood_kl", "test_accuracy", "error_agreement", "pct_of_distill_ref",
          "all_agreement", "best_of_3", "beats_pruning", "equivalent_distill_steps", "n_copied", "n_copied_exact", "n_new", "all_zero", "context_overflow", "usable", "n_tool_calls", "end_reason", "seconds",
          "prompt_tokens", "completion_tokens", "cost_usd", "failure",
          "dec_kept", "dec_kept_bias", "dec_kept_w2", "dec_full"]


def load_rows(res: Path) -> list[dict]:
    data = get_data()
    rows = []
    for p in sorted((res / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        f = r["final"]
        row = {k: r.get(k) for k in ["model", "arch", "harness", "seed", "n_tool_calls", "end_reason", "seconds",
                                     "prompt_tokens", "completion_tokens", "cost_usd"]}
        row["valid"] = f["valid"]
        row["failure"] = None if f["valid"] else f.get("reason")
        for k in ["test_agreement", "test_kl", "ood_agreement", "ood_kl", "test_accuracy", "error_agreement",
                  "beats_pruning", "equivalent_distill_steps", "all_zero", "val_agreement"]:
            row[k] = f.get(k)
        row["pct_of_distill_ref"] = f.get("pct_of_distill_ceiling")
        # Requests larger than the model's context window were silently compressed by OpenRouter before
        # transforms=[] was set; such runs did not see the whole conversation and should be excluded.
        ctx = MODELS.get(r["model"], {}).get("context", 10**9)
        row["context_overflow"] = not (r.get("compression_off") or str(r.get("end_reason")).startswith("context_exhausted")) and any((s["usage"].get("prompt_tokens") or 0) + (s["usage"].get("completion_tokens") or 0) > ctx
                                      for s in r.get("steps", []) if s.get("usage"))
        row["usable"] = bool(f["valid"] and not row["context_overflow"]
                             and not str(r.get("end_reason") or "").startswith(
                                 ("api_error", "mcp_failed", "sandbox_failed", "sandbox_hung", "episode_timeout", "network_error")))
        row["n_copied"] = f.get("unit_origins", {}).get("n_copied")
        row["n_new"] = f.get("unit_origins", {}).get("n_new")
        row["_agree"] = row["_agree_all"] = None
        ws = res / "workspaces" / p.stem / "student.json"
        if row["usable"] and ws.exists():
            teacher = load_teacher(row["arch"])
            try:
                st = parse_student_json(ws.read_text(), teacher.meta["student_sizes"])
            except ParseError:
                st = None
            if st is not None:
                uo = unit_origins(st, teacher.params)  # scale-invariant copy detector
                row["n_copied"], row["n_copied_exact"], row["n_new"] = uo["n_copied"], uo["n_copied_exact"], uo["n_new"]
                row["_agree"] = (forward(st, data.X_test).argmax(1) == forward(teacher.params, data.X_test).argmax(1))
                if row["harness"] == "edit_only":
                    # Edit-only agents never see any data, so every real input is unseen: score on all 990.
                    X_all = np.vstack([data.X_train, data.X_val, data.X_test])
                    row["_agree_all"] = forward(st, X_all).argmax(1) == forward(teacher.params, X_all).argmax(1)
                    row["all_agreement"] = float(row["_agree_all"].mean())
                if row["harness"] == "edit_only" and uo["n_copied"] == uo["n_units"]:
                    row.update(decompose(st, teacher, uo["copied_from"], data))
        rows.append(row)
    return rows


def decompose(st: dict, teacher, kept: list[int], data) -> dict:
    """Edit-only students that copied every unit: score (a) the kept units with the teacher's own output
    layer, (b) + the model's output bias, (c) + the model's output weights only, (d) the full student.
    (a)->(b)->(d) and (a)->(c)->(d) are the two orders of adding the two edits."""
    t = teacher.rounded
    base = keep_units(t, kept)
    base["W1"], base["b1"] = st["W1"], st["b1"]
    with_bias = dict(base, b2=st["b2"])
    with_w2 = dict(base, W2=st["W2"])
    agree = lambda s: float((forward(s, data.X_test).argmax(1) == forward(teacher.params, data.X_test).argmax(1)).mean())
    return {"dec_kept": agree(base), "dec_kept_bias": agree(with_bias), "dec_kept_w2": agree(with_w2),
            "dec_full": agree(st)}


def boot_ci(rs: list[dict], key: str = "_agree") -> str:
    """95% bootstrap CI of the mean agreement, resampling seeds and examples jointly."""
    vecs = [r[key] for r in rs if r[key] is not None]
    if len(vecs) < 2:
        return "—"
    A = np.stack(vecs)
    rng = np.random.default_rng(0)
    n_s, n_x = A.shape
    means = [A[rng.integers(0, n_s, n_s)][:, rng.integers(0, n_x, n_x)].mean() for _ in range(N_BOOT)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return f"[{lo:.3f}, {hi:.3f}]"


def paired_diff(a: list[dict], b: list[dict], key: str = "_agree") -> str:
    """Mean agreement of group a minus group b, with a 95% bootstrap CI. Both groups are scored on the same
    examples, so each bootstrap draw resamples the examples once for both (most example noise cancels) and
    resamples runs within each group."""
    A = [r[key] for r in a if r[key] is not None]
    B = [r[key] for r in b if r[key] is not None]
    if not A or not B:
        return "—"
    A, B = np.stack(A), np.stack(B)
    rng = np.random.default_rng(0)
    n_x = A.shape[1]
    diffs = []
    for _ in range(N_BOOT):
        x = rng.integers(0, n_x, n_x)
        diffs.append(A[rng.integers(0, len(A), len(A))][:, x].mean() - B[rng.integers(0, len(B), len(B))][:, x].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    star = " *" if lo > 0 or hi < 0 else ""
    return f"{A.mean() - B.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{star}"


def paired_table(rows: list[dict], comparisons: list[tuple[str, dict, dict]], key: str, title: str) -> None:
    """comparisons: (label, filter for group a, filter for group b); filters match row fields exactly."""
    pick = lambda f: [r for r in rows if r["usable"] and all(r[k] == v for k, v in f.items())]
    out = [(lab, pick(fa), pick(fb)) for lab, fa, fb in comparisons]
    out = [(lab, a, b) for lab, a, b in out if a and b]
    if not out:
        return
    print(f"\n## {title}")
    print("comparison | n runs (a/b) | difference in agreement [95% paired CI]  (* = CI excludes 0)")
    for lab, a, b in out:
        print(f"{lab} | {len(a)}/{len(b)} | {paired_diff(a, b, key)}")


def best_of(rs: list[dict]) -> str:
    """Test agreement of the run with the highest validation agreement (what a user picking by val gets)."""
    v = [r for r in rs if r.get("val_agreement") is not None]
    return f"{max(v, key=lambda r: r['val_agreement'])['test_agreement']:.3f}" if v else "—"


def _mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"


def table(rows: list[dict], keys: tuple[str, ...], title: str) -> None:
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    if not groups:
        return
    print(f"\n## {title}")
    print(" | ".join([*keys, "usable", "test_agree", "95% CI", "test_kl", "best of 3 (by val)", "% distill ref",
                      "ood_agree", "err_agree", "copied units", "tool calls", "output tokens (mean per run)", "cost $ (total over runs)"]))
    def order(g):
        rank = {**{m: i for i, m in enumerate(MODEL_ORDER)}, **{h: i for i, h in enumerate(HARNESSES)},
                **{a: i for i, a in enumerate(ARCHS)}}
        return tuple((rank.get(x, 99), str(x)) for x in g)

    for g in sorted(groups, key=order):
        rs = groups[g]
        v = [r for r in rs if r["usable"]]
        print(" | ".join([*map(str, g), f"{len(v)}/{len(rs)}",
                          _mean_std([r["test_agreement"] for r in v]), boot_ci(v),
                          _mean_std([r["test_kl"] for r in v]), best_of(v),
                          _mean_std([r["pct_of_distill_ref"] for r in v]),
                          _mean_std([r["ood_agreement"] for r in v]),
                          _mean_std([r["error_agreement"] for r in v]),
                          _mean_std([r["n_copied"] for r in v]),
                          _mean_std([r["n_tool_calls"] for r in rs]),
                          f"{np.mean([r['completion_tokens'] or 0 for r in rs]):.0f}",
                          f"{sum(r['cost_usd'] or 0 for r in rs):.2f}"]))


def exp1_all_inputs_table(rows: list[dict]) -> None:
    rs = [r for r in rows if r.get("_agree_all") is not None]
    if not rs:
        return
    groups = defaultdict(list)
    for r in rs:
        groups[(r["model"], r["arch"])].append(r)
    print("\n## Exp 1 on all 990 real inputs (edit-only agents see no data, so every input is unseen)")
    print("model | arch | n | agreement (mean ± std over runs) | 95% CI (runs and inputs)")
    rank = {m: i for i, m in enumerate(MODEL_ORDER)}
    for (m, a) in sorted(groups, key=lambda g: (list(ARCHS).index(g[1]), rank.get(g[0], 99))):
        g = groups[(m, a)]
        print(" | ".join([m, a, str(len(g)), _mean_std([r["all_agreement"] for r in g]), boot_ci(g, "_agree_all")]))


def paired_tables(rows: list[dict]) -> None:
    """Paired comparisons: models in capability order within a family, and harness tiers within a model."""
    present = [m for m in MODEL_ORDER if any(r["model"] == m for r in rows)]
    families = [[m for m in present if m.startswith("gpt")], [m for m in present if m.startswith("claude")]]
    comps = []
    for arch in ARCHS:
        for fam in families:
            for lo, hi in zip(fam, fam[1:]):
                comps.append((f"{arch}: {hi} - {lo}", {"model": hi, "arch": arch, "harness": "edit_only"},
                              {"model": lo, "arch": arch, "harness": "edit_only"}))
    paired_table(rows, comps, "_agree_all", "Exp 1 paired differences between adjacent models (all 990 inputs)")
    comps = []
    for fam in families:
        for m in fam:
            for h in HARNESSES[1:]:
                comps.append((f"{m}: {h} - edit_only", {"model": m, "arch": "h16", "harness": h},
                              {"model": m, "arch": "h16", "harness": "edit_only"}))
    for h in HARNESSES:
        for fam in families:
            for lo, hi in zip(fam, fam[1:]):
                comps.append((f"{h}: {hi} - {lo}", {"model": hi, "arch": "h16", "harness": h},
                              {"model": lo, "arch": "h16", "harness": h}))
    paired_table(rows, comps, "_agree", "Exp 2 paired differences (h16 test set)")


def decomposition_table(rows: list[dict]) -> None:
    rs = [r for r in rows if r.get("dec_full") is not None]
    if not rs:
        return
    print("\n## Edit-only decomposition (test agreement; runs that kept 8 copied teacher units)")
    print("kept units, teacher output layer -> + model's b2 / + model's W2 -> full student")
    print("model | arch | n | kept units | + b2 | + W2 | full")
    groups = defaultdict(list)
    for r in rs:
        groups[(r["model"], r["arch"])].append(r)
    rank = {m: i for i, m in enumerate(MODEL_ORDER)}
    for (m, a) in sorted(groups, key=lambda g: (list(ARCHS).index(g[1]), rank.get(g[0], 99))):
        g = groups[(m, a)]
        print(" | ".join([m, a, str(len(g))] + [f"{np.mean([r[k] for r in g]):.3f}"
                                                for k in ["dec_kept", "dec_kept_bias", "dec_kept_w2", "dec_full"]]))


def baselines_table() -> None:
    print("\n## Baselines and non-LLM references (test agreement with teacher)")
    print("All references start from the rounded teacher the LLM sees (weightedit/references.py).")
    print(" | ".join(["arch", "teacher params", "student params", "teacher acc", "rounded teacher", "magnitude pruning",
                      *REF_LABELS.values(), "distill ref (3000 steps, fresh init)"]))
    for arch in ARCHS:
        try:
            t = load_teacher(arch)
        except FileNotFoundError:
            continue
        b, refs = t.baselines, load_refs(arch)
        cell = lambda k: f"{refs[k]['test_agreement']:.3f}" if k in refs else "—"
        print(" | ".join([arch, str(t.meta["n_params"]), str(t.meta["student_n_params"]), f"{t.meta['test_accuracy']:.3f}",
                          cell("rounded_teacher"), f"{b['magnitude_pruning']['test_agreement']:.3f}",
                          *[cell(k) for k in REF_LABELS], f"{b['distillation_ceiling']['test_agreement_mean']:.3f}"]))


def plot_exp1(rows: list[dict], fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    widths = {"h8": 8, "h16": 16, "h32": 32, "h64": 64}
    rs = [r for r in rows if r["harness"] == "edit_only" and r["arch"] in widths]
    if not rs:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4))
    models = [m for m in MODEL_ORDER if any(r["model"] == m for r in rs)] or sorted({r["model"] for r in rs})
    for m in models:
        xs, ys, es = [], [], []
        for a, w in widths.items():
            v = [r["pct_of_distill_ref"] for r in rs if r["model"] == m and r["arch"] == a and r["usable"]]
            if v:
                xs.append(w); ys.append(100 * np.mean(v)); es.append(100 * np.std(v))
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=m)
    px, py = [], []
    for a, w in widths.items():
        try:
            b = load_teacher(a).baselines
        except FileNotFoundError:
            continue
        px.append(w)
        py.append(100 * b["magnitude_pruning"]["test_agreement"] / b["distillation_ceiling"]["test_agreement_mean"])
    ax.plot(px, py, "k--", label="magnitude pruning")
    rx, ry = [], []
    for a, w in widths.items():
        refs = load_refs(a)
        if "prune_refit_gauss" in refs:
            rx.append(w)
            ry.append(100 * refs["prune_refit_gauss"]["test_agreement"]
                      / load_teacher(a).baselines["distillation_ceiling"]["test_agreement_mean"])
    if rx:
        ax.plot(rx, ry, "k:", label="prune + LS refit, N(0,1) (script)")
    ax.axhline(100, color="gray", lw=0.8, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(widths.values()), [str(w) for w in widths.values()])
    ax.set_xlabel("teacher hidden width")
    ax.set_ylabel("test agreement (% of 3000-step distillation)")
    ax.set_title("Exp 1: compression vs teacher width (edit tools only)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(fig_dir / "exp1_width.png", dpi=200)


def plot_exp2(rows: list[dict], fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rs = [r for r in rows if r["arch"] == "h16"]
    if not any(r["harness"] != "edit_only" for r in rs):
        return
    models = [m for m in MODEL_ORDER if any(r["model"] == m for r in rs)] or sorted({r["model"] for r in rs})
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(models))
    w = 0.8 / len(HARNESSES)
    for i, h in enumerate(HARNESSES):
        ys, es = [], []
        for m in models:
            v = [r["pct_of_distill_ref"] for r in rs if r["model"] == m and r["harness"] == h and r["usable"]]
            ys.append(100 * np.mean(v) if v else 0); es.append(100 * np.std(v) if v else 0)
        ax.bar(x + (i - (len(HARNESSES) - 1) / 2) * w, ys, w, yerr=es, capsize=3, label=h)
    ax.set_xticks(x, models, fontsize=8)
    ax.axhline(100, color="gray", lw=0.8, ls=":")
    refs, ref = load_refs("h16"), load_teacher("h16").baselines["distillation_ceiling"]["test_agreement_mean"]
    for k, ls in [("prune_refit_gauss", "--"), ("distill_from_pruned", "-.")]:
        if k in refs:
            ax.axhline(100 * refs[k]["test_agreement"] / ref, color="k", lw=0.8, ls=ls, label=REF_LABELS[k])
    ax.set_ylabel("test agreement (% of 3000-step distillation)")
    ax.set_title("Exp 2: harness tier vs model (16-unit teacher)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(fig_dir / "exp2_harness.png", dpi=200)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dir", help="results folder to analyze (default: results)")
    args = ap.parse_args()
    res = ROOT / (args.dir or ("results_dryrun" if args.dry_run else "results"))
    rows = load_rows(res)
    print(f"{len(rows)} runs")

    res.mkdir(exist_ok=True)
    with open(res / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    baselines_table()
    table([r for r in rows if r["harness"] == "edit_only"], ("model", "arch"),
          "Exp 1: model x teacher width (edit tools only)")
    table([r for r in rows if r["arch"] == "h16"], ("model", "harness"), "Exp 2: model x harness tier (h16)")
    exp1_all_inputs_table([r for r in rows if r["harness"] == "edit_only"])
    paired_tables(rows)
    decomposition_table(rows)

    fails = [r for r in rows if not r["usable"]]
    if fails:
        print("\n## Excluded runs (invalid student, API error, or context overflow)")
        for r in fails:
            why = r["failure"] or ("context overflow" if r["context_overflow"] else r["end_reason"])
            print(f"{r['model']} {r['arch']} {r['harness']} s{r['seed']}: {str(why)[:150]}")

    fig_dir = res / "figures"
    fig_dir.mkdir(exist_ok=True)
    plot_exp1(rows, fig_dir)
    plot_exp2(rows, fig_dir)
    print(f"\nwrote {res / 'summary.csv'} and figures in {fig_dir}")


if __name__ == "__main__":
    main()
