"""Non-LLM reference students: what simple fixed scripts achieve with the same inputs an agent gets.

Each reference starts from the ROUNDED teacher (what the LLM sees) and is scored against the exact teacher.
They answer "how much does the tool alone buy?": an agent in the scripts tier could write any of these in a
few lines of numpy.

  rounded_teacher      the rounded teacher itself (full width): the fidelity lost to rounding alone
  merge                data-free neuron merging (Srinivas & Babu 2015): repeatedly remove the unit j whose
                       incoming weights are closest to some other unit i (saliency ||a_j||^2 ||w_i - w_j||^2, a_j =
                       outgoing weights) and add a_j to unit i's outgoing weights. No data, no optimization.
  prune_bias           magnitude pruning + output-bias correction for the dropped units' mean activation
                       on N(0,1) inputs (the strategy the edit-only agents converge on)
  prune_refit_gauss    magnitude pruning + least-squares refit of W2, b2 to the teacher's logits on N(0,1)
  prune_refit_data     the same, refit on the training inputs
  greedy_refit_gauss   greedy forward selection of units, each step refitting W2, b2 by least squares on N(0,1)
  greedy_refit_data    the same on the training inputs
  distill_from_pruned  prune_refit_data, then the standard 3000-step distillation (same settings as the
                       distillation reference, 3 seeds)

Usage: python -m weightedit.references [--archs h8,h16,h32,h64]
Writes artifacts/teachers/<arch>/references.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .baselines import DISTILL_BATCH, DISTILL_LR, DISTILL_SEEDS, DISTILL_STEPS
from .metrics import evaluate
from .mlp import forward, softmax, train
from .teachers import ARCHS, TEACHER_DIR, get_data, load_teacher

N_GAUSS = 20000
GAUSS_SEED = 123


def relu_hidden(t: dict, X: np.ndarray) -> np.ndarray:
    return np.maximum(X @ t["W1"] + t["b1"], 0)


def magnitude_keep(t: dict) -> np.ndarray:
    h = t["W1"].shape[1]
    score = np.linalg.norm(t["W1"], axis=0) * np.linalg.norm(t["W2"], axis=1)
    return np.sort(np.argsort(-score)[: h // 2])


def keep_units(t: dict, keep, W2=None, b2=None) -> dict:
    keep = np.asarray(keep)
    return {"W1": t["W1"][:, keep].copy(), "b1": t["b1"][keep].copy(),
            "W2": t["W2"][keep].copy() if W2 is None else W2, "b2": t["b2"].copy() if b2 is None else b2}


def bias_fix(t: dict, keep, X: np.ndarray) -> dict:
    """Keep units; add the dropped units' mean contribution on X to the output bias."""
    drop = np.setdiff1d(np.arange(t["W1"].shape[1]), keep)
    H = relu_hidden(t, X)
    return keep_units(t, keep, b2=t["b2"] + H[:, drop].mean(0) @ t["W2"][drop])


def merge_units(t: dict) -> dict:
    """Srinivas & Babu (2015) data-free parameter pruning by merging similar hidden units."""
    W = np.vstack([t["W1"], t["b1"][None, :]]).T  # (h, in+1): incoming weights + bias per unit
    A = t["W2"].copy()                             # (h, out): outgoing weights per unit
    alive = list(range(W.shape[0]))
    while len(alive) > W.shape[0] // 2:
        best = None
        for j in alive:
            for i in alive:
                if i != j:
                    sal = float((A[j] ** 2).sum() * ((W[i] - W[j]) ** 2).sum())
                    if best is None or sal < best[0]:
                        best = (sal, i, j)
        _, i, j = best
        A[i] += A[j]
        alive.remove(j)
    keep = np.array(sorted(alive))
    return keep_units(t, keep, W2=A[keep])


def refit(t: dict, keep, X: np.ndarray, target_logits: np.ndarray) -> tuple[dict, float]:
    """Keep units; least-squares refit of W2, b2 to the teacher's logits on X. Returns (student, mse)."""
    H = relu_hidden(t, X)[:, keep]
    A = np.hstack([H, np.ones((len(X), 1))])
    sol, *_ = np.linalg.lstsq(A, target_logits, rcond=None)
    mse = float(((A @ sol - target_logits) ** 2).mean())
    return keep_units(t, keep, W2=sol[:-1], b2=sol[-1]), mse


def greedy_refit(t: dict, X: np.ndarray, target_logits: np.ndarray) -> dict:
    h = t["W1"].shape[1]
    keep: list[int] = []
    for _ in range(h // 2):
        best = min((u for u in range(h) if u not in keep),
                   key=lambda u: refit(t, sorted(keep + [u]), X, target_logits)[1])
        keep.append(best)
    return refit(t, sorted(keep), X, target_logits)[0]


def references(arch: str) -> dict:
    teacher = load_teacher(arch)
    exact, t = teacher.params, teacher.rounded
    data = get_data()
    Xg = np.random.default_rng(GAUSS_SEED).normal(0.0, 1.0, size=(N_GAUSS, data.X_train.shape[1]))
    keep = magnitude_keep(t)
    # The scripts don't know the exact teacher either: targets are the rounded teacher's logits.
    out = {
        "rounded_teacher": evaluate(t, exact, data),
        "merge": evaluate(merge_units(t), exact, data),
        "prune_bias": evaluate(bias_fix(t, keep, Xg), exact, data),
        "prune_refit_gauss": evaluate(refit(t, keep, Xg, forward(t, Xg))[0], exact, data),
        "prune_refit_data": evaluate(refit(t, keep, data.X_train, forward(t, data.X_train))[0], exact, data),
        "greedy_refit_gauss": evaluate(greedy_refit(t, Xg, forward(t, Xg)), exact, data),
        "greedy_refit_data": evaluate(greedy_refit(t, data.X_train, forward(t, data.X_train)), exact, data),
    }
    init = refit(t, keep, data.X_train, forward(t, data.X_train))[0]
    T = softmax(forward(t, data.X_train))
    runs = []
    for seed in DISTILL_SEEDS:
        rng = np.random.default_rng(2000 + seed)
        p, _ = train(init, data.X_train, T, DISTILL_STEPS, rng, lr=DISTILL_LR, batch_size=DISTILL_BATCH)
        runs.append(evaluate(p, exact, data))
    out["distill_from_pruned"] = {k: float(np.mean([r[k] for r in runs])) for k in
                                  ["test_agreement", "test_kl", "ood_agreement", "ood_kl", "test_accuracy"]}
    out["distill_from_pruned"]["test_agreement_std"] = float(np.std([r["test_agreement"] for r in runs]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", default=",".join(ARCHS))
    args = ap.parse_args()
    for arch in args.archs.split(","):
        refs = references(arch)
        (TEACHER_DIR / arch / "references.json").write_text(json.dumps(refs, indent=2))
        print(arch, " ".join(f"{k}={v['test_agreement']:.3f}" for k, v in refs.items()))


if __name__ == "__main__":
    main()
