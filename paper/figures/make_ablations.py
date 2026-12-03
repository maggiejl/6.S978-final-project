"""CPU-only ablations on the models' own edit-only students, plus longer data-distillation references.

(A) Recipe choice vs execution: for every edit-only student whose units are all copied from the teacher, refit its
    output layer exactly by least squares on its own kept units (Gaussian inputs, as in the reference) and compare
    with (i) the model's student and (ii) the same refit on magnitude-pruned units (the reference).
(B) GPT-6.2 Astra on the 64-unit teacher: remove the slope its always-on units add, replace that slope with the
    exact least-squares slope, and refit the output layer on its kept units with and without a linear term.
(C) Longer, multi-seed distillation on the training inputs (a stronger data reference than the 3000-step one).

Usage (from the repo root): .venv/bin/python paper/figures/make_ablations.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from weightedit.metrics import unit_origins  # noqa: E402
from weightedit.mlp import forward, init_mlp, softmax, train  # noqa: E402
from weightedit.prompts import parse_student_json  # noqa: E402
from weightedit.references import magnitude_keep, refit, relu_hidden  # noqa: E402
from weightedit.teachers import get_data, load_teacher  # noqa: E402

d = get_data()
G = np.random.default_rng(123).normal(size=(20000, 12))  # same Gaussian sample as the LS reference


def paired(A, B, n=2000):
    """Mean difference with a 95% paired bootstrap CI over runs and test examples."""
    A, B = np.stack(A), np.stack(B)
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        x = rng.integers(0, A.shape[1], A.shape[1])
        out.append(A[rng.integers(0, len(A), len(A))][:, x].mean() - B[rng.integers(0, len(B), len(B))][:, x].mean())
    lo, hi = np.percentile(out, [2.5, 97.5])
    return f"{A.mean() - B.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"


def student(res, model, arch, seed, sizes):
    p = Path(res) / "workspaces" / f"{model}__{arch}__edit_only__s{seed}" / "student.json"
    return {k: np.asarray(v, dtype=float) for k, v in parse_student_json(p.read_text(), sizes).items()}


# ---------------------------------------------------------------- (A) recipe choice vs execution
print("(A) model's student vs exact LS refit on its own kept units vs LS refit on magnitude-pruned units (test)")
MODELS = [("results_claude", m, a) for m in ["claude-haiku-5.5", "claude-sonnet-5.5", "claude-opus-5.5",
                                             "claude-fable-5.2"] for a in ["h8", "h16", "h32", "h64"]]
MODELS += [("results", "gpt-5.6-sol", a) for a in ["h8", "h16", "h32", "h64"]]
for res, model, arch in MODELS:
    t = load_teacher(arch)
    tr, sizes = t.rounded, t.meta["student_sizes"]
    yt = forward(t.params, d.X_test).argmax(1)
    vec = lambda s: forward(s, d.X_test).argmax(1) == yt  # noqa: E731
    ref = vec(refit(tr, magnitude_keep(tr), G, forward(tr, G))[0])
    own, mine = [], []
    for s in range(3):
        st = student(res, model, arch, s, sizes)
        uo = unit_origins(st, tr)
        if uo["n_copied"] != uo["n_units"]:
            continue
        keep = sorted(set(uo["copied_from"]))
        own.append(vec(refit(tr, keep, G, forward(tr, G))[0]))
        mine.append(vec(st))
    if not mine:
        continue
    print(f"  {model:18s} {arch:4s} n={len(mine)}  model {np.mean(mine):.3f}  LS on own units {np.mean(own):.3f}"
          f"  LS on magnitude units {ref.mean():.3f} | own-LS - model {paired(own, mine)}"
          f" | own-LS - magnitude-LS {paired(own, [ref])}")

# ---------------------------------------------------------------- (B) Astra's always-on units
print("(B) GPT-6.2 Astra, 64-unit teacher (test agreement)")
t = load_teacher("h64")
tr, sizes = t.rounded, t.meta["student_sizes"]
yt = forward(t.params, d.X_test).argmax(1)
X = d.X_test
cols = {k: [] for k in ["astra", "no_slope", "exact_slope", "ls_kept", "ls_kept_linear", "ls_mag_linear", "ls_mag"]}
for s in range(3):
    st = student("results", "gpt-6.2-astra", "h64", s, sizes)
    lin = ((G @ st["W1"] + st["b1"]) > 0).all(0)  # units active on every Gaussian input
    slope = st["W1"][:, lin] @ st["W2"][lin]
    full = forward(st, X)
    S = np.vstack([st["W1"][:, ~lin], st["b1"][~lin]]).T
    T = np.vstack([tr["W1"], tr["b1"]]).T
    kept = sorted(set(((S / np.linalg.norm(S, axis=1, keepdims=True))
                       @ (T / np.linalg.norm(T, axis=1, keepdims=True)).T).argmax(1)))
    drop = np.setdiff1d(np.arange(64), kept)
    target = relu_hidden(tr, G)[:, drop] @ tr["W2"][drop]
    opt, *_ = np.linalg.lstsq(np.hstack([G, np.ones((len(G), 1))]), target, rcond=None)
    agree = lambda logits: logits.argmax(1) == yt  # noqa: E731
    cols["astra"].append(agree(full))
    cols["no_slope"].append(agree(full - X @ slope))
    cols["exact_slope"].append(agree(full - X @ slope + X @ opt[:-1]))

    def ls(keep, linear):
        """Exact LS output layer on the kept units' activations (plus the raw inputs if linear), fit on G.
        With linear=True this is realizable with always-on units, since the 12x11 map has rank <= 11."""
        def feats(Z):
            parts = [relu_hidden(tr, Z)[:, keep]] + ([Z] if linear else []) + [np.ones((len(Z), 1))]
            return np.hstack(parts)
        sol, *_ = np.linalg.lstsq(feats(G), forward(tr, G), rcond=None)
        return agree(feats(X) @ sol)
    cols["ls_kept"].append(ls(kept, False))
    cols["ls_kept_linear"].append(ls(kept, True))
    mag21 = np.sort(np.argsort(-np.linalg.norm(tr["W1"], axis=0) * np.linalg.norm(tr["W2"], axis=1))[:len(kept)])
    cols["ls_mag_linear"].append(ls(mag21, True))
    print(f"  s{s}: {int(lin.sum())} always-on units, {len(kept)} kept units")
cols["ls_mag"] = [agree(forward(refit(tr, magnitude_keep(tr), G, forward(tr, G))[0], X))]
for k, v in cols.items():
    print(f"  {k:15s} {np.mean([x.mean() for x in v]):.3f}")
print("  Astra - no slope           ", paired(cols["astra"], cols["no_slope"]))
print("  exact slope - Astra        ", paired(cols["exact_slope"], cols["astra"]))
print("  LS kept+linear - Astra     ", paired(cols["ls_kept_linear"], cols["astra"]))
print("  LS kept+linear - LS kept   ", paired(cols["ls_kept_linear"], cols["ls_kept"]))
print("  LS kept+linear - LS 32 mag ", paired(cols["ls_kept_linear"], cols["ls_mag"]))
print("  LS mag21+linear - LS 32 mag", paired(cols["ls_mag_linear"], cols["ls_mag"]))
sol = [agree(forward(student("results", "gpt-5.6-sol", "h64", s, sizes), X)) for s in range(3)]
print("  Astra no slope - Sol       ", paired(cols["no_slope"], sol))

# ---------------------------------------------------------------- (B2) Fable's always-on units
print("(B2) Fable 5.2 runs with always-on units (test agreement)")
for arch, seeds in [("h32", [0, 1, 2]), ("h64", [1])]:
    t = load_teacher(arch)
    tr, sizes = t.rounded, t.meta["student_sizes"]
    yt = forward(t.params, d.X_test).argmax(1)
    X = d.X_test
    agree = lambda logits: logits.argmax(1) == yt  # noqa: E731
    fab, noslope, exact, lskl = [], [], [], []
    for s in seeds:
        st = student("results_claude", "claude-fable-5.2", arch, s, sizes)
        lin = ((G @ st["W1"] + st["b1"]) > 0).all(0)
        slope = st["W1"][:, lin] @ st["W2"][lin]
        full = forward(st, X)
        S = np.vstack([st["W1"][:, ~lin], st["b1"][~lin]]).T
        T = np.vstack([tr["W1"], tr["b1"]]).T
        kept = sorted(set(((S / np.linalg.norm(S, axis=1, keepdims=True))
                           @ (T / np.linalg.norm(T, axis=1, keepdims=True)).T).argmax(1)))
        drop = np.setdiff1d(np.arange(tr["W1"].shape[1]), kept)
        target = relu_hidden(tr, G)[:, drop] @ tr["W2"][drop]
        opt, *_ = np.linalg.lstsq(np.hstack([G, np.ones((len(G), 1))]), target, rcond=None)
        fab.append(agree(full))
        noslope.append(agree(full - X @ slope))
        exact.append(agree(full - X @ slope + X @ opt[:-1]))
        feats = lambda Z: np.hstack([relu_hidden(tr, Z)[:, kept], Z, np.ones((len(Z), 1))])  # noqa: E731
        sol_, *_ = np.linalg.lstsq(feats(G), forward(tr, G), rcond=None)
        lskl.append(agree(feats(X) @ sol_))
        print(f"  {arch} s{s}: {int(lin.sum())} always-on units, {len(kept)} kept units")
    ref = [agree(forward(refit(tr, magnitude_keep(tr), G, forward(tr, G))[0], X))]
    print(f"  {arch}: Fable {np.mean([x.mean() for x in fab]):.3f}  no slope {np.mean([x.mean() for x in noslope]):.3f}"
          f"  exact slope {np.mean([x.mean() for x in exact]):.3f}  LS kept+linear {np.mean([x.mean() for x in lskl]):.3f}"
          f"  LS on magnitude units {ref[0].mean():.3f}")
    print(f"  {arch} Fable - no slope        ", paired(fab, noslope))
    print(f"  {arch} exact slope - Fable     ", paired(exact, fab))
    print(f"  {arch} LS kept+linear - Fable  ", paired(lskl, fab))
    print(f"  {arch} LS kept+linear - LS mag ", paired(lskl, ref))

# ---------------------------------------------------------------- (C) longer data distillation, 16-unit teacher
print("(C) distillation on the training inputs, 16-unit teacher, lr 5e-3, 5 seeds (test agreement)")
t = load_teacher("h16")
tr, sizes = t.rounded, t.meta["student_sizes"]
yt = forward(t.params, d.X_test).argmax(1)
vec = lambda s: forward(s, d.X_test).argmax(1) == yt  # noqa: E731
Tt = softmax(forward(tr, d.X_train))
lsdata = refit(tr, magnitude_keep(tr), d.X_train, forward(tr, d.X_train))[0]
out = {}
for steps in [3000, 20000]:
    for name, mk in [("random", lambda s: init_mlp(sizes, np.random.default_rng(100 + s))), ("warm", lambda s: lsdata)]:
        sts = [train(mk(s), d.X_train, Tt, steps, np.random.default_rng(2000 + s), lr=5e-3, batch_size=64)[0]
               for s in range(5)]
        v = [vec(x) for x in sts]
        val = [float((forward(x, d.X_val).argmax(1) == forward(t.params, d.X_val).argmax(1)).mean()) for x in sts]
        out[(name, steps)] = v
        print(f"  {name:6s} {steps:5d} steps: mean {np.mean([x.mean() for x in v]):.3f}"
              f"  range {min(x.mean() for x in v):.3f}-{max(x.mean() for x in v):.3f}"
              f"  best-of-5 by val {v[int(np.argmax(val))].mean():.3f}")
print("  warm 20000 - random 20000", paired(out[("warm", 20000)], out[("random", 20000)]))
