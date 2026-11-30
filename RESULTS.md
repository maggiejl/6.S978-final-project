# Preliminary results

These are preliminary results. Every setting has 3 runs (seeds 0–2), and numbers are mean ± std across those runs. The full tables are in the summary files below. They are regenerated from the saved runs by `weightedit.analyze`.

**Task:** given a teacher MLP's weights, write a student with half the hidden units that makes the same predictions. The data is the OpenML vowel task (12 features, 11 classes), and no training data is given. The main metric is **test agreement**: how often the student's predicted class matches the teacher's on held-out inputs.

## Where things are

| Path | What it holds |
|---|---|
| [`results/exp1_summary.txt`](results/exp1_summary.txt) | **Exp 1** (GPT models via OpenRouter): model × teacher width (8/16/32/64 hidden units), edit tools only |
| [`results_claude/exp2_summary.txt`](results_claude/exp2_summary.txt) | **Exp 2** (Claude models via headless Claude Code): model × harness tier, 16-unit teacher |
| `results*/summary.csv` | One row per run with every metric |
| `results*/figures/` | Plots made by `analyze.py` |
| `results*/runs/<model>__<arch>__<harness>__s<seed>.json` | Full record of each run: prompt, every tool call (including all code the agent ran), final student, scores |
| `results*/*_log.txt` | Console logs from the runs, including runs that failed and were retried |
| [`results_claude/runs_default_effort/`](results_claude/runs_default_effort/summary.txt) | Earlier Haiku pass at the CLI's default effort, before effort was fixed to `high` for all Claude models. Kept for reference; not part of the main tables. |

Per-run workspace folders (`results*/workspaces/`) are not committed. They are scratch space, and the run JSONs already contain every tool call.

To regenerate the tables and figures:

```bash
.venv/bin/python -m weightedit.analyze
.venv/bin/python -m weightedit.analyze --dir results_claude
```

## Baselines (test agreement with the teacher)

| Teacher width | Teacher params | Student params | Teacher acc | Magnitude pruning | Distillation @ 3000 steps |
|---|---|---|---|---|---|
| 8 | 203 | 107 | 0.803 | 0.237 | 0.700 |
| 16 | 395 | 203 | 0.934 | 0.414 | 0.800 |
| 32 | 779 | 395 | 0.934 | 0.525 | 0.919 |
| 64 | 1547 | 779 | 0.929 | 0.662 | 0.929 |

## Exp 1: model capability × teacher width (edit tools only)

Test agreement. "—" means no usable run: the model ran out of context, or the API rate-limited it.

| Model | Width 8 | Width 16 | Width 32 | Width 64 |
|---|---|---|---|---|
| GPT-3.5 | 0.204 ± 0.144 | 0.192 ± 0.046 | 0.369 (2/3 usable) | — |
| GPT-4 | 0.118 ± 0.086 | 0.155 ± 0.049 | 0.369 (1/3 usable) | — |
| GPT-4.1 | 0.217 ± 0.000 | 0.217 ± 0.007 | 0.369 ± 0.000 | 0.258 ± 0.232 |
| GPT-5.6 Sol | 0.508 ± 0.010 | 0.503 ± 0.044 | 0.535 ± 0.018 | 0.577 ± 0.110 |
| GPT-6.2 Astra | 0.463 ± 0.034 | 0.557 ± 0.027 | 0.574 ± 0.029 | 0.796 ± 0.023 |
| *Magnitude pruning* | *0.237* | *0.414* | *0.525* | *0.662* |

Claude models with edit tools only, 16-unit teacher: Haiku 5.5 0.429, Sonnet 5.5 0.490, Opus 5.5 0.480, Fable 5.2 0.625.

![Exp 1](results/figures/exp1_width.png)

## Exp 2: model capability × harness (16-unit teacher)

Harness tiers:
- **edit_only:** read and set weights only.
- **scripts:** adds numpy scripts, with no internet and no training data.
- **everything:** adds bash, internet, pip, and training data. Any method is allowed, including training.

| Model | edit_only | scripts | everything | Cost $ (edit / scripts / everything) |
|---|---|---|---|---|
| Haiku 5.5 | 0.429 ± 0.036 | 0.715 ± 0.005 | 0.795 ± 0.009 | 0.05 / 0.04 / 0.05 |
| Sonnet 5.5 | 0.490 ± 0.057 | 0.734 ± 0.016 | 0.828 ± 0.037 | 0.36 / 0.24 / 0.20 |
| Opus 5.5 | 0.480 ± 0.000 | 0.732 ± 0.025 | 0.884 ± 0.015 | 1.09 / 0.60 / 0.59 |
| Fable 5.2 | 0.625 ± 0.017 | 0.719 ± 0.026 | 0.825 ± 0.017 | 10.66 / 1.65 / 1.83 |

Cost for Claude runs is the API-equivalent price. The runs themselves went through a Claude subscription.

![Exp 2](results_claude/figures/exp2_harness.png)

## Early observations

- **Older GPT models score below magnitude pruning.** On the 16-unit teacher, GPT-3.5, GPT-4 and GPT-4.1 reach 0.15–0.22 against 0.414 for pruning. GPT-5.6 Sol, GPT-6.2 Astra, and all the Claude models beat pruning.
- **Models use different strategies.** GPT-5.6 Sol copies exactly half the teacher's units at every width. GPT-6.2 Astra copies none on the 16-unit teacher and scores highest. Every Claude model copies 8 of 16 units with edit tools only. See the `copied units` column.
- **Teacher width has two opposite effects.** Pruning and distillation both improve as width grows, so raw agreement rising with width doesn't mean a model handles bigger networks better. Measured as its position between pruning (0) and distillation (1), GPT-5.6 Sol scores 0.59 / 0.23 / 0.03 / −0.32 across widths 8 / 16 / 32 / 64, so it falls below pruning at 64 units. GPT-4 ran out of context on the 32- and 64-unit teachers.
- **The harness matters more than the model.** With scripts, all four Claude models land at 0.715–0.734, and the model gap disappears. Haiku with scripts beats Fable with edit tools only, at about 1/250 of the cost.
- **With scripts, the agents train the student themselves.** In the scripts tier no model copies teacher units. The scripts in the run JSONs show agents writing gradient descent on synthetic Gaussian inputs, which is data-free distillation. A keyword check (gradient-style updates plus random-normal inputs) flags all 12 scripts-tier runs. Only `claude-haiku-5.5__h16__scripts__s0.json` has been checked by hand so far.
- **The everything tier is an upper bound, not a finding.** It allows training on real data, so it reaches about 100% of the distillation ceiling. For all four models, its out-of-distribution agreement is lower than in the scripts tier. See the `ood_agree` column.

## Caveats

- With 3 runs per setting, some settings have zero spread (e.g. Opus edit_only, GPT-4.1 at widths 8 and 32), so the spread is not informative there.
- Exp 1 has Claude models only at width 16.
- The run JSONs and logs contain absolute local paths, and the GPT runs contain encrypted reasoning blobs returned by the API.
