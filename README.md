# Can LLMs compress a network by reasoning about its weights?

6.S978 final project. An LLM is given a trained teacher MLP's weights and must edit the weights of a student
with **half the hidden units**, stored on disk, so that it makes the same predictions. We compare against magnitude pruning and
standard distillation, and vary model capability, teacher size, and how much the harness lets the model do.

## Setup

```bash
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env                              # then paste your OpenRouter key into .env
docker build -t weightedit-sandbox sandbox/       # needed for the scripts and everything tiers
```

Teachers and baselines are already in `artifacts/teachers/` (regenerate with `python -m weightedit.prepare`, ~10 s).

## Running

```bash
.venv/bin/python -m weightedit.run exp1 --list        # print planned runs, no API calls
.venv/bin/python -m weightedit.run exp2 --dry-run     # whole pipeline with an offline mock model
.venv/bin/python -m weightedit.run exp1
.venv/bin/python -m weightedit.run exp2
.venv/bin/python -m weightedit.analyze                # summary.csv, tables, figures in results/
```

Each episode is saved to `results/runs/<model>__<arch>__<harness>__s<seed>.json`: the full conversation, each
step's response, reasoning if returned, every tool call with its output, token usage, cost, and metrics. The
agent's working folder (including every script it ran, under `_scripts/`) is kept in
`results/workspaces/<run_id>/`. Saved runs are skipped, so experiments resume after interruption, and exp2's
`edit_only` runs are the same files as exp1's h16 runs. `--rerun-failed` retries runs that ended in an API
error; `--limit N` caps new episodes; `--workers` sets concurrency (default 4).

**Models:** OpenRouter ids are in `weightedit/models.py`. GPT-3.5 uses `openai/gpt-3.5-turbo-16k` because
plain `gpt-3.5-turbo` is no longer listed. GPT-4 has an 8k context, so the larger teachers and long tool loops
may fail for it. The episode then ends and `student.json` is scored as it was (`end_reason` records the API
error); these are not retried automatically.

## Experiments

| | models | teacher | harness | seeds | runs per model |
|---|---|---|---|---|---|
| exp1 | GPT-3.5, GPT-4, GPT-4.1, GPT-5.6 Sol, GPT-6.2 Astra | h8, h16, h32, h64 | edit only | 3 | 12 |
| exp2 | same | h16 | edit only / scripts / everything | 3 | 9 (6 new) |

### How the model works on the student

The student is a file on disk, `/work/student.json`, that starts with **every weight at 0**. In every tier the
model changes it through tools and calls `submit` when done; the file is then scored as it is on disk. The
weight-editing tools are available in every tier:

- `read_weights(network, name)`: shows a tensor of the teacher or the current student.
- `set_weights(name, values, row?, col?, index?)`: overwrites a whole student tensor, one row or column of a
  matrix, or one entry. Invalid edits (wrong shape, out-of-range index, non-finite values) return an error
  and change nothing.
- `submit()`: ends the episode.

### Harness tiers (exp2)

| tier | extra tools | what the model can do |
|---|---|---|
| `edit_only` | none | Edit weights only. No code, no data. (This is also exp1's setting.) |
| `scripts` | `run_python` | Run Python scripts (numpy only) in a sandbox with **no internet and no training data**. Scripts can also write `student.json` directly. |
| `everything` | `bash` | Any shell command in a sandbox **with internet** (can `pip install torch`), plus the training and validation data (`X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy`). Any method is allowed, including training. |

The budget is 30 tool calls per episode. If the model runs out or stops without submitting, `student.json` is
scored as it is, so a model that never edits anything is scored as the all-zero student (flagged as
`all_zero` in the results). Test inputs are never in the workspace. The teacher weights are also in the prompt
for every tier, so the tiers differ only in tools and data.

**Sandbox:** each episode gets its own Docker container (`sandbox/Dockerfile`: Python 3.12 + numpy, 4 GB RAM,
2 CPUs), with the workspace mounted at `/work`. `scripts` runs with `--network none`. Each tool call times out
after 120 s (`scripts`) or 900 s (`everything`). `--sandbox local` runs commands directly on your machine and is
only allowed with `--dry-run`.

## Claude models via headless Claude Code

`weightedit/run_claude.py` runs the same experiments with Claude models through `claude -p` on a Claude
subscription (no API bill). Results go to `results_claude/` with the same record format.

```bash
.venv/bin/python -m weightedit.run_claude exp2 --models claude-haiku-5.5
.venv/bin/python -m weightedit.run_claude exp2 --models claude-haiku-5.5 --harnesses scripts --limit 1
.venv/bin/python -m weightedit.analyze --dir results_claude
```

Models: `claude-haiku-5.5`, `claude-sonnet-5.5`, `claude-opus-5.5`, `claude-fable-5.2`. The CLI is found on
`PATH`, in the Claude desktop app bundle, or via `CLAUDE_BIN`.

How it is kept comparable to the OpenRouter harness:
- Claude Code only runs the loop. All its built-in tools are off (`--tools ""`), and the only tools are the
  tier's tools from `weightedit/mcp_server.py` (an MCP server wrapping the same `read_weights`,
  `set_weights`, `run_python`, `bash`, `submit` code and Docker sandbox). The server enforces the 30-call
  budget and logs every call to `_tool_log.jsonl` in the run's workspace.
- Our system prompt replaces Claude Code's (`--system-prompt`); user/project settings are not loaded
  (`--setting-sources ""`, `--strict-mcp-config`); each run starts in an empty temporary directory.
- Claude Code still adds a little context of its own, e.g. a scratchpad path; this gives no extra abilities
  since its only tools are ours.
- `cost_usd` is the API-equivalent cost Claude Code reports; nothing is billed. There is no seed or
  temperature control, so repeated runs are plain repeats.

## Design details

- **Data**: OpenML `vowel` (990 examples). 12 inputs (speaker code, sex, 10 acoustic features), standardized with
  training statistics; 11 classes. Random 60/20/20 train/val/test split (seed 0). OOD inputs: 1000 samples from
  N(0, 2²) in standardized space.
- **Teachers**: one-hidden-layer ReLU MLPs of width 8/16/32/64, Adam, 6000 steps. The h16 teacher has 395
  parameters, its student 203.
- **What the LLM sees**: teacher weights rounded to 3 significant figures, the student architecture and
  tensor shapes, and the tool descriptions. It is not told what task the teacher solves. Temperature is left at the provider
  default; the run seed is passed to the API.
- **Baselines**: magnitude pruning keeps the hidden units with the largest ‖incoming‖·‖outgoing‖. Distillation
  trains a fresh half-width student on the teacher's soft labels over the training inputs (Adam, batch 64,
  0–3000 steps, 3 seeds); its value at 3000 steps is the **distillation reference** (not a ceiling: longer or
  better-initialized training beats it).
- **Non-LLM references** (`python -m weightedit.references`, ~15 s, writes `references.json` per teacher): fixed
  scripts that start from the same rounded teacher the LLM sees, showing what the tools alone buy. Data-free neuron
  merging (Srinivas & Babu 2015: fold each removed unit's outgoing weights into its most similar kept unit); pruning + bias
  fix; pruning (magnitude or greedy) + least-squares refit of the output layer to the teacher's logits on N(0,1)
  inputs (data-free, what the `scripts` tier could write) or on the training inputs (what `everything` could
  write); and distillation started from the pruned + refit student instead of a fresh init.
- **Metrics** (all against the full-precision teacher): test and OOD agreement and KL(teacher‖student), test
  accuracy, error agreement (on test inputs the teacher gets wrong, how often the student makes the same
  prediction), % of the distillation reference, equivalent distillation steps (interpolated on the mean
  distillation curve; empty if the student beats the reference), and whether each student hidden unit is copied
  from a teacher unit (cosine ≥ 0.99 of incoming weights + bias; scale-invariant, since a ReLU unit can be
  rescaled without changing the function; `n_copied_exact` also requires norms within 5%).
- **Reporting** (`analyze`): mean ± std over seeds, a 95% bootstrap CI that resamples seeds and test examples
  jointly (the test set is only 198 points, so agreement moves in 0.5% steps; KL is reported alongside), best of
  3 seeds picked by validation agreement, output tokens and API-equivalent cost per cell. Edit-only runs that
  keep 8 copied teacher units get a decomposition: the kept units with the teacher's output layer, then + the
  model's output bias or + its output weights (both orders), then the full student.
  Edit-only runs are also scored on all 990 real inputs (those agents see no data, so every input is unseen).
  Paired tables give the difference between two conditions with a 95% bootstrap CI that resamples the same
  examples for both (most example noise cancels): adjacent models in each family, and each harness vs edit-only.
- **Context window:** GPT requests are sent with `transforms: []`, so OpenRouter returns an error instead of
  silently compressing an over-long conversation. That error ends the episode as `context_exhausted` and the
  student on disk is scored, like running out of tool calls. `run --rerun-failed` redoes API errors and older
  runs that overflowed.

## Baselines and references (test agreement with the teacher)

| teacher | params | student params | teacher test acc | rounded teacher | magnitude pruning | neuron merging | prune + bias fix | prune + LS refit, N(0,1) | prune + LS refit, train data | greedy + LS refit, N(0,1) | greedy + LS refit, train data | distill from pruned | distill ref (3000 steps) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h8 | 203 | 107 | 0.803 | 0.995 | 0.237 | 0.222 | 0.354 | 0.389 | 0.515 | 0.520 | 0.515 | 0.746 | 0.700 |
| h16 | 395 | 203 | 0.934 | 1.000 | 0.414 | 0.389 | 0.444 | 0.646 | 0.778 | 0.636 | 0.813 | 0.867 | 0.800 |
| h32 | 779 | 395 | 0.934 | 1.000 | 0.525 | 0.631 | 0.545 | 0.778 | 0.874 | 0.813 | 0.843 | 0.943 | 0.919 |
| h64 | 1547 | 779 | 0.929 | 1.000 | 0.662 | 0.763 | 0.722 | 0.939 | 0.960 | 0.929 | 0.960 | 0.978 | 0.929 |

Rounding the teacher to 3 significant figures changes a few predictions (h16: 0 on test, 4 of 1000 OOD inputs);
the exact counts per split are in each teacher's `meta.json` under `rounding_check`.

## Layout

```
data/vowel.arff            OpenML vowel dataset
artifacts/teachers/<arch>/ teacher.json, meta.json, baselines.json, references.json
sandbox/Dockerfile         container for the tool tiers
weightedit/
  data.py        loading, splits, OOD inputs
  mlp.py         numpy MLP, Adam training, rounding/formatting
  teachers.py    architectures and teacher training
  baselines.py   magnitude pruning, distillation curve
  references.py  non-LLM scripted references (neuron merging, prune/greedy + LS refit, distill from pruned)
  metrics.py     fidelity, error agreement, equivalent steps, unit origins
  prompts.py     prompts and tool definitions per tier, student-file validation
  llm.py         OpenRouter client with tool calling (stdlib only) and mock client
  weight_tools.py read_weights / set_weights
  sandbox.py     Docker (or local, dry-run only) code execution
  models.py      model short names -> OpenRouter ids
  harness.py     the tool loop shared by all tiers
  prepare.py     train teachers + compute baselines (retrains teachers; references.py does not)
  run.py         experiment runner
  analyze.py     tables, CSV, figures
```
