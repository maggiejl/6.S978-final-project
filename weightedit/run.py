"""Run an experiment. Each episode is saved to results/runs/<run_id>.json and skipped if it already exists,
so experiments resume after interruption and share runs with identical settings (exp2's edit_only runs are
exp1's h16 runs).

Examples:
  python -m weightedit.run exp1                    # model capability x teacher width, edit tools only
  python -m weightedit.run exp2                    # model capability x harness tier, h16 teacher
  python -m weightedit.run exp2 --models gpt-4.1   # a subset of models
  python -m weightedit.run exp1 --list             # show planned runs, don't call any API
  python -m weightedit.run exp2 --dry-run          # whole pipeline with the offline mock model
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from .harness import run_episode
from .llm import make_client
from .models import MODEL_ORDER, MODELS

ROOT = Path(__file__).resolve().parent.parent
SEEDS = range(3)


@dataclass(frozen=True)
class RunSpec:
    model: str
    arch: str
    harness: str
    seed: int

    @property
    def run_id(self) -> str:
        return f"{self.model}__{self.arch}__{self.harness}__s{self.seed}"


def plan(exp: str, models: list[str]) -> list[RunSpec]:
    if exp == "exp1":  # model capability x teacher width, weight-editing tools only
        return [RunSpec(m, a, "edit_only", s) for m in models for a in ["h8", "h16", "h32", "h64"] for s in SEEDS]
    if exp == "exp2":  # model capability x harness tier, 16-unit teacher
        return [RunSpec(m, "h16", h, s) for m in models for h in ["edit_only", "scripts", "scripts_data", "everything"] for s in SEEDS]
    if exp == "exp3":  # computation without training: scripts tier, told not to optimize the student's weights
        return [RunSpec(m, "h16", "scripts_notrain", s) for m in models for s in SEEDS]
    raise ValueError(f"unknown experiment {exp}")


def load_dotenv() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp", choices=["exp1", "exp2", "exp3"])
    ap.add_argument("--models", help="comma-separated short names from weightedit/models.py (default: all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="run at most this many new episodes")
    ap.add_argument("--list", action="store_true", help="print planned runs and exit")
    ap.add_argument("--dry-run", action="store_true", help="use the offline mock model; writes to results_dryrun/")
    ap.add_argument("--sandbox", choices=["docker", "local"], default=None,
                    help="where tool-tier code runs (default: docker; local is only allowed with --dry-run)")
    ap.add_argument("--rerun-failed", action="store_true", help="redo saved runs that ended in an API error")
    args = ap.parse_args()

    load_dotenv()
    if args.dry_run:
        models = ["mock"]
        out_root = ROOT / "results_dryrun"
        sandbox = args.sandbox or "local"
    else:
        models = args.models.split(",") if args.models else MODEL_ORDER
        out_root = ROOT / "results"
        sandbox = args.sandbox or "docker"
        if sandbox == "local":
            ap.error("--sandbox local runs model-written code directly on this machine; only allowed with --dry-run")
        bad = [m for m in models if m not in MODELS or MODELS[m]["id"] == "TODO"]
        if bad and not args.list:
            ap.error(f"set an OpenRouter id in weightedit/models.py for: {bad}")
    out_dir = out_root / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = plan(args.exp, models)
    todo = []
    for s in specs:
        path = out_dir / f"{s.run_id}.json"
        if path.exists():
            if not args.rerun_failed:
                continue
            rec = json.loads(path.read_text())
            # also redo runs from before transforms=[] whose requests exceeded the context window
            # (OpenRouter silently compressed them, so the model never saw the whole conversation)
            ctx = MODELS.get(rec["model"], {}).get("context", 10**9)
            overflow = not (rec.get("compression_off") or str(rec.get("end_reason")).startswith("context_exhausted")) and any((st["usage"].get("prompt_tokens") or 0) + (st["usage"].get("completion_tokens") or 0)
                           > ctx for st in rec.get("steps", []))
            if not (str(rec.get("end_reason") or "").startswith("api_error") or overflow):
                continue
        todo.append(s)
    n_saved = len(specs) - len(todo)
    if args.limit:
        todo = todo[: args.limit]
    print(f"{args.exp}: {len(specs)} runs planned, {n_saved} already saved, {len(todo)} to run")
    if args.list:
        for s in todo:
            print("  ", s.run_id)
        return

    def work(spec: RunSpec):
        rec = run_episode(make_client(spec.model), spec.model, spec.arch, spec.harness, spec.seed,
                          workspace=out_root / "workspaces" / spec.run_id, sandbox_backend=sandbox)
        (out_dir / f"{spec.run_id}.json").write_text(json.dumps(rec, indent=1))
        return rec

    total_cost = 0.0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, s): s for s in todo}
        for fut in as_completed(futures):
            spec = futures[fut]
            try:
                rec = fut.result()
            except Exception:
                print(f"[crash] {spec.run_id}\n{traceback.format_exc()}")
                continue
            total_cost += rec["cost_usd"]
            f = rec["final"]
            summary = (f"test_agree={f['test_agreement']:.3f} ({100 * f['pct_of_distill_ceiling']:.0f}% of distill) "
                       f"copied={f['unit_origins']['n_copied']}/{f['unit_origins']['n_units']}"
                       if f["valid"] else f"INVALID: {f['reason'][:120]}")
            print(f"[done] {spec.run_id}: {summary} tool_calls={rec['n_tool_calls']} end={rec['end_reason']} "
                  f"cost=${rec['cost_usd']:.4f}")
    print(f"total cost this invocation: ${total_cost:.4f}")


if __name__ == "__main__":
    main()
