"""Harness tiers. Every tier is a tool loop over a student stored on disk (workspace/student.json, all zeros
at the start); the tiers differ only in their tools (see prompts.HARNESS_TOOLS):

edit_only:  read_weights, set_weights, submit. No code, no data.
scripts:    + run_python (numpy, no internet, no training data), in a Docker sandbox.
scripts_notrain: scripts, with an instruction not to train the student (any direct computation allowed).
scripts_data: scripts + the training/validation data (isolates the effect of data from bash/internet).
everything: + bash (internet, pip install, training data, any method incl. training), in a Docker sandbox.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from .metrics import equivalent_steps, evaluate, unit_origins, val_agreement
from .mlp import n_params
from .models import MODELS
from .prompts import (HARNESS_TOOLS, MAX_TOOL_CALLS, SYSTEM, TOOLS, ParseError, initial_prompt, parse_student_json,
                      zero_student)
from .sandbox import Sandbox
from .teachers import get_data, load_teacher
from .weight_tools import read_weights, set_weights, write_student

HARNESSES = ["edit_only", "scripts", "scripts_notrain", "scripts_data", "everything"]
DATA_TIERS = ("scripts_data", "everything")  # tiers that get the training/validation data
TOOL_TIMEOUT = {"scripts": 120, "scripts_notrain": 120, "scripts_data": 120, "everything": 900}  # seconds per code tool call
MAX_LLM_CALLS = MAX_TOOL_CALLS + 10  # hard cap on model calls per episode
MAX_IDLE_TURNS = 3  # consecutive replies without a tool call before the episode ends


def score_student(student: dict, teacher) -> dict:
    data = get_data()
    m = evaluate(student, teacher.params, data)
    if not m["valid"]:
        return m
    base = teacher.baselines
    ceiling = base["distillation_ceiling"]["test_agreement_mean"]
    m["pct_of_distill_ceiling"] = m["test_agreement"] / ceiling
    m["prune_test_agreement"] = base["magnitude_pruning"]["test_agreement"]
    m["beats_pruning"] = m["test_agreement"] > base["magnitude_pruning"]["test_agreement"]
    m["equivalent_distill_steps"] = equivalent_steps(m["test_agreement"], base["distillation_curve"])
    m["val_agreement"] = val_agreement(student, teacher.params, data)
    m["unit_origins"] = unit_origins(student, teacher.params)
    m["n_params"] = n_params(student)
    m["all_zero"] = bool(all(not np.any(v) for v in student.values()))
    return m


def _usage_totals(usages: list[dict]) -> dict:
    return {
        "prompt_tokens": sum(u.get("prompt_tokens", 0) or 0 for u in usages),
        "completion_tokens": sum(u.get("completion_tokens", 0) or 0 for u in usages),
        "cost_usd": sum(u.get("cost", 0) or 0 for u in usages),
    }


def _setup_workspace(workspace: Path, teacher, s_sizes, harness: str) -> dict:
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    (workspace / "teacher.json").write_text(json.dumps({k: v.tolist() for k, v in teacher.rounded.items()}))
    write_student(workspace / "student.json", zero_student(s_sizes))
    shapes = {}
    if harness in DATA_TIERS:
        d = get_data()
        for name, arr in [("X_train", d.X_train), ("y_train", d.y_train), ("X_val", d.X_val), ("y_val", d.y_val)]:
            np.save(workspace / f"{name}.npy", arr)
            shapes[f"{name}.npy"] = arr.shape
    return shapes


def _load_student(workspace: Path, s_sizes) -> tuple[dict | None, str | None]:
    try:
        return parse_student_json((workspace / "student.json").read_text(), s_sizes), None
    except (ParseError, FileNotFoundError) as e:
        return None, str(e)


def run_episode(client, model: str, arch: str, harness: str, seed: int, workspace: Path,
                sandbox_backend: str = "docker") -> dict:
    cfg = MODELS[model]
    teacher = load_teacher(arch)
    s_sizes = teacher.meta["student_sizes"]
    data_shapes = _setup_workspace(workspace, teacher, s_sizes, harness)
    tool_names = HARNESS_TOOLS[harness]
    tools = [TOOLS[n] for n in tool_names]
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": initial_prompt(teacher.rounded, s_sizes, harness, data_shapes)}]
    steps, usages = [], []
    n_tool_calls, idle_turns, end_reason = 0, 0, None
    t0 = time.time()

    box = (Sandbox(workspace, network=(harness == "everything"), backend=sandbox_backend)
           if harness in TOOL_TIMEOUT else contextlib.nullcontext())
    with box:
        for _ in range(MAX_LLM_CALLS):
            try:
                resp = client.chat(cfg["id"], messages, cfg["max_tokens"], seed=seed, tools=tools,
                                   context={"teacher": teacher.params, "harness": harness})
            except Exception as e:
                msg = str(e).lower()
                # A request that no longer fits the model's context window is a limit of the model, like the
                # tool budget: end the episode and score the student on disk (not an infrastructure failure).
                if "http 400" in msg and ("context" in msg or "maximum" in msg and "token" in msg):
                    end_reason = f"context_exhausted: {e}"[:500]
                else:
                    end_reason = f"api_error: {e}"[:500]
                break
            usages.append(resp["usage"])
            messages.append(resp["message"])
            step = {k: resp[k] for k in ("content", "reasoning", "finish_reason", "usage", "provider", "model")}
            step["tool_calls"] = []
            steps.append(step)

            if not resp["tool_calls"]:
                idle_turns += 1
                if idle_turns >= MAX_IDLE_TURNS:
                    end_reason = "stopped_calling_tools"
                    break
                messages.append({"role": "user", "content":
                                 "Please continue using the tools. Call `submit` when student.json is ready."})
                continue
            idle_turns = 0

            submitted = False
            for call in resp["tool_calls"]:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                    if not isinstance(args, dict):
                        args = None
                except json.JSONDecodeError:
                    args = None
                n_tool_calls += 1
                c0 = time.time()
                if args is None:
                    out = "Error: tool arguments were not a valid JSON object."
                elif name not in tool_names:
                    out = f"Error: unknown tool {name!r}."
                elif name == "read_weights":
                    out = read_weights(workspace, teacher.rounded, s_sizes, args)
                elif name == "set_weights":
                    out = set_weights(workspace, s_sizes, args)
                elif name == "run_python":
                    out = box.python(str(args.get("code", "")), TOOL_TIMEOUT[harness])
                elif name == "bash":
                    out = box.bash(str(args.get("command", "")), TOOL_TIMEOUT[harness])
                else:  # submit
                    _, err = _load_student(workspace, s_sizes)
                    out = "Submitted." if err is None else f"Error: student.json is not a valid student ({err})."
                    submitted = err is None
                step["tool_calls"].append({"name": name, "arguments": args, "output": out,
                                           "seconds": time.time() - c0})
                messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": out})
                if submitted:
                    break
            if submitted:
                end_reason = "submitted"
                break
            if n_tool_calls >= MAX_TOOL_CALLS:
                end_reason = "tool_budget_exhausted"
                break
        else:
            end_reason = "llm_call_budget_exhausted"

    # Score student.json as it is on disk, however the episode ended.
    student, err = _load_student(workspace, s_sizes)
    final = score_student(student, teacher) if student is not None else {
        "valid": False, "reason": f"student.json invalid ({err})"}
    if end_reason and end_reason.startswith("api_error"):
        final["api_error"] = end_reason
    return {
        "model": model, "model_id": cfg["id"], "arch": arch, "harness": harness, "seed": seed,
        "student_sizes": s_sizes, "messages": messages, "steps": steps, "final": final,
        "end_reason": end_reason, "n_tool_calls": n_tool_calls, "seconds": time.time() - t0,
        "compression_off": True,  # sent with transforms=[]: OpenRouter never shortened the conversation
        **_usage_totals(usages),
    }
