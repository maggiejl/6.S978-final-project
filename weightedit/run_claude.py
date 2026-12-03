"""Run the experiments with Claude models through headless Claude Code (`claude -p`) on your subscription.

Claude Code only drives the loop. All of its built-in tools are turned off (--tools ""), its system prompt is
replaced by ours, no user/project settings are loaded, and the only tools are the tier's tools from
weightedit/mcp_server.py, which are the same tools the OpenRouter harness uses. Results go to results_claude/.

Examples:
  python -m weightedit.run_claude exp2 --models claude-haiku-5.5
  python -m weightedit.run_claude exp2 --models claude-haiku-5.5 --limit 1 --list
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .harness import _setup_workspace, score_student
from .prompts import SYSTEM, ParseError, initial_prompt, parse_student_json
from .run import RunSpec, plan
from .sandbox import Sandbox
from .teachers import load_teacher

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "results_claude"

CLAUDE_MODELS = {  # short name -> model id passed to --model
    "claude-haiku-5.5": "claude-haiku-5-5",
    "claude-sonnet-5.5": "claude-sonnet-5-5",
    "claude-opus-5.5": "claude-opus-5-5",
    "claude-fable-5.2": "claude-fable-5-2",
}
EPISODE_TIMEOUT = {"edit_only": 3600, "scripts": 1800, "scripts_notrain": 1800, "scripts_data": 1800,
                   "everything": 3600}  # seconds
# Runs that ended this way are harness failures, not model behaviour; --rerun-failed redoes them.
INFRA_FAILURES = ("mcp_failed", "sandbox_failed", "sandbox_hung", "episode_timeout", "network_error")


def find_claude() -> str:
    if os.environ.get("CLAUDE_BIN"):
        return os.environ["CLAUDE_BIN"]
    if shutil.which("claude"):
        return shutil.which("claude")
    # Claude desktop app bundle (newest version first)
    pattern = os.path.expanduser(
        "~/Library/Application Support/Claude/claude-code/*/*/claude.app/Contents/MacOS/claude")
    found = sorted(glob.glob(pattern), key=lambda p: [int(x) for x in p.split("/claude-code/")[1].split("/")[0].split(".")])
    if not found:
        raise SystemExit("Claude Code CLI not found; install it or set CLAUDE_BIN.")
    return found[-1]


def run_one(claude: str, spec: RunSpec, sandbox: str, effort: str) -> dict:
    teacher = load_teacher(spec.arch)
    s_sizes = teacher.meta["student_sizes"]
    ws = (OUT_ROOT / "workspaces" / spec.run_id).resolve()
    data_shapes = _setup_workspace(ws, teacher, s_sizes, spec.harness)
    container = f"weightedit-{uuid.uuid4().hex[:10]}"

    mcp_cfg = {"mcpServers": {"weights": {
        "command": sys.executable,
        "args": ["-m", "weightedit.mcp_server", "--workspace", str(ws), "--arch", spec.arch,
                 "--harness", spec.harness, "--sandbox", sandbox, "--container", container, "--attach"],
        "env": {"PYTHONPATH": str(ROOT)},
    }}}
    cfg_path = ws / "_mcp.json"
    cfg_path.write_text(json.dumps(mcp_cfg))
    prompt = initial_prompt(teacher.rounded, s_sizes, spec.harness, data_shapes)

    cmd = [claude, "-p", prompt,
           "--model", CLAUDE_MODELS[spec.model],
           "--effort", effort,                  # fixed across models (their defaults differ)
           "--tools", "",                       # no built-in tools (no Bash/Read/Edit/WebFetch...)
           "--mcp-config", str(cfg_path), "--strict-mcp-config",
           "--allowedTools", "mcp__weights",    # all tools of our server, nothing else
           "--setting-sources", "",             # ignore user/project/local settings
           "--system-prompt", SYSTEM,
           "--no-session-persistence",
           "--output-format", "stream-json", "--verbose"]
    # Start the sandbox here, before the model runs: if Docker is broken we fail without spending a model
    # run, and the MCP server (which only attaches) answers Claude Code's handshake immediately.
    box = None
    if spec.harness != "edit_only":
        box = Sandbox(ws, network=(spec.harness == "everything"), backend=sandbox, name=container)
        box.__enter__()  # raises RuntimeError -> reported as a crash, nothing saved
    t0 = time.time()
    cwd = tempfile.mkdtemp(prefix="weightedit-cc-")  # empty dir: no CLAUDE.md or git context
    timed_out = False
    try:
        # Wait for our MCP server before the first model turn (otherwise a slow start leaves the model toolless).
        env = dict(os.environ, MCP_CONNECTION_NONBLOCKING="false", MCP_TIMEOUT="120000")
        proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                              timeout=EPISODE_TIMEOUT[spec.harness])
        stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as e:
        stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr, code, timed_out = "", None, True
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)
        shutil.rmtree(cwd, ignore_errors=True)

    events = []
    for line in stdout.splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    result = next((e for e in reversed(events) if e.get("type") == "result"), {})
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
    # tool calls the model made vs. tool calls that returned (the MCP server logs a call when it finishes)
    n_requested = sum(1 for e in events if e.get("type") == "assistant"
                      for b in (e.get("message", {}).get("content") or [])
                      if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name", "").startswith("mcp__weights"))
    mcp_ok = any(m.get("name") == "weights" and m.get("status") == "connected" for m in init.get("mcp_servers", []))
    tool_log = [json.loads(l) for l in (ws / "_tool_log.jsonl").read_text().splitlines()] \
        if (ws / "_tool_log.jsonl").exists() else []

    try:
        student = parse_student_json((ws / "student.json").read_text(), s_sizes)
        final = score_student(student, teacher)
    except (ParseError, FileNotFoundError) as e:
        final = {"valid": False, "reason": f"student.json invalid ({e})"}

    if not mcp_ok:
        end_reason = "mcp_failed"  # the model had no tools at all
    elif timed_out:
        end_reason = "episode_timeout"
    elif (ws / "_submitted").exists():
        end_reason = "submitted"
    elif n_requested > len(tool_log):
        end_reason = "sandbox_hung"  # some tool calls never returned (e.g. the machine slept, Docker stalled)
    elif "Can't reach the API server" in str(result.get("result")) or "ECONNRESET" in str(result.get("result")):
        end_reason = f"network_error: {str(result.get('result'))[:200]}"
    elif result.get("is_error") or code not in (0, None):
        end_reason = f"cli_error: {result.get('result') or stderr[-300:]}"
    elif len(tool_log) > 30:
        end_reason = "tool_budget_exhausted"
    else:
        end_reason = "stopped_without_submit"

    usage = result.get("usage", {})
    return {
        "model": spec.model, "model_id": CLAUDE_MODELS[spec.model], "runner": "claude_code_headless", "effort": effort,
        "arch": spec.arch, "harness": spec.harness, "seed": spec.seed, "student_sizes": s_sizes,
        "prompt": prompt, "events": events, "tool_log": tool_log, "steps": [],
        "final": final, "end_reason": end_reason, "n_tool_calls": len(tool_log),
        "num_turns": result.get("num_turns"), "seconds": time.time() - t0,
        "prompt_tokens": (usage.get("input_tokens") or 0) + (usage.get("cache_read_input_tokens") or 0)
                         + (usage.get("cache_creation_input_tokens") or 0),
        "completion_tokens": usage.get("output_tokens") or 0,
        # API-equivalent cost reported by Claude Code; nothing is billed on a subscription.
        "cost_usd": result.get("total_cost_usd") or 0.0,
        "stderr_tail": stderr[-2000:] if stderr else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp", choices=["exp1", "exp2", "exp3"])
    ap.add_argument("--models", required=True, help=f"comma-separated: {', '.join(CLAUDE_MODELS)}")
    ap.add_argument("--harnesses", help="comma-separated subset of edit_only,scripts,scripts_notrain,scripts_data,everything")
    ap.add_argument("--archs", help="comma-separated subset of h8,h16,h32,h64")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--rerun", action="store_true", help="redo runs that already have a saved result")
    ap.add_argument("--rerun-failed", action="store_true",
                    help=f"redo saved runs that ended in a harness failure {INFRA_FAILURES}")
    args = ap.parse_args()

    models = args.models.split(",")
    bad = [m for m in models if m not in CLAUDE_MODELS]
    if bad:
        ap.error(f"unknown models {bad}; choose from {list(CLAUDE_MODELS)}")
    out_dir = OUT_ROOT / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = plan(args.exp, models)
    if args.harnesses:
        specs = [s for s in specs if s.harness in args.harnesses.split(",")]
    if args.archs:
        specs = [s for s in specs if s.arch in args.archs.split(",")]
    def needs_run(s: RunSpec) -> bool:
        path = out_dir / f"{s.run_id}.json"
        if args.rerun or not path.exists():
            return True
        return args.rerun_failed and json.loads(path.read_text())["end_reason"].startswith(INFRA_FAILURES)

    todo = [s for s in specs if needs_run(s)]
    n_saved = len(specs) - len(todo)
    if args.limit:
        todo = todo[: args.limit]
    print(f"{args.exp}: {len(specs)} runs planned, {n_saved} already saved, {len(todo)} to run",
          flush=True)
    if args.list:
        for s in todo:
            print("  ", s.run_id)
        return

    claude = find_claude()
    print(f"using {claude}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, claude, s, "docker", args.effort): s for s in todo}
        for fut in as_completed(futures):
            spec = futures[fut]
            try:
                rec = fut.result()
            except Exception:
                print(f"[crash] {spec.run_id}\n{traceback.format_exc()}", flush=True)
                continue
            (out_dir / f"{spec.run_id}.json").write_text(json.dumps(rec, indent=1))
            f = rec["final"]
            summary = (f"test_agree={f['test_agreement']:.3f} ({100 * f['pct_of_distill_ceiling']:.0f}% of distill) "
                       f"copied={f['unit_origins']['n_copied']}/{f['unit_origins']['n_units']} all_zero={f['all_zero']}"
                       if f["valid"] else f"INVALID: {f['reason'][:120]}")
            print(f"[done] {spec.run_id}: {summary} tool_calls={rec['n_tool_calls']} end={rec['end_reason'][:80]} "
                  f"api_equiv=${rec['cost_usd']:.3f} {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
