"""MCP server that gives headless Claude Code (`claude -p`) the same tools as the OpenRouter harness.

Started by Claude Code over stdio, one server per episode:
  python -m weightedit.mcp_server --workspace DIR --arch h16 --harness scripts --sandbox docker --container NAME

It registers only the tools of the given tier (prompts.HARNESS_TOOLS), enforces the tool-call budget, logs
every call to DIR/_tool_log.jsonl, and marks a valid submission with DIR/_submitted.
"""

from __future__ import annotations

import argparse
import atexit
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from .prompts import HARNESS_TOOLS, MAX_TOOL_CALLS, ParseError, parse_student_json
from .sandbox import Sandbox
from .teachers import load_teacher
from .weight_tools import read_weights as _read, set_weights as _set

TOOL_TIMEOUT = {"scripts": 120, "everything": 900}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--harness", required=True, choices=list(HARNESS_TOOLS))
    ap.add_argument("--sandbox", default="docker", choices=["docker", "local"])
    ap.add_argument("--container")
    ap.add_argument("--attach", action="store_true", help="use the already-running container --container")
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    teacher = load_teacher(args.arch)
    s_sizes = teacher.meta["student_sizes"]
    names = HARNESS_TOOLS[args.harness]
    log_path = ws / "_tool_log.jsonl"
    state = {"calls": 0}

    box = None
    if args.harness in TOOL_TIMEOUT:
        box = Sandbox(ws, network=(args.harness == "everything"), backend=args.sandbox, name=args.container,
                      attach=args.attach)
        box.__enter__()
        atexit.register(box.__exit__, None, None, None)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    def logged(name: str, arguments: dict, fn) -> str:
        state["calls"] += 1
        t0 = time.time()
        if state["calls"] > MAX_TOOL_CALLS:
            out = f"Error: tool budget of {MAX_TOOL_CALLS} calls is used up. Stop now; student.json is scored as it is."
        else:
            out = fn()
        with open(log_path, "a") as fh:
            fh.write(json.dumps({"n": state["calls"], "name": name, "arguments": arguments, "output": out,
                                 "seconds": time.time() - t0}) + "\n")
        return out

    mcp = FastMCP("weights")

    if "read_weights" in names:
        @mcp.tool()
        def read_weights(network: str, name: str) -> str:
            """Show one tensor of the teacher or the student, rounded to 3 significant figures.
            network: "teacher" or "student". name: tensor name, e.g. "W1", "b1", "W2", "b2"."""
            a = {"network": network, "name": name}
            return logged("read_weights", a, lambda: _read(ws, teacher.rounded, s_sizes, a))

    if "set_weights" in names:
        @mcp.tool()
        def set_weights(name: str, values: Any, row: int | None = None, col: int | None = None,
                        index: int | None = None) -> str:
            """Overwrite part of a student tensor in student.json. For a weight matrix W, give `row` and/or `col`
            to set one row, one column, or one entry; give neither to set the whole matrix. For a bias b, give
            `index` to set one entry, or omit it to set the whole vector. `values` (a number, a list of numbers,
            or a list of rows) must match the shape of the selection. Rows/cols/indices are 0-based."""
            a = {k: v for k, v in {"name": name, "values": values, "row": row, "col": col, "index": index}.items()
                 if v is not None}
            return logged("set_weights", a, lambda: _set(ws, s_sizes, a))

    if "run_python" in names:
        @mcp.tool()
        def run_python(code: str) -> str:
            """Run a Python 3 script in /work and return its stdout and stderr. numpy is available.
            Files persist between calls."""
            return logged("run_python", {"code": code}, lambda: box.python(code, TOOL_TIMEOUT[args.harness]))

    if "bash" in names:
        @mcp.tool()
        def bash(command: str) -> str:
            """Run a bash command in /work and return its stdout and stderr. Files and installed packages
            persist between calls."""
            return logged("bash", {"command": command}, lambda: box.bash(command, TOOL_TIMEOUT[args.harness]))

    @mcp.tool()
    def submit() -> str:
        """Finish and score /work/student.json as it is now."""
        def do():
            try:
                parse_student_json((ws / "student.json").read_text(), s_sizes)
            except (ParseError, FileNotFoundError) as e:
                return f"Error: student.json is not a valid student ({e})."
            (ws / "_submitted").write_text(str(state["calls"]))
            return "Submitted. The task is complete; stop now."
        return logged("submit", {}, do)

    mcp.run()  # stdio


if __name__ == "__main__":
    main()
