"""Where model-written code runs for the "scripts", "scripts_data" and "everything" tiers.

docker (default): one long-lived container per episode, workspace mounted at /work, 4 GB RAM, 2 CPUs.
  "scripts" and "scripts_data" run with --network none; "everything" has network access (for pip install).
local: runs commands directly on this machine in the workspace folder. Only for the mock model in
  smoke tests; never point it at a real model.
"""

from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path

IMAGE = "weightedit-sandbox"
MAX_OUTPUT_CHARS = 8000
VENV_BIN = Path(__file__).resolve().parent.parent / ".venv" / "bin"


def truncate(s: str, n: int = MAX_OUTPUT_CHARS) -> str:
    if len(s) <= n:
        return s
    half = n // 2
    return s[:half] + f"\n... [{len(s) - n} characters truncated] ...\n" + s[-half:]


class Sandbox:
    def __init__(self, workdir: Path, network: bool, backend: str = "docker", name: str | None = None,
                 attach: bool = False):
        """attach=True: use an already-running container `name` (started and removed by someone else)."""
        self.workdir = workdir.resolve()
        self.network = network
        self.backend = backend
        self.attach = attach
        self.name = name or f"weightedit-{uuid.uuid4().hex[:10]}"
        self.n_cells = 0

    def __enter__(self):
        if self.attach:
            return self
        if self.backend == "docker":
            probe = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
            if probe.returncode != 0:
                raise RuntimeError(f"Docker image {IMAGE!r} not found (is Docker running?). "
                                   f"Build it with: docker build -t {IMAGE} sandbox/")
            cmd = ["docker", "run", "-d", "--rm", "--name", self.name, "--memory", "4g", "--cpus", "2",
                   "-v", f"{self.workdir}:/work", "-w", "/work"]
            if not self.network:
                cmd += ["--network", "none"]
            r = subprocess.run(cmd + [IMAGE, "sleep", "infinity"], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"could not start sandbox container: {r.stderr.strip()[:500]}")
        elif self.backend != "local":
            raise ValueError(self.backend)
        return self

    def __exit__(self, *exc):
        if self.backend == "docker" and not self.attach:
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)

    def bash(self, command: str, timeout: int) -> str:
        if self.backend == "docker":
            argv = ["docker", "exec", self.name, "timeout", str(timeout), "bash", "-lc", command]
            kw = {}
            outer = timeout + 15  # `timeout` inside the container fires first
        else:
            argv = ["bash", "-c", command]
            env = dict(os.environ, PATH=f"{VENV_BIN}:{os.environ['PATH']}")
            kw = {"cwd": self.workdir, "env": env}
            outer = timeout
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=outer, **kw)
        except subprocess.TimeoutExpired:
            return f"[timed out after {timeout}s]"
        out = r.stdout + (("\n[stderr]\n" + r.stderr) if r.stderr.strip() else "")
        if r.returncode == 124 and self.backend == "docker":
            out += f"\n[timed out after {timeout}s]"
        elif r.returncode != 0:
            out += f"\n[exit code {r.returncode}]"
        return truncate(out.strip() or "[no output]")

    def python(self, code: str, timeout: int) -> str:
        """Save the script under _scripts/ (kept for auditing) and run it."""
        self.n_cells += 1
        rel = f"_scripts/script_{self.n_cells:02d}.py"
        path = self.workdir / rel
        path.parent.mkdir(exist_ok=True)
        path.write_text(code)
        return self.bash(f"python {rel}", timeout)
