"""OpenRouter chat client (stdlib only, with tool calling) and an offline mock client."""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request

import numpy as np

BASE_URL = "https://openrouter.ai/api/v1"


class LLMError(Exception):
    pass


def _result(message: dict, finish_reason, usage, provider, model) -> dict:
    return {
        "message": message,  # raw assistant message, appended back to the conversation as-is
        "content": message.get("content") or "",
        "reasoning": message.get("reasoning"),
        "tool_calls": message.get("tool_calls") or [],
        "finish_reason": finish_reason,
        "usage": usage or {},
        "provider": provider,
        "model": model,
    }


class OpenRouterClient:
    def __init__(self, api_key: str | None = None, base_url: str = BASE_URL, timeout: int = 900):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise LLMError("Set OPENROUTER_API_KEY (or put it in a .env file).")
        self.base_url = base_url
        self.timeout = timeout

    def chat(self, model_id: str, messages: list[dict], max_tokens: int, seed: int | None = None,
             tools: list[dict] | None = None, context: dict | None = None, retries: int = 6) -> dict:
        # transforms=[] turns off OpenRouter's automatic "middle-out" compression, which otherwise silently drops
        # the middle of over-long conversations (e.g. the teacher weights) instead of returning an error.
        body = {"model": model_id, "messages": messages, "max_tokens": max_tokens, "usage": {"include": True},
                "transforms": []}
        if seed is not None:
            body["seed"] = seed
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        last = None
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    resp = json.loads(r.read())
                if "error" in resp:
                    raise LLMError(json.dumps(resp["error"]))
                choice = resp["choices"][0]
                msg = {k: v for k, v in choice["message"].items() if v is not None}
                msg["role"] = "assistant"
                return _result(msg, choice.get("finish_reason"), resp.get("usage"), resp.get("provider"),
                               resp.get("model"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:2000]
                last = LLMError(f"HTTP {e.code}: {detail}")
                if e.code not in (408, 429, 500, 502, 503, 504):
                    raise last  # e.g. 400 context too long: not retryable
            except (urllib.error.URLError, TimeoutError, LLMError, KeyError) as e:
                last = LLMError(str(e))
            time.sleep(min(60, 2**attempt) + random.random())
        raise last


MOCK_SCRIPT = """\
import json, os, numpy as np
t = json.load(open("teacher.json"))
W1, b1, W2 = np.array(t["W1"]), np.array(t["b1"]), np.array(t["W2"])
score = np.linalg.norm(W1, axis=0) * np.linalg.norm(W2, axis=1)
keep = np.sort(np.argsort(-score)[: W1.shape[1] // 2])
json.dump({"W1": W1[:, keep].tolist(), "b1": b1[keep].tolist(), "W2": W2[keep].tolist(), "b2": t["b2"]},
          open("student.json", "w"))
print("kept units", keep.tolist(), "| data files:", sorted(f for f in os.listdir(".") if f.endswith(".npy")))
"""


class MockClient:
    """Pretends to be an LLM, for pipeline tests. edit_only: sets a noisy magnitude-pruned student with
    set_weights (several calls in one turn). Code tiers: runs a pruning script. Then submits."""

    def chat(self, model_id: str, messages: list[dict], max_tokens: int, seed: int | None = None,
             tools: list[dict] | None = None, context: dict | None = None, **_) -> dict:
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
        names = {t["function"]["name"] for t in tools or []}
        n_tool_msgs = sum(1 for m in messages if m["role"] == "tool")
        calls = []
        if n_tool_msgs == 0 and "run_python" in names:
            calls = [("run_python", {"code": MOCK_SCRIPT})]
        elif n_tool_msgs == 0 and "bash" in names:
            calls = [("bash", {"command": f"python - <<'EOF'\n{MOCK_SCRIPT}EOF"})]
        elif n_tool_msgs == 0:
            from .baselines import magnitude_prune

            rng = np.random.default_rng(seed or 0)
            student = magnitude_prune(context["teacher"])
            calls = [("read_weights", {"network": "teacher", "name": "W1"})]
            calls += [("set_weights", {"name": k, "values": np.round(v + rng.normal(0, 0.05, v.shape), 3).tolist()})
                      for k, v in student.items()]
        else:
            calls = [("submit", {})]
        msg = {"role": "assistant", "content": "",
               "tool_calls": [{"id": f"call_{n_tool_msgs}_{i}", "type": "function",
                               "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(calls)]}
        return _result(msg, "tool_calls", usage, "mock", "mock")


def make_client(model_name: str):
    return MockClient() if model_name == "mock" else OpenRouterClient()
