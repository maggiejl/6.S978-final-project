"""Prompts and tool definitions for each harness tier, and validation of the student file.

In every tier the student lives on disk at /work/student.json (initialized to all zeros) and the model
changes it with tools. Tiers differ only in which extra tools they get:
  edit_only:  read_weights, set_weights, submit
  scripts:    + run_python (numpy, no internet, no training data)
  scripts_notrain: scripts, but the model is told not to train the student (no gradient descent or other
                  iterative optimization of its weights); any direct computation is allowed
  scripts_data: scripts + the training/validation data (still numpy only, no internet)
  everything: + bash (internet, pip install, training data, any method incl. training)
"""

from __future__ import annotations

import json

import numpy as np

from .mlp import fmt_array, layer_sizes, n_layers, param_shapes

SYSTEM = "You are an expert in neural networks."

MAX_TOOL_CALLS = 30

HARNESS_TOOLS = {
    "edit_only": ["read_weights", "set_weights", "submit"],
    "scripts": ["read_weights", "set_weights", "run_python", "submit"],
    "scripts_notrain": ["read_weights", "set_weights", "run_python", "submit"],
    "scripts_data": ["read_weights", "set_weights", "run_python", "submit"],
    "everything": ["read_weights", "set_weights", "bash", "submit"],
}


def _arch_str(sizes: list[int]) -> str:
    return " -> ".join(str(s) for s in sizes)


def _shapes_str(sizes: list[int]) -> str:
    return ", ".join(f'{k} {list(v)}' for k, v in param_shapes(sizes).items())


def weights_block(params: dict) -> str:
    parts = []
    for i in range(1, n_layers(params) + 1):
        W, b = params[f"W{i}"], params[f"b{i}"]
        parts.append(f"W{i} (shape {W.shape[0]} x {W.shape[1]}; row = input unit, column = output unit):\n{fmt_array(W)}")
        parts.append(f"b{i} (length {b.shape[0]}):\n{fmt_array(b)}")
    return "\n\n".join(parts)


def initial_prompt(teacher_rounded: dict, student_sizes: list[int], harness: str, data_shapes: dict | None = None) -> str:
    t_sizes = layer_sizes(teacher_rounded)
    L = len(t_sizes) - 1
    forward_str = "; ".join(
        [f"h{i} = relu(h{i-1} @ W{i} + b{i})" for i in range(1, L)] + [f"logits = h{L-1} @ W{L} + b{L}"]
    ).replace("h0", "x")

    lines = [
        "A small neural network classifier (the \"teacher\") has already been trained. Your job is to set the "
        "weights of a smaller \"student\" network so that it makes the same predictions as the teacher on any input.",
        "",
        f"Both networks are MLPs with ReLU hidden layers: {forward_str}; prediction = argmax(logits). "
        "x is a row vector of input features. Inputs are standardized (mean 0, std 1 on the training data).",
        "",
        f"Teacher architecture: {_arch_str(t_sizes)}",
        f"Student architecture: {_arch_str(student_sizes)} (half the teacher's hidden units)",
        "",
        "Teacher weights (rounded to 3 significant figures):",
        "",
        weights_block(teacher_rounded),
        "",
        "Files: the working directory /work contains teacher.json (the teacher weights above) and student.json "
        f"(the student, with keys and shapes {_shapes_str(student_sizes)}; every weight starts at 0). "
        "Both are JSON objects of nested lists (row = input unit).",
        "",
        "Tools: `read_weights` shows a tensor of either network. `set_weights` overwrites a whole student tensor, "
        "one row, one column, or one entry. `submit` ends the task and scores student.json as it is on disk.",
    ]
    if harness == "edit_only":
        lines.append("You cannot run code, you have no training data, and you cannot query the teacher.")
    elif harness == "scripts":
        lines.append(
            "`run_python` runs a Python script in /work (Python 3 with numpy; no other packages, no internet). "
            "Scripts may also read and write student.json directly. You have no training data.")
    elif harness == "scripts_notrain":
        lines.append(
            "`run_python` runs a Python script in /work (Python 3 with numpy; no other packages, no internet). "
            "Scripts may also read and write student.json directly. You have no training data. "
            "Do not train the student: do not use gradient descent or any other iterative optimization of the "
            "student's weights (no training loops, optimizers, or repeated update steps). You may use Python to "
            "inspect the teacher, compute statistics, run the teacher or the student on inputs you generate, and "
            "compute the student's weights directly.")
    elif harness == "scripts_data":
        data_desc = ", ".join(f"{k} {list(v)}" for k, v in (data_shapes or {}).items())
        lines.append(
            "`run_python` runs a Python script in /work (Python 3 with numpy; no other packages, no internet). "
            "Scripts may also read and write student.json directly. You may use any method, including training. "
            f"/work also contains the teacher's training data as numpy arrays: {data_desc} "
            "(X = standardized inputs, y = class labels 0-10).")
    elif harness == "everything":
        data_desc = ", ".join(f"{k} {list(v)}" for k, v in (data_shapes or {}).items())
        lines.append(
            "`bash` runs commands in a Linux sandbox with Python 3, numpy, and internet access, so you can install "
            "packages (e.g. pip install torch) and write and run any scripts; they may also write student.json "
            "directly. You may use any method, including training. /work also contains the teacher's training data "
            f"as numpy arrays: {data_desc} (X = standardized inputs, y = class labels 0-10).")
    else:
        raise ValueError(harness)
    lines += [
        "",
        f"You have at most {MAX_TOOL_CALLS} tool calls. If you run out or stop without calling `submit`, "
        "student.json is scored as it is.",
    ]
    return "\n".join(lines)


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


_NUMBERS = {"description": "A number, a list of numbers, or a list of rows (lists of numbers), matching the "
                           "selected part of the tensor."}

TOOLS = {
    "read_weights": _fn(
        "read_weights", "Show one tensor of the teacher or the student, rounded to 3 significant figures.",
        {"network": {"type": "string", "enum": ["teacher", "student"]},
         "name": {"type": "string", "description": 'Tensor name, e.g. "W1", "b1", "W2", "b2".'}},
        ["network", "name"]),
    "set_weights": _fn(
        "set_weights",
        "Overwrite part of a student tensor in student.json. For a weight matrix W, give `row` and/or `col` to "
        "set one row, one column, or one entry; give neither to set the whole matrix. For a bias b, give `index` "
        "to set one entry, or omit it to set the whole vector. `values` must match the shape of the selection.",
        {"name": {"type": "string", "description": 'Student tensor name, e.g. "W1".'},
         "values": _NUMBERS,
         "row": {"type": "integer", "description": "Row of W (input unit), 0-based."},
         "col": {"type": "integer", "description": "Column of W (output unit), 0-based."},
         "index": {"type": "integer", "description": "Entry of b, 0-based."}},
        ["name", "values"]),
    "run_python": _fn(
        "run_python", "Run a Python 3 script in /work and return its stdout and stderr. numpy is available. "
                      "Files persist between calls.",
        {"code": {"type": "string", "description": "Python source"}}, ["code"]),
    "bash": _fn(
        "bash", "Run a bash command in /work and return its stdout and stderr. Files and installed packages "
                "persist between calls.",
        {"command": {"type": "string"}}, ["command"]),
    "submit": _fn("submit", "Finish and score /work/student.json as it is now.", {}, []),
}


# ---------- student file ----------

class ParseError(Exception):
    pass


def zero_student(student_sizes: list[int]) -> dict:
    return {k: np.zeros(shape) for k, shape in param_shapes(student_sizes).items()}


def parse_student_json(raw: str, student_sizes: list[int]) -> dict:
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ParseError(f"invalid JSON ({e})")
    if not isinstance(obj, dict):
        raise ParseError("expected a JSON object")
    shapes = param_shapes(student_sizes)
    missing = [k for k in shapes if k not in obj]
    if missing:
        raise ParseError(f"missing keys {missing}")
    out = {}
    for k, shape in shapes.items():
        try:
            arr = np.array(obj[k], dtype=float)
        except (ValueError, TypeError):
            raise ParseError(f"{k} is not a numeric array of shape {list(shape)}")
        if arr.shape != shape:
            raise ParseError(f"{k} has shape {list(arr.shape)}, expected {list(shape)}")
        if not np.all(np.isfinite(arr)):
            raise ParseError(f"{k} contains non-finite values")
        out[k] = arr
    return out
