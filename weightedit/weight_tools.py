"""The read_weights / set_weights tools. They run in this process (no sandbox needed) on the episode's
workspace, which the sandbox for the code tiers mounts at /work, so all tools see the same student.json."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .mlp import fmt_array, param_shapes
from .prompts import ParseError, parse_student_json


def write_student(path: Path, student: dict) -> None:
    path.write_text(json.dumps({k: np.asarray(v).tolist() for k, v in student.items()}))


def read_weights(workspace: Path, teacher_rounded: dict, student_sizes: list[int], args: dict) -> str:
    network, name = args.get("network"), args.get("name")
    if network == "teacher":
        if name not in teacher_rounded:
            return f"Error: unknown teacher tensor {name!r}; valid names: {list(teacher_rounded)}"
        return f"teacher {name} {list(teacher_rounded[name].shape)}:\n{fmt_array(teacher_rounded[name])}"
    if network == "student":
        try:
            student = parse_student_json((workspace / "student.json").read_text(), student_sizes)
        except (ParseError, FileNotFoundError) as e:
            return f"Error: student.json is not a valid student ({e})"
        if name not in student:
            return f"Error: unknown student tensor {name!r}; valid names: {list(student)}"
        return f"student {name} {list(student[name].shape)}:\n{fmt_array(student[name])}"
    return 'Error: network must be "teacher" or "student"'


def set_weights(workspace: Path, student_sizes: list[int], args: dict) -> str:
    shapes = param_shapes(student_sizes)
    name = args.get("name")
    if name not in shapes:
        return f"Error: unknown student tensor {name!r}; valid names: {list(shapes)}"
    path = workspace / "student.json"
    try:
        student = parse_student_json(path.read_text(), student_sizes)
    except (ParseError, FileNotFoundError) as e:
        return f"Error: student.json is not a valid student ({e}); it must be fixed before set_weights can edit it"
    if "values" not in args:
        return "Error: `values` is required"
    try:
        vals = np.array(args["values"], dtype=float)
    except (ValueError, TypeError):
        return "Error: `values` must be a number, a list of numbers, or a list of equal-length rows"
    if not np.all(np.isfinite(vals)):
        return "Error: `values` contains non-finite numbers"

    T = student[name]
    row, col, index = args.get("row"), args.get("col"), args.get("index")
    for label, v in (("row", row), ("col", col), ("index", index)):
        if v is not None and (not isinstance(v, int) or isinstance(v, bool)):
            return f"Error: `{label}` must be an integer"
    if T.ndim == 2:
        if index is not None:
            return f"Error: {name} is a matrix; use `row` and/or `col`, not `index`"
        if row is not None and not 0 <= row < T.shape[0]:
            return f"Error: row {row} out of range for {name} with shape {list(T.shape)}"
        if col is not None and not 0 <= col < T.shape[1]:
            return f"Error: col {col} out of range for {name} with shape {list(T.shape)}"
        sel = (slice(None) if row is None else row, slice(None) if col is None else col)
        if row is None and col is None:
            where = ""
        elif col is None:
            where = f"[{row}, :]"
        elif row is None:
            where = f"[:, {col}]"
        else:
            where = f"[{row}, {col}]"
    else:
        if row is not None or col is not None:
            return f"Error: {name} is a vector; use `index`, not `row`/`col`"
        if index is not None and not 0 <= index < T.shape[0]:
            return f"Error: index {index} out of range for {name} with length {T.shape[0]}"
        sel = slice(None) if index is None else index
        where = "" if index is None else f"[{index}]"
    target = T[sel]
    if vals.shape != np.shape(target):
        return (f"Error: selection {name}{where} has shape {list(np.shape(target))} but `values` has shape "
                f"{list(vals.shape)}")
    T[sel] = vals
    write_student(path, student)
    return f"Set {name}{where} ({vals.size} value{'s' if vals.size != 1 else ''})."
