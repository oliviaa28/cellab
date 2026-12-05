"""Reference cellular automaton stepper.

A slow, simple, cell-by-cell implementation of the cellular engine semantics
used as the ground truth for differential testing.

Formulas are computed here with the simpleeval library, one cell at a time,
independently of the interpreter in cellab.expressions used by the fast engine.
Before simpleeval sees a formula, two kinds of calls are renamed:
  - random()             -> random_draw_0(), random_draw_1(), ...  (one random matrix each)
  - count_where/sum/avg/min/max(...) -> neighbor_fn_0(), ...        (computed over the neighbors)
Both become functions without arguments, so simpleeval only calls them when it needs them
(after "and" / "or" it may skip them, exactly like Python).

Random numbers, for each rule in order: the random() calls of its condition,
then the probability matrix (if below 1), then the random() calls of its set formulas.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

import numpy as np
from simpleeval import SimpleEval

from cellab.expressions import ExpressionRuntimeError

_RANDOM_CALL = re.compile(r"\brandom\s*\(\s*\)")
_NEIGHBOR_CALL = re.compile(r"\b(count_where|sum|avg|min|max)\s*\(")


# ---------------------------------------------------------------------
# Neighbors
# ---------------------------------------------------------------------

def _get_neighbor_val(
    cells: np.ndarray,
    r: int,
    c: int,
    dr: int,
    dc: int,
    boundary: str,
    outside,
):
    nr = r + dr
    nc = c + dc
    rows, cols = cells.shape

    if boundary == "toroidal":
        return cells[nr % rows, nc % cols].item()

    if 0 <= nr < rows and 0 <= nc < cols:
        return cells[nr, nc].item()

    return outside


def _neighbor_values(grid: Mapping[str, Any], r: int, c: int) -> list[int]:
    """The neighbor states of cell (r, c), in the order of the neighbor offsets."""
    values = []
    for dr, dc in grid["offsets"]:
        values.append(int(_get_neighbor_val(grid["cells"], r, c, dr, dc,
                                            grid["boundary"], grid["outside"])))
    return values


def _neighbor_variables(grid: Mapping[str, Any], r: int, c: int) -> list[dict]:
    """The variables of each neighbor of (r, c): [{"grains": 3}, ...]."""
    result = []
    for dr, dc in grid["offsets"]:
        neighbor = {}
        for name, matrix in grid["values"].items():
            outside = grid["outside_values"].get(name, 0)
            neighbor[name] = _get_neighbor_val(matrix, r, c, dr, dc, grid["boundary"], outside)
        result.append(neighbor)
    return result


# ---------------------------------------------------------------------
# Formulas, with simpleeval
# ---------------------------------------------------------------------

def _prepare_formula(text: str) -> dict:
    """Rename random() and the neighbor functions (see the module docstring)."""
    counter = {"random": 0}

    def number_random(_match):
        name = f"random_draw_{counter['random']}()"
        counter["random"] += 1
        return name

    renamed = _RANDOM_CALL.sub(number_random, text)

    neighbor_calls = []
    while True:
        match = _NEIGHBOR_CALL.search(renamed)
        if match is None:
            break
        end = _closing_parenthesis(renamed, match.end() - 1)
        inner = renamed[match.end():end]
        neighbor_calls.append((match.group(1), inner))
        renamed = renamed[:match.start()] + f"neighbor_fn_{len(neighbor_calls) - 1}()" + renamed[end + 1:]

    return {"original": text, "text": renamed, "random_count": counter["random"],
            "neighbor_calls": neighbor_calls}


def _closing_parenthesis(text: str, opening: int) -> int:
    depth = 0
    for position in range(opening, len(text)):
        if text[position] == "(":
            depth += 1
        elif text[position] == ")":
            depth -= 1
            if depth == 0:
                return position
    raise ValueError(f"unbalanced parentheses in {text!r}")


def _draw_for_formula(text: str, rng: np.random.Generator, shape) -> dict:
    """The prepared formula and its random matrices, drawn now."""
    prepared = _prepare_formula(text)
    prepared["draws"] = [rng.random(shape) for _ in range(prepared["random_count"])]
    return prepared


def _formula_value(prepared: dict, cell: Mapping[str, Any]):
    """The value of a prepared formula for one cell."""
    grid = cell["grid"]
    r, c = cell["coord"]

    names = dict(grid["state_codes"])            # count(S) gets the code of S
    names.update(grid["parameters"])
    for name, matrix in grid["values"].items():
        names[name] = matrix[r, c].item()

    functions = {
        "count": lambda code: cell["neighbors"].count(code),
        "abs": abs,
        "floor": math.floor,
    }
    for index, matrix in enumerate(prepared["draws"]):
        functions[f"random_draw_{index}"] = lambda m=matrix: float(m[r, c])
    for index, (function, inner) in enumerate(prepared["neighbor_calls"]):
        functions[f"neighbor_fn_{index}"] = lambda f=function, i=inner: _over_neighbors(f, i, cell)

    try:
        return SimpleEval(names=names, functions=functions).eval(prepared["text"])
    except ZeroDivisionError:
        raise ExpressionRuntimeError(f"division by 0 in '{prepared['original']}' at cell {r, c}") from None


def _over_neighbors(function: str, inner: str, cell: Mapping[str, Any]):
    """count_where / sum / avg / min / max: inner is computed with each neighbor's variables."""
    grid = cell["grid"]
    r, c = cell["coord"]
    results = []
    for neighbor in _neighbor_variables(grid, r, c):
        names = dict(grid["parameters"])
        names.update(neighbor)
        evaluator = SimpleEval(names=names, functions={"abs": abs, "floor": math.floor})
        results.append(evaluator.eval(inner))

    if function == "count_where":
        return len([value for value in results if value])
    if function == "min":
        return min(results)
    if function == "max":
        return max(results)

    # Added one by one, in neighbor order. Python's sum() is not used: since Python 3.12
    # it adds floats more precisely than plain "+", which would differ in the last digit.
    total = results[0]
    for value in results[1:]:
        total = total + value
    if function == "sum":
        return total
    return total / len(results)    # "avg"


# ---------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------

def _eval_count_condition(condition: Mapping[str, Any], neighbor_vals: list[int]) -> bool:
    """Evaluate a count-based condition on neighbor values."""
    targets = condition["count"]
    if not isinstance(targets, list):
        targets = [targets]

    cnt = 0
    for value in neighbor_vals:
        if value in targets:
            cnt += 1

    if "min" in condition and cnt < condition["min"]:
        return False
    if "max" in condition and cnt > condition["max"]:
        return False
    if "in" in condition and cnt not in condition["in"]:
        return False
    return True


def _eval_all(parts: list, cell: Mapping[str, Any]) -> bool:
    """True if every part is true."""
    for part in parts:
        if not _eval_condition_cell(part, cell):
            return False
    return True


def _eval_any(parts: list, cell: Mapping[str, Any]) -> bool:
    """True if at least one part is true."""
    for part in parts:
        if _eval_condition_cell(part, cell):
            return True
    return False


def _eval_condition_cell(condition: Mapping[str, Any] | None, cell: Mapping[str, Any]) -> bool:
    """cell: {"value", "neighbors", "coord", "grid", "formulas"} for the cell being updated."""
    if condition is None:
        return True

    if "count" in condition:
        return _eval_count_condition(condition, cell["neighbors"])

    if "pattern" in condition:
        left, center, right = condition["pattern"]
        neighbor_vals = cell["neighbors"]
        return neighbor_vals[0] == left and cell["value"] == center and neighbor_vals[1] == right

    if "all" in condition:
        return _eval_all(condition["all"], cell)

    if "any" in condition:
        return _eval_any(condition["any"], cell)

    if "not" in condition:
        return not _eval_condition_cell(condition["not"], cell)

    if "expr" in condition:
        return bool(_formula_value(cell["formulas"][id(condition)], cell))

    raise ValueError(f"Unknown condition: {condition!r}")


def _condition_draws(condition, rng, shape, prepared: dict) -> None:
    """Prepare every expr condition (in the order they appear) and draw its random matrices."""
    if not condition:
        return
    if "expr" in condition:
        prepared[id(condition)] = _draw_for_formula(condition["expr"], rng, shape)
        return
    for part in condition.get("all", []) + condition.get("any", []):
        _condition_draws(part, rng, shape, prepared)
    _condition_draws(condition.get("not"), rng, shape, prepared)


# ---------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------

def _apply_rule_to_cell(
    rule: Mapping[str, Any],
    cell: Mapping[str, Any],
    prob_val: float | None,
) -> tuple[bool, int | None]:
    """Check rule match. Returns (matches, to_code)."""
    if cell["value"] not in rule["from_codes"]:
        return False, None

    if not _eval_condition_cell(rule.get("when"), cell):
        return False, None

    prob = rule.get("probability", 1.0)
    if prob < 1.0 and prob_val is not None and prob_val >= prob:
        return False, None

    return True, rule.get("to_code")


def _apply_set_to_cell(rule_draws: Mapping[str, Any], cell: Mapping[str, Any]) -> None:
    """The set formulas, from the previous generation, written into the new values."""
    grid = cell["grid"]
    r, c = cell["coord"]
    for name, prepared in rule_draws["set"].items():
        value = _formula_value(prepared, cell)
        target = grid["result_values"][name]
        if np.issubdtype(target.dtype, np.integer):
            value = math.floor(value)
        target[r, c] = value


def _process_single_cell(
    rule: Mapping[str, Any],
    grid: dict[str, Any],
    coord: tuple[int, int],
    rule_draws: Mapping[str, Any],
) -> None:
    """Apply one rule to one cell, if the cell is not resolved yet."""
    r, c = coord
    if not grid["unresolved"][r, c]:
        return

    cell = {
        "value": int(grid["cells"][r, c]),
        "neighbors": _neighbor_values(grid, r, c),
        "coord": coord,
        "grid": grid,
        "formulas": rule_draws["when"],
    }
    probability_matrix = rule_draws["probability"]
    prob_val = probability_matrix[r, c] if probability_matrix is not None else None

    matched, to_code = _apply_rule_to_cell(rule, cell, prob_val)
    if not matched:
        return

    _apply_set_to_cell(rule_draws, cell)
    if to_code is not None:
        grid["result_cells"][r, c] = to_code
    grid["unresolved"][r, c] = False


def _apply_rule_to_grid(
    rule: Mapping[str, Any],
    grid: dict[str, Any],
    rule_draws: Mapping[str, Any],
) -> None:
    """Apply a single rule to all unresolved cells in the grid."""
    for coord in np.ndindex(grid["cells"].shape):
        _process_single_cell(rule, grid, coord, rule_draws)


def _draws_for_rule(rule: Mapping[str, Any], rng: np.random.Generator, shape) -> dict[str, Any]:
    """All the random matrices of one rule, in the fixed order: condition, probability, set."""
    when = {}
    _condition_draws(rule.get("when"), rng, shape, when)

    prob = rule.get("probability", 1.0)
    probability = rng.random(shape) if prob < 1.0 else None

    set_formulas = {}
    for name, text in (rule.get("set") or {}).items():
        set_formulas[name] = _draw_for_formula(text, rng, shape)
    return {"when": when, "probability": probability, "set": set_formulas}


def step_cells_reference(
    automaton: Mapping[str, Any],
    state: Mapping[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Execute one synchronous step cell-by-cell and return a new state."""
    cells = np.asarray(state["cells"])
    if cells.ndim != 2 or not np.issubdtype(cells.dtype, np.integer):
        raise TypeError("state['cells'] must be a 2D integer NumPy array")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")

    world = automaton["world"]
    boundary = world["boundary"]
    values = {}
    for name, val in state.get("values", {}).items():
        values[name] = np.asarray(val)

    # Everything one step needs to know about the grid
    grid = {
        "cells": cells,
        "result_cells": cells.copy(),
        "values": values,
        "result_values": {name: val.copy() for name, val in values.items()},
        "unresolved": np.ones(cells.shape, dtype=bool),
        "offsets": automaton["neighbor_offsets"],
        "boundary": boundary,
        "outside": int(world["outside_code"]) if boundary == "fixed" else None,
        "outside_values": world.get("outside_values", {}),
        "state_codes": automaton.get("state_codes", {}),
        "parameters": automaton.get("parameters", {}),
    }

    generation = state.get("generation", 0)
    for index, rule in enumerate(automaton["compiled_rules"]):
        rule_draws = _draws_for_rule(rule, rng, cells.shape)
        try:
            _apply_rule_to_grid(rule, grid, rule_draws)
        except ExpressionRuntimeError as error:
            raise ExpressionRuntimeError(f"rule {index}, generation {generation + 1}: {error}") from None

    agents = []
    for agent in state.get("agents", []):
        agents.append(dict(agent))

    new_state = dict(state)
    new_state["cells"] = grid["result_cells"]
    new_state["values"] = grid["result_values"]
    new_state["agents"] = agents
    new_state["generation"] = generation + 1
    return new_state
