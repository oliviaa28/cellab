"""Random cellular automata generator.

Produces random automata and experiments as raw JSON (format 2.0), exactly
like the files in automata/ and experiments/. Every generated case goes
through the validator and the loader, so the result has the same shape as
any real automaton and can be used by every module:
initial_state, simulation, storage, engines, dataset building.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cellab.loader import load_automaton, load_experiment
from cellab.validator import has_errors, validate_automaton, validate_experiment


NEIGHBOR_COUNTS = {"moore": 8, "von_neumann": 4, "1d": 2}

SYMBOLS = "0123456789"

COLORS = ["#1E1E1E", "#F2C14E", "#3A7BD5", "#D1495B", "#66A182",
          "#8E6C8A", "#EDAE49", "#00798C", "#30638E", "#F4F1DE"]

MAX_STATES = len(SYMBOLS)


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

def _random_count_condition(names: list[str], max_neighbors: int,
                            rng: np.random.Generator) -> dict[str, Any]:
    """A count condition: {"count": state, "min": a, "max": b} or {"count": state, "in": [...]}."""
    target = names[int(rng.integers(0, len(names)))]

    if rng.random() < 0.5:
        low = int(rng.integers(0, max_neighbors + 1))
        high = int(rng.integers(low, max_neighbors + 1))
        return {"count": target, "min": low, "max": high}

    k = int(rng.integers(1, min(3, max_neighbors + 1)))
    chosen = rng.choice(max_neighbors + 1, size=k, replace=False)
    values = []
    for value in sorted(chosen):
        values.append(int(value))
    return {"count": target, "in": values}


def _random_pattern_condition(names: list[str], rng: np.random.Generator) -> dict[str, Any]:
    """A 1D pattern condition: {"pattern": [W, cell, E]}."""
    pattern = []
    for _ in range(3):
        pattern.append(names[int(rng.integers(0, len(names)))])
    return {"pattern": pattern}


def _random_combined_condition(kind: str, neighborhood_type: str, names: list[str],
                               rng: np.random.Generator, depth: int) -> dict[str, Any] | None:
    """An all / any / not condition built from smaller random conditions."""
    if kind == "not":
        part = _random_condition(neighborhood_type, names, rng, depth + 1)
        if part is None:
            return None
        return {"not": part}

    parts = []
    for _ in range(2):
        part = _random_condition(neighborhood_type, names, rng, depth + 1)
        if part is not None:
            parts.append(part)
    if not parts:
        return None
    return {kind: parts}


def _random_condition(neighborhood_type: str, names: list[str],
                      rng: np.random.Generator, depth: int = 0) -> dict[str, Any] | None:
    """A random condition, or None (rule without "when")."""
    if depth > 1 or rng.random() < 0.2:
        return None

    if neighborhood_type == "1d":
        kinds = ["count", "pattern"]
    else:
        kinds = ["count", "all", "any", "not"]
    kind = str(rng.choice(kinds))

    if kind == "count":
        return _random_count_condition(names, NEIGHBOR_COUNTS[neighborhood_type], rng)
    if kind == "pattern":
        return _random_pattern_condition(names, rng)
    return _random_combined_condition(kind, neighborhood_type, names, rng, depth)


# ---------------------------------------------------------------------------
# Formulas (Phase 2): random but always valid, and never dividing by 0
# ---------------------------------------------------------------------------

COMPARISONS = ["<", "<=", ">", ">=", "==", "!="]


def _pick(items: list, rng: np.random.Generator):
    return items[int(rng.integers(0, len(items)))]


def _random_number_formula(names: dict, rng: np.random.Generator,
                           depth: int = 0, inside: bool = False) -> str:
    """A formula that gives a number.

    names: {"states": [...], "variables": [...], "parameters": [...]}
    inside: True inside a neighbor function, where only variables, parameters and numbers are allowed.
    A divisor is always written as (abs(...) + 1), so it is never 0.
    """
    leaves = [str(int(rng.integers(0, 6))), _pick(names["variables"], rng)]
    if names["parameters"]:
        leaves.append(_pick(names["parameters"], rng))
    if not inside:
        state = _pick(names["states"], rng)
        function = _pick(["sum", "avg", "min", "max"], rng)
        variable = _pick(names["variables"], rng)
        leaves.append(f"count({state})")
        leaves.append(f"{function}({variable})")
        leaves.append(f"count_where({_random_bool_formula(names, rng, 1, inside=True)})")
        leaves.append("random()")

    if depth >= 2 or rng.random() < 0.4:
        return _pick(leaves, rng)

    left = _random_number_formula(names, rng, depth + 1, inside)
    right = _random_number_formula(names, rng, depth + 1, inside)
    operator = _pick(["+", "-", "*", "/", "//", "%", "abs", "floor"], rng)
    if operator in ["abs", "floor"]:
        return f"{operator}({left})"
    if operator in ["/", "//", "%"]:
        return f"({left}) {operator} (abs({right}) + 1)"
    return f"({left}) {operator} ({right})"


def _random_bool_formula(names: dict, rng: np.random.Generator,
                         depth: int = 0, inside: bool = False) -> str:
    """A formula that gives true/false."""
    if depth >= 2 or rng.random() < 0.6:
        left = _random_number_formula(names, rng, depth + 1, inside)
        right = _random_number_formula(names, rng, depth + 1, inside)
        return f"{left} {_pick(COMPARISONS, rng)} {right}"
    if rng.random() < 0.3:
        return f"not ({_random_bool_formula(names, rng, depth + 1, inside)})"
    word = _pick(["and", "or"], rng)
    left = _random_bool_formula(names, rng, depth + 1, inside)
    right = _random_bool_formula(names, rng, depth + 1, inside)
    return f"({left}) {word} ({right})"


def _add_formulas(rule: dict[str, Any], names: dict, rng: np.random.Generator) -> None:
    """Maybe give a rule an expr condition and a set formula."""
    if rng.random() < 0.5:
        expr = {"expr": _random_bool_formula(names, rng)}
        rule["when"] = {"all": [rule["when"], expr]} if "when" in rule else expr

    if rng.random() < 0.6:
        variable = _pick(names["variables"], rng)
        # "% 50" keeps the values small, so no number grows too large for NumPy
        rule["set"] = {variable: f"({_random_number_formula(names, rng)}) % 50"}
        if rng.random() < 0.3:
            del rule["to"]


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

def _random_from(names: list[str], rng: np.random.Generator) -> str | list[str]:
    """The "from" field: "*", one state name, or a list of state names."""
    if rng.random() < 0.2:
        return "*"

    k = int(rng.integers(1, len(names) + 1))
    chosen = rng.choice(len(names), size=k, replace=False)
    if k == 1:
        return names[int(chosen[0])]

    result = []
    for index in chosen:
        result.append(names[int(index)])
    return result


def _random_rule(neighborhood_type: str, names: list[str],
                 rng: np.random.Generator) -> dict[str, Any]:
    """One random rule in format 2.0 (state names, not codes)."""
    rule: dict[str, Any] = {
        "from": _random_from(names, rng),
        "to": names[int(rng.integers(0, len(names)))],
    }

    when = _random_condition(neighborhood_type, names, rng)
    if when is not None:
        rule["when"] = when

    if rng.random() >= 0.6:
        rule["probability"] = float(np.round(rng.uniform(0.1, 0.9), 2))
    return rule


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_random_automaton(
    rng: np.random.Generator,
    neighborhood_type: str | None = None,
    num_states: int | None = None,
    num_rules: int | None = None,
    with_formulas: bool = False,
) -> dict[str, Any]:
    """Generate a random automaton as a raw JSON dict (format 2.0).

    with_formulas: also add variables, a parameter, expr conditions and set formulas (Phase 2).
    """
    if neighborhood_type is None:
        neighborhood_type = str(rng.choice(["moore", "von_neumann", "1d"]))
    if num_states is None:
        num_states = int(rng.integers(2, 6))
    if num_rules is None:
        num_rules = int(rng.integers(1, 8))
    if not 2 <= num_states <= MAX_STATES:
        raise ValueError(f"num_states must be between 2 and {MAX_STATES}, got {num_states}")

    states = []
    names = []
    for i in range(num_states):
        states.append({"name": f"S{i}", "symbol": SYMBOLS[i], "color": COLORS[i]})
        names.append(f"S{i}")

    rules = []
    for _ in range(num_rules):
        rules.append(_random_rule(neighborhood_type, names, rng))

    automaton = {
        "format_version": "2.0",
        "kind": "cells",
        "name": f"Random_{neighborhood_type}_{num_states}states",
        "states": states,
        "neighborhood": {"type": neighborhood_type, "radius": 1},
        "rules": rules,
    }
    if with_formulas:
        _add_variables_and_formulas(automaton, names, rng)
    return automaton


def _add_variables_and_formulas(automaton: dict[str, Any], names: list[str],
                                rng: np.random.Generator) -> None:
    """One or two variables (int or float), one parameter, and formulas in some rules."""
    variables = []
    for i in range(int(rng.integers(1, 3))):
        kind = _pick(["int", "float"], rng)
        variables.append({"name": f"v{i}", "type": kind, "default": 0 if kind == "int" else 0.0})
    automaton["variables"] = variables
    automaton["parameters"] = {"k": int(rng.integers(1, 5))}

    variable_names = []
    for variable in variables:
        variable_names.append(variable["name"])
    formula_names = {"states": names, "variables": variable_names, "parameters": ["k"]}
    for rule in automaton["rules"]:
        _add_formulas(rule, formula_names, rng)


def generate_random_experiment(
    raw_aut: dict[str, Any],
    rng: np.random.Generator,
    boundary: str | None = None,
    rows: int | None = None,
    cols: int | None = None,
    generations: int = 5,
) -> dict[str, Any]:
    """Generate a random experiment (raw JSON, format 2.0) for a raw automaton.

    1D automata always get a grid with one row.
    """
    if boundary is None:
        boundary = str(rng.choice(["fixed", "toroidal"]))
    if raw_aut["neighborhood"]["type"] == "1d":
        rows = 1
    elif rows is None:
        rows = int(rng.integers(4, 15))
    if cols is None:
        cols = int(rng.integers(5, 20))

    names = []
    for state in raw_aut["states"]:
        names.append(state["name"])

    world: dict[str, Any] = {"rows": rows, "cols": cols, "boundary": boundary}
    if boundary == "fixed":
        world["outside"] = {"state": names[int(rng.integers(0, len(names)))]}

    shares = rng.dirichlet(np.ones(len(names)))
    proportions = {}
    for name, share in zip(names, shares):
        proportions[name] = float(share)

    initial_state: dict[str, Any] = {"cells": {"mode": "random", "proportions": proportions}}
    if raw_aut.get("variables"):
        initial_state["values"] = {}
        for variable in raw_aut["variables"]:
            initial_state["values"][variable["name"]] = {"mode": "random", "min": 0, "max": 9}

    return {
        "format_version": "2.0",
        "automaton": "automata/random.json",
        "world": world,
        "initial_state": initial_state,
        "generations": generations,
        "storage": {"mode": "all"},
        "seed": int(rng.integers(0, 2**31 - 1)),
    }


def generate_random_case(
    rng: np.random.Generator,
    neighborhood_type: str | None = None,
    boundary: str | None = None,
    with_formulas: bool = False,
) -> dict[str, Any]:
    """Generate a random automaton + experiment, validate both and load them.

    Returns ``{"raw_automaton", "raw_experiment", "automaton", "experiment"}``
    where automaton / experiment are loaded exactly like real files.
    Raises ValueError if the validator finds an error (a bug in this generator).
    """
    raw_aut = generate_random_automaton(rng, neighborhood_type, with_formulas=with_formulas)
    raw_exp = generate_random_experiment(raw_aut, rng, boundary)

    issues = validate_automaton(raw_aut)
    if not has_errors(issues):
        issues = issues + validate_experiment(raw_exp, raw_aut)
    if has_errors(issues):
        raise ValueError(f"Generated case is not valid: {issues}")

    automaton = load_automaton(raw_aut, raw_exp)
    experiment = load_experiment(raw_exp, automaton)
    return {
        "raw_automaton": raw_aut,
        "raw_experiment": raw_exp,
        "automaton": automaton,
        "experiment": experiment,
    }
