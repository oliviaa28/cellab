"""Tests for cellab.budget_baseline (BudgetEngine and fallback_for_k)."""

from __future__ import annotations

import numpy as np
import pytest

from cellab.behaviour import label_behaviour
from cellab.budget_baseline import BEHAVIOUR_NAMES, BudgetEngine, fallback_for_k
from cellab.loader import load_automaton


def make_raw_exp() -> dict:
    return {
        "format_version": "2.0",
        "automaton": "unused.json",
        "world": {"rows": 16, "cols": 16, "boundary": "toroidal"},
        "initial_state": {"cells": {"mode": "empty"}},
        "generations": 10,
        "storage": {"mode": "final"},
    }


def load_raw_2d(rules: list[dict]) -> dict:
    raw_aut = {
        "format_version": "2.0",
        "kind": "cells",
        "name": "Test Automaton",
        "states": [{"name": "DARK", "symbol": "D"}, {"name": "LIT", "symbol": "L"}],
        "neighborhood": {"type": "moore", "radius": 1},
        "rules": rules,
    }
    return load_automaton(raw_aut, make_raw_exp())


def spreading() -> dict:
    """A DARK cell with a LIT neighbor becomes LIT (LIT stays). Stable once everything is LIT."""
    return load_raw_2d([{"from": "DARK", "to": "LIT", "when": {"count": "LIT", "min": 1}}])


def flipping() -> dict:
    """Every cell changes state at every generation: a cycle of length 2."""
    return load_raw_2d([{"from": "DARK", "to": "LIT"}, {"from": "LIT", "to": "DARK"}])


def static() -> dict:
    """No rules: nothing ever changes (stable at generation 0)."""
    return load_raw_2d([])


def one_lit_cell(size: int = 9) -> np.ndarray:
    """On a 9x9 torus a single LIT cell fills the grid at generation 4; generation 5 repeats it."""
    cells = np.zeros((size, size), dtype=np.int64)
    cells[size // 2, size // 2] = 1
    return cells


def checkerboard(size: int = 6) -> np.ndarray:
    return (np.indices((size, size)).sum(axis=0) % 2).astype(np.int64)


def initial_state(cells: np.ndarray) -> dict:
    return {"cells": cells.copy(), "values": {}, "agents": [], "generation": 0}


# ---------- Exact answer when the budget is enough ----------

def test_exact_answer_when_repetition_is_seen_within_budget():
    engine = BudgetEngine(k=10, fallback="cycle")  # fallback is wrong on purpose
    answer = engine.predict(spreading(), one_lit_cell())

    assert answer["behaviour"] == "stable"
    assert answer["exact"] is True
    assert answer["simulated_steps"] == 5  # all LIT at generation 4, seen again at generation 5
    assert answer["proportions"] == pytest.approx({"DARK": 0.0, "LIT": 1.0})


@pytest.mark.parametrize("k, exact", [(3, False), (4, False), (5, True), (10, True)])
def test_budget_boundary(k, exact):
    answer = BudgetEngine(k=k, fallback="cycle").predict(spreading(), one_lit_cell())
    assert answer["exact"] is exact
    assert answer["behaviour"] == ("stable" if exact else "cycle")


# ---------- Fallback when the budget is too small ----------

def test_fallback_class_and_proportions_at_step_k():
    answer = BudgetEngine(k=3, fallback="cycle").predict(spreading(), one_lit_cell())

    assert answer["behaviour"] == "cycle"  # the fallback, not the truth
    assert answer["exact"] is False
    assert answer["simulated_steps"] == 3
    # at generation 3 the LIT cells fill a 7x7 square of the 9x9 grid
    assert answer["proportions"]["LIT"] == pytest.approx(49 / 81)
    assert sum(answer["proportions"].values()) == pytest.approx(1.0)


# ---------- With a big budget it equals label_behaviour ----------

@pytest.mark.parametrize(
    "make_automaton, cells, limit, expected",
    [
        (spreading, one_lit_cell(), 20, "stable"),
        (spreading, one_lit_cell(), 3, "no_repeat"),
        (flipping, checkerboard(), 20, "cycle"),
        (static, checkerboard(), 20, "stable"),
    ],
)
def test_big_budget_matches_label_behaviour(make_automaton, cells, limit, expected):
    automaton = make_automaton()
    label = label_behaviour(automaton, initial_state(cells), np.random.default_rng(0), limit)
    assert label["behaviour"] == expected

    for k in (limit, limit * 10):  # a budget above the limit is capped at the limit
        # the fallback is wrong on purpose: it must not be used when k >= limit
        answer = BudgetEngine(k=k, fallback="stable" if expected != "stable" else "cycle",
                              limit=limit).predict(automaton, cells)
        assert answer["exact"] is True
        assert answer["behaviour"] == label["behaviour"]
        assert answer["proportions"] == pytest.approx(label["proportions"])


# ---------- Shape of the answer ----------

def test_answer_has_the_interface_of_predict():
    cells = checkerboard()
    before = cells.copy()
    answer = BudgetEngine(k=5, fallback="no_repeat").predict(flipping(), cells)

    assert set(answer["probabilities"]) == set(BEHAVIOUR_NAMES)
    assert sum(answer["probabilities"].values()) == 1.0
    assert answer["probabilities"][answer["behaviour"]] == 1.0
    assert set(answer["proportions"]) == {"DARK", "LIT"}
    assert answer["seconds"] >= 0.0
    np.testing.assert_array_equal(cells, before)  # the input grid is not changed


# ---------- Errors ----------

def test_rejects_non_deterministic_automaton():
    automaton = load_raw_2d([{"from": "DARK", "to": "LIT", "probability": 0.5}])
    engine = BudgetEngine(k=5, fallback="stable")
    cells = checkerboard()
    with pytest.raises(ValueError, match="deterministic"):
        engine.predict(automaton, cells)

def test_rejects_non_integer_grid():
    engine = BudgetEngine(k=5, fallback="stable")
    automaton = static()
    cells = np.zeros((4, 4), dtype=float)
    with pytest.raises(TypeError):
        engine.predict(automaton, cells)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k": 0, "fallback": "stable"},
        {"k": 5, "fallback": "chaotic"},
        {"k": 5, "fallback": "stable", "limit": 0},
    ],
)
def test_rejects_bad_constructor_arguments(kwargs):
    with pytest.raises(ValueError):
        BudgetEngine(**kwargs)


# ---------- fallback_for_k ----------

def test_fallback_for_k_most_frequent_among_not_repeated():
    # repetitions are seen at generations start + length = 4, 5, 1
    labels = {"behaviour": np.array([1, 1, 0]), "start": np.array([2, 3, 0]), "length": np.array([2, 2, 1])}
    assert fallback_for_k(labels, k=3) == "cycle"      # examples 0 and 1 are still unknown at k = 3
    assert fallback_for_k(labels, k=10) == "no_repeat"  # everything repeated: the fallback is never used


def test_fallback_for_k_counts_never_repeating_examples():
    labels = {
        "behaviour": np.array([0, 1, 2, 2, 0]),
        "start": np.array([0, 3, -1, -1, 10]),
        "length": np.array([1, 2, -1, -1, 1]),
    }
    assert fallback_for_k(labels, k=5) == "no_repeat"  # examples 2, 3, 4 -> classes 2, 2, 0