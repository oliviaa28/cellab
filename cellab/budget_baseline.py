"""budget_baseline.py – The "budget engine" (Deliverable 3, comparison).

It answers the same question as the network (what does a deterministic automaton do
in `limit` generations, and how many cells of each state are there at the end?),
but it is only allowed to simulate `k` generations:

    - if a state comes back within the budget, the answer is exact (computed from the cycle);
    - otherwise it does not know: it answers with the fallback class (the most frequent
      class of the training set among the examples that did not repeat within `k`
      generations) and with the proportions it sees at generation `k`.

If the budget is at least `limit` the answer is always exact: "no repetition in `limit`
generations" is the definition of the class no_repeat, so the fallback is not needed.

predict() has the same form as the network's predict, so the evaluation treats both alike.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from cellab.behaviour import state_at, walk_until_repeat
from cellab.questions import count_all, is_deterministic

# The index of a name is the label code used in the dataset (0, 1, 2).
BEHAVIOUR_NAMES: tuple[str, ...] = ("stable", "cycle", "no_repeat")
DEFAULT_LIMIT = 300


def fallback_for_k(labels: Mapping[str, Any], k: int) -> str:
    """The fallback class for a budget of `k` generations, computed from training labels.

    `labels` has the keys "behaviour", "start" and "length" of load_split (arrays of length N).
    An example did NOT repeat within the budget if it never repeats (start == -1), or if the
    repetition is only seen after generation `k` (the walk sees it at generation start + length).
    Among those examples, the most frequent class is returned ("no_repeat" if there are none).
    """
    behaviour = np.asarray(labels["behaviour"])
    start = np.asarray(labels["start"])
    length = np.asarray(labels["length"])

    not_repeated = (start < 0) | (start + length > k)
    if not np.any(not_repeated):
        return "no_repeat"
    counts = np.bincount(behaviour[not_repeated], minlength=len(BEHAVIOUR_NAMES))
    return BEHAVIOUR_NAMES[int(np.argmax(counts))]


def _initial_state(cells: Any) -> dict[str, Any]:
    """The state dictionary of the engine, from a grid of state codes (H, W)."""
    grid = np.asarray(cells)
    if grid.ndim != 2 or not np.issubdtype(grid.dtype, np.integer):
        raise TypeError("cells must be a two-dimensional integer array of state codes")
    return {"cells": grid.astype(np.int64), "values": {}, "agents": [], "generation": 0}


class BudgetEngine:
    """Simulates at most `k` generations; exact if a repetition is seen, a guess otherwise."""

    def __init__(self, k: int, fallback: str, limit: int = DEFAULT_LIMIT) -> None:
        if not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k!r}")
        if not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        if fallback not in BEHAVIOUR_NAMES:
            raise ValueError(f"fallback must be one of {BEHAVIOUR_NAMES}, got {fallback!r}")
        self.k = k
        self.fallback = fallback
        self.limit = limit
        self.name = f"budget_k{k}"

    def _answer(self, walk: Mapping[str, Any], steps: int) -> tuple[str, int, bool]:
        """(class, generation whose state gives the proportions, is the answer exact)."""
        if walk["start"] is not None:
            behaviour = "stable" if walk["length"] == 1 else "cycle"
            return behaviour, self.limit, True
        if steps == self.limit:
            return "no_repeat", self.limit, True
        return self.fallback, steps, False

    def predict(self, automaton: Mapping[str, Any], cells: Any) -> dict[str, Any]:
        """Answer for one example.

        Returns:
            behaviour       – "stable", "cycle" or "no_repeat"
            probabilities   – {class: 1.0 or 0.0} (the engine is sure of its answer)
            proportions     – {state name: share of the cells} at generation `limit`
                              (exact) or at the last simulated generation (guess)
            exact           – True if the answer is exact, False if it is the fallback guess
            simulated_steps – generations really simulated
            seconds         – time of this answer
        """
        if not is_deterministic(automaton):
            raise ValueError("The budget engine needs a deterministic automaton: with random "
                             "rules a repeated state does not mean a cycle.")
        started = time.perf_counter()

        steps = min(self.k, self.limit)
        walk = walk_until_repeat(dict(automaton), _initial_state(cells), np.random.default_rng(0), steps)
        behaviour, generation, exact = self._answer(walk, steps)

        counts = count_all(automaton, state_at(walk, generation))
        total = sum(counts.values())
        simulated = steps if walk["start"] is None else walk["start"] + walk["length"]
        return {
            "behaviour": behaviour,
            "probabilities": {name: float(name == behaviour) for name in BEHAVIOUR_NAMES},
            "proportions": {name: count / total for name, count in counts.items()},
            "exact": exact,
            "simulated_steps": simulated,
            "seconds": time.perf_counter() - started,
        }