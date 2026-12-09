"""rule_encoding.py – Fixed-length transition-table encoding of 2D rules (Deliverable 3).

Every automaton in the D3 family (2D Moore neighborhood, 2..4 states, deterministic,
no agents, no number variables, isotropic / neighbor-order-independent) is mapped
to a float32 vector of length RULE_DIM = 2640 by querying step_cells on a 3x3
toroidal probe grid.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from cellab.conventions import NEIGHBOR_OFFSETS
from cellab.dataset import MAX_STATES, RULE_DIM
from cellab.engine_cells import step_cells
from cellab.questions import is_deterministic

_MOORE_OFFSETS = NEIGHBOR_OFFSETS["moore"]
_NUM_NEIGHBORS = len(_MOORE_OFFSETS)  # 8


def _all_neighbor_counts(num_states: int = MAX_STATES, total: int = _NUM_NEIGHBORS) -> list[tuple[int, ...]]:
    """All tuples (c_0, ..., c_{num_states-1}) of non-negative integers summing to `total`,
    in a fixed deterministic lexicographical order.
    For num_states=4 and total=8, there are C(8 + 4 - 1, 4 - 1) = 165 combinations.
    """
    if num_states == 1:
        return [(total,)]
    result: list[tuple[int, ...]] = []
    for count in range(total + 1):
        for tail in _all_neighbor_counts(num_states - 1, total - count):
            result.append((count, *tail))
    return result


NEIGHBOR_COUNT_COMBINATIONS: tuple[tuple[int, ...], ...] = tuple(_all_neighbor_counts())
NUM_SITUATIONS: int = MAX_STATES * len(NEIGHBOR_COUNT_COMBINATIONS)  # 4 * 165 = 660
assert NUM_SITUATIONS * MAX_STATES == RULE_DIM


def _validate_d3_family(automaton: Mapping[str, Any]) -> int:
    """Check that a loaded automaton belongs to the D3 family. Returns num_states."""
    if automaton.get("kind") != "cells":
        raise ValueError("Automaton is not in the D3 family: it has agents (kind != 'cells').")

    if automaton.get("variable_types") or automaton.get("variables"):
        raise ValueError("Automaton is not in the D3 family: it uses number variables.")

    offsets = automaton.get("neighbor_offsets")
    if list(offsets or []) != _MOORE_OFFSETS:
        raise ValueError("Automaton is not in the D3 family: only 2D Moore (radius 1) is supported.")

    state_codes = automaton.get("state_codes", {})
    num_states = len(state_codes)
    if not (2 <= num_states <= MAX_STATES):
        raise ValueError(
            f"Automaton is not in the D3 family: has {num_states} states (expected 2 to {MAX_STATES})."
        )

    expected_codes = set(range(num_states))
    if set(state_codes.values()) != expected_codes:
        raise ValueError("Automaton state_codes must be consecutive integers 0..num_states-1.")

    if not is_deterministic(automaton):
        raise ValueError("Automaton is not in the D3 family: rules must be deterministic.")

    return num_states


def _build_probe_grid(center_code: int, neighbor_codes: list[int]) -> np.ndarray:
    """Place `center_code` at (1, 1) and the 8 `neighbor_codes` at the Moore offsets of a 3x3 grid."""
    grid = np.zeros((3, 3), dtype=np.int64)
    grid[1, 1] = center_code
    for (dr, dc), code in zip(_MOORE_OFFSETS, neighbor_codes):
        grid[1 + dr, 1 + dc] = code
    return grid


def _query_center(probe_automaton: Mapping[str, Any], grid: np.ndarray, rng: np.random.Generator) -> int:
    """Run a single step on the 3x3 toroidal probe grid and read the next state of cell (1, 1)."""
    state = {"cells": grid, "values": {}, "agents": [], "generation": 0}
    next_state = step_cells(probe_automaton, state, rng)
    return int(next_state["cells"][1, 1])


def transition_table(automaton: Mapping[str, Any]) -> np.ndarray:
    """Compute the full transition table of shape (660, 4) as float32 one-hot rows.

    Unused situations (for states >= num_states) remain all zeros.
    Raises ValueError if the automaton is outside the D3 family or depends on
    the spatial arrangement/order of neighbors.
    """
    num_states = _validate_d3_family(automaton)

    # Ensure the probe runs on a toroidal 3x3 world regardless of the experiment's boundary
    probe_automaton = {
        **automaton,
        "world": {
            "boundary": "toroidal",
            "outside_code": None,      # era 0
            "outside_values": {},
        },
    }
    rng = np.random.default_rng(0)
    perm_rng = np.random.default_rng(1)
    table = np.zeros((NUM_SITUATIONS, MAX_STATES), dtype=np.float32)

    situation_idx = 0
    for center_code in range(MAX_STATES):
        for counts in NEIGHBOR_COUNT_COMBINATIONS:
            # Skip situations involving states this automaton does not have
            if center_code >= num_states or any(c > 0 for c in counts[num_states:]):
                situation_idx += 1
                continue

            # Expand counts into the 8 neighbor state codes
            neighbors: list[int] = []
            for state_code, count in enumerate(counts[:num_states]):
                neighbors.extend([state_code] * count)

            grid_a = _build_probe_grid(center_code, neighbors)
            next_a = _query_center(probe_automaton, grid_a, rng)

            # Check isotropy / permutation invariance: reversed + one random arrangement
            arrangements = [neighbors[::-1]]
            arrangements.append([int(x) for x in perm_rng.permutation(neighbors)])
            for alt in arrangements:
                if alt == neighbors:
                    continue
                next_b = _query_center(probe_automaton, _build_probe_grid(center_code, alt), rng)
                if next_a != next_b:
                    raise ValueError(
                        "Automaton is not in the D3 family: transition depends on "
                        "neighbor positions, not just neighbor counts."
                    )

            table[situation_idx, next_a] = 1.0
            situation_idx += 1

    return table


def encode_rule(automaton: Mapping[str, Any]) -> np.ndarray:
    """Encode a loaded automaton rule as a 1D float32 vector of length RULE_DIM (2640)."""
    return transition_table(automaton).reshape(RULE_DIM)