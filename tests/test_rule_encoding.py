"""Tests for cellab.rule_encoding (transition_table and encode_rule)."""

from __future__ import annotations

import numpy as np
import pytest

from cellab.dataset import RULE_DIM
from cellab.loader import load_automaton, load_files
from cellab.rule_encoding import NEIGHBOR_COUNT_COMBINATIONS, encode_rule, transition_table


def make_raw_exp(boundary: str = "toroidal") -> dict:
    return {
        "format_version": "2.0",
        "automaton": "unused.json",
        "world": {"rows": 16, "cols": 16, "boundary": boundary},
        "initial_state": {"cells": {"mode": "empty"}},
        "generations": 10,
        "storage": {"mode": "final"},
    }


def load_raw_2d(states: list[str], rules: list[dict], **extra) -> dict:
    raw_aut = {
        "format_version": "2.0",
        "kind": "cells",
        "name": "Test Automaton",
        "states": [{"name": name, "symbol": name[0]} for name in states],
        "neighborhood": {"type": "moore", "radius": 1},
        "rules": rules,
        **extra,
    }
    return load_automaton(raw_aut, make_raw_exp())


# ---------- Brian's Brain: OFF=0, FIRING=1, DYING=2 ----------

def test_brians_brain_encoding_and_transitions():
    loaded = load_files("experiments/brians_brain.json")
    if loaded["automaton"] is None:
        # Fallback if the experiment file has a different name: load automaton directly
        from cellab.loader import read_json
        raw_aut, err = read_json("automata/brians_brain.json")
        assert err is None
        automaton = load_automaton(raw_aut, make_raw_exp())
    else:
        automaton = loaded["automaton"]

    vec = encode_rule(automaton)
    assert vec.shape == (RULE_DIM,)
    assert vec.dtype == np.float32

    table = transition_table(automaton)
    assert table.shape == (660, 4)

    off, firing, dying = (
        automaton["state_codes"]["OFF"],
        automaton["state_codes"]["FIRING"],
        automaton["state_codes"]["DYING"],
    )

    for idx, counts in enumerate(NEIGHBOR_COUNT_COMBINATIONS):
        # Any situation involving the 4th state (index 3) must remain all zeros
        if counts[3] > 0:
            assert np.all(table[idx] == 0.0)
            assert np.all(table[165 + idx] == 0.0)
            assert np.all(table[2 * 165 + idx] == 0.0)
            continue

        # OFF -> FIRING iff count(FIRING) == 2, else stays OFF
        expected_from_off = firing if counts[firing] == 2 else off
        assert table[off * 165 + idx, expected_from_off] == 1.0

        # FIRING -> DYING regardless of neighbors
        assert table[firing * 165 + idx, dying] == 1.0

        # DYING -> OFF regardless of neighbors
        assert table[dying * 165 + idx, off] == 1.0

    # All rows for unused center state 3 must be zero
    assert np.all(table[3 * 165 : 4 * 165] == 0.0)


# ---------- Equivalent rules produce identical vectors ----------

def test_equivalent_rules_count_vs_formula_give_identical_vectors():
    # Game of Life written with "count"
    aut_count = load_raw_2d(
        ["DEAD", "ALIVE"],
        [
            {"from": "DEAD", "to": "ALIVE", "when": {"count": "ALIVE", "min": 3, "max": 3}},
            {"from": "ALIVE", "to": "ALIVE", "when": {"count": "ALIVE", "min": 2, "max": 3}},
            {"from": "ALIVE", "to": "DEAD"},
        ],
    )

    # Game of Life written with an isotropic "expr" formula
    aut_expr = load_raw_2d(
        ["DEAD", "ALIVE"],
        [
            {"from": "DEAD", "to": "ALIVE", "when": {"expr": "count(ALIVE) == 3"}},
            {"from": "ALIVE", "to": "ALIVE", "when": {"expr": "count(ALIVE) == 2 or count(ALIVE) == 3"}},
            {"from": "ALIVE", "to": "DEAD"},
        ],
    )

    vec_count = encode_rule(aut_count)
    vec_expr = encode_rule(aut_expr)
    np.testing.assert_array_equal(vec_count, vec_expr)


def test_fixed_boundary_experiment_gives_same_encoding_as_toroidal():
    aut_toroidal = load_raw_2d(
        ["EMPTY", "TREE", "FIRE"],
        [
            {"from": "TREE", "to": "FIRE", "when": {"count": "FIRE", "min": 1}},
            {"from": "FIRE", "to": "EMPTY"},
        ],
    )
    raw_aut = {
        "format_version": "2.0",
        "kind": "cells",
        "name": "Forest Fire",
        "states": [
            {"name": "EMPTY", "symbol": "."},
            {"name": "TREE", "symbol": "T"},
            {"name": "FIRE", "symbol": "F"},
        ],
        "neighborhood": {"type": "moore", "radius": 1},
        "rules": [
            {"from": "TREE", "to": "FIRE", "when": {"count": "FIRE", "min": 1}},
            {"from": "FIRE", "to": "EMPTY"},
        ],
    }
    raw_exp_fixed = {
        "format_version": "2.0",
        "automaton": "unused.json",
        "world": {"rows": 16, "cols": 16, "boundary": "fixed", "outside": {"state": "FIRE"}},
        "initial_state": {"cells": {"mode": "empty"}},
        "generations": 10,
        "storage": {"mode": "final"},
    }
    aut_fixed = load_automaton(raw_aut, raw_exp_fixed)

    np.testing.assert_array_equal(encode_rule(aut_toroidal), encode_rule(aut_fixed))


# ---------- Rejecting automata outside the D3 family ----------

def test_rejects_position_dependent_rule():
    # `pattern` (făcut pentru 1D) citește doar vecinii 0 și 1 din ordinea Moore,
    # deci regula depinde de POZIȚIA vecinilor, nu doar de câți sunt
    aut_directional = load_raw_2d(
        ["OFF", "ON"],
        [{"from": "OFF", "to": "ON", "when": {"pattern": ["ON", "OFF", "OFF"]}}],
    )
    with pytest.raises(ValueError, match="neighbor positions"):
        encode_rule(aut_directional)


def test_rejects_agent_automaton():
    raw_agents = {
        "format_version": "2.0",
        "kind": "agents",
        "name": "Ants",
        "states": [{"name": "WHITE", "symbol": "."}],
        "neighborhood": {"type": "moore", "radius": 1},
        "rules": [],
        "agent_types": [{"name": "ANT", "symbol": "A", "can_enter": "*"}],
        "agent_rules": [],
    }
    automaton = load_automaton(raw_agents, make_raw_exp())
    with pytest.raises(ValueError, match="agents"):
        encode_rule(automaton)


def test_rejects_probabilistic_automaton():
    aut_prob = load_raw_2d(
        ["OFF", "ON"],
        [{"from": "OFF", "to": "ON", "probability": 0.5}],
    )
    with pytest.raises(ValueError, match="deterministic"):
        encode_rule(aut_prob)


def test_rejects_automaton_with_variables():
    aut_vars = load_raw_2d(
        ["OFF", "ON"],
        [{"from": "OFF", "to": "ON"}],
        variables=[{"name": "energy", "type": "int", "default": 0}],
    )
    with pytest.raises(ValueError, match="variables"):
        encode_rule(aut_vars)


def test_rejects_1d_or_von_neumann_neighborhood():
    raw_vn = {
        "format_version": "2.0",
        "kind": "cells",
        "name": "VN",
        "states": [{"name": "OFF", "symbol": "."}, {"name": "ON", "symbol": "#"}],
        "neighborhood": {"type": "von_neumann", "radius": 1},
        "rules": [],
    }
    aut_vn = load_automaton(raw_vn, make_raw_exp())
    with pytest.raises(ValueError, match="Moore"):
        encode_rule(aut_vn)


def test_rejects_too_many_states():
    aut_5 = load_raw_2d(
        ["S0", "S1", "S2", "S3", "S4"],
        [],
    )
    with pytest.raises(ValueError, match="states"):
        encode_rule(aut_5)