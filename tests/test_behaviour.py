"""Tests for cellab/behaviour.py: the labels of the D3 dataset."""

import numpy as np
import pytest

from cellab.behaviour import label_behaviour, state_at, walk_until_repeat
from cellab.dataset import BEHAVIOURS, common_experiment, proportions_vector
from cellab.initial_state import create_initial_state
from cellab.loader import load_automaton, load_files, read_json
from cellab.questions import find_cycle, state_after

WORLD = {"rows": 16, "cols": 16}
LIMIT = 300


def _two_states(rules):
    return {
        "format_version": "2.0",
        "kind": "cells",
        "name": "Hand made",
        "states": [{"name": "A", "symbol": "a"}, {"name": "B", "symbol": "b"}],
        "neighborhood": {"type": "moore", "radius": 1},
        "rules": rules,
    }


def _in_common_world(raw_aut, path="automata/hand_made.json", parameters=None):
    """The automaton loaded in the world of the dataset (16 x 16, toroidal)."""
    raw_exp = common_experiment(path, raw_aut, WORLD, LIMIT, parameters)
    return load_automaton(raw_aut, raw_exp)


def _random_state(automaton, seed, rows=16, cols=16):
    rng = np.random.default_rng(seed)
    cells = rng.integers(0, len(automaton["state_names"]), size=(rows, cols))
    return {"cells": cells, "values": {}, "agents": [], "generation": 0}


def _known(path):
    raw_exp, _ = read_json(path)
    raw_aut, _ = read_json(raw_exp["automaton"])
    return _in_common_world(raw_aut, raw_exp["automaton"], raw_exp.get("parameters"))


NOTHING_CHANGES = _two_states([])
BLINKING = _two_states([{"from": "A", "to": "B"}, {"from": "B", "to": "A"}])
FILL_WITH_B = _two_states([{"from": "A", "to": "B", "when": {"count": "B", "min": 1}}])


# ---------------------------------------------------------------------------
# The three behaviours
# ---------------------------------------------------------------------------

def test_nothing_changes_is_stable_from_the_start():
    automaton = _in_common_world(NOTHING_CHANGES)
    state = _random_state(automaton, 1)
    label = label_behaviour(automaton, state, np.random.default_rng(0), LIMIT)
    assert label["behaviour"] == "stable"
    assert (label["start"], label["length"]) == (0, 1)
    assert np.array_equal(label["final_state"], state["cells"])


def test_blinking_is_a_cycle_of_length_2():
    automaton = _in_common_world(BLINKING)
    state = _random_state(automaton, 2)
    label = label_behaviour(automaton, state, np.random.default_rng(0), LIMIT)
    assert label["behaviour"] == "cycle"
    assert (label["start"], label["length"]) == (0, 2)
    # 300 is even: back to the initial state
    assert np.array_equal(label["final_state"], state["cells"])
    odd = label_behaviour(automaton, state, np.random.default_rng(0), 301)
    assert np.array_equal(odd["final_state"], 1 - state["cells"])


def test_filling_the_grid_becomes_stable_later():
    automaton = _in_common_world(FILL_WITH_B)
    cells = np.zeros((16, 16), dtype=np.int64)
    cells[0, 0] = 1
    state = {"cells": cells, "values": {}, "agents": [], "generation": 0}
    label = label_behaviour(automaton, state, np.random.default_rng(0), LIMIT)
    # on a 16 x 16 torus the B cells reach every cell after 8 generations
    assert label["behaviour"] == "stable"
    assert (label["start"], label["length"]) == (8, 1)
    assert label["proportions"] == {"A": 0.0, "B": 1.0}


def test_no_repeat_within_the_limit():
    loaded = load_files("experiments/rule_30_center.json")
    automaton, experiment = loaded["automaton"], loaded["experiment"]
    state = create_initial_state(automaton, experiment, np.random.default_rng(0))
    label = label_behaviour(automaton, state, np.random.default_rng(0), 10)
    assert label["behaviour"] == "no_repeat"
    assert label["start"] is None
    assert label["length"] is None
    assert find_cycle(automaton, state, np.random.default_rng(0), 10)["cycle"] is False


def test_the_behaviours_are_those_of_the_dataset():
    automaton = _known("experiments/brians_brain_random.json")
    for seed in range(5):
        label = label_behaviour(automaton, _random_state(automaton, seed), np.random.default_rng(0), LIMIT)
        assert label["behaviour"] in BEHAVIOURS


# ---------------------------------------------------------------------------
# The same answers as questions.py
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("experiment_path", [
    "experiments/brians_brain_random.json",
    "experiments/cyclic_random.json",
    "experiments/voter_random.json",
    "experiments/crystal_growth_center.json",
    "experiments/forest_fire_statement.json",
])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_final_state_is_state_after_the_limit(experiment_path, seed):
    automaton = _known(experiment_path)
    state = _random_state(automaton, seed)
    label = label_behaviour(automaton, state, np.random.default_rng(0), LIMIT)
    expected = state_after(automaton, state, LIMIT, np.random.default_rng(0))["state"]["cells"]
    assert np.array_equal(label["final_state"], expected)


@pytest.mark.parametrize("limit", [5, 40])
def test_final_state_without_repetition_is_the_last_one(limit):
    automaton = _known("experiments/brians_brain_random.json")
    state = _random_state(automaton, 7, rows=32, cols=32)
    label = label_behaviour(automaton, state, np.random.default_rng(0), limit)
    assert label["behaviour"] == "no_repeat"
    expected = state_after(automaton, state, limit, np.random.default_rng(0))["state"]["cells"]
    assert np.array_equal(label["final_state"], expected)


@pytest.mark.parametrize("seed", range(6))
def test_start_and_length_are_those_of_find_cycle(seed):
    automaton = _known("experiments/cyclic_random.json")
    state = _random_state(automaton, seed, rows=8, cols=8)
    label = label_behaviour(automaton, state, np.random.default_rng(0), LIMIT)
    cycle = find_cycle(automaton, state, np.random.default_rng(0), LIMIT)
    if cycle["cycle"]:
        assert (label["start"], label["length"]) == (cycle["start"], cycle["length"])
    else:
        assert label["behaviour"] == "no_repeat"


# ---------------------------------------------------------------------------
# Proportions, seeds, errors
# ---------------------------------------------------------------------------

def test_proportions_add_up_to_one_and_match_the_final_state():
    automaton = _known("experiments/cyclic_random.json")
    label = label_behaviour(automaton, _random_state(automaton, 3), np.random.default_rng(0), LIMIT)
    assert sum(label["proportions"].values()) == pytest.approx(1.0)
    assert list(label["proportions"]) == automaton["state_names"]
    for name, code in automaton["state_codes"].items():
        assert label["proportions"][name] == np.mean(label["final_state"] == code)


def test_proportions_go_into_the_dataset_vector():
    automaton = _known("experiments/brians_brain_random.json")
    label = label_behaviour(automaton, _random_state(automaton, 4), np.random.default_rng(0), LIMIT)
    vector = proportions_vector(label["proportions"], automaton["state_codes"])
    assert vector.shape == (4,)
    assert vector[3] == 0.0
    assert vector.sum() == pytest.approx(1.0)


def test_same_seed_same_label():
    automaton = _known("experiments/brians_brain_random.json")
    experiment = {"world": {**WORLD, "boundary": "toroidal"},
                  "initial_state": {"cells": {"mode": "random", "proportions": {"OFF": 0.7, "FIRING": 0.3}}}}
    labels = []
    for _ in range(2):
        rng = np.random.default_rng(11)
        state = create_initial_state(automaton, experiment, rng)
        labels.append(label_behaviour(automaton, state, rng, LIMIT))
    first, second = labels
    assert {k: first[k] for k in ("behaviour", "start", "length", "proportions")} == \
           {k: second[k] for k in ("behaviour", "start", "length", "proportions")}
    assert np.array_equal(first["final_state"], second["final_state"])


def test_the_initial_state_is_not_changed():
    automaton = _in_common_world(BLINKING)
    state = _random_state(automaton, 5)
    before = state["cells"].copy()
    label_behaviour(automaton, state, np.random.default_rng(0), 3)
    assert np.array_equal(state["cells"], before)
    assert state["generation"] == 0


def test_a_random_automaton_is_refused():
    raw_aut, _ = read_json("automata/forest_fire_stochastic.json")
    automaton = _in_common_world(raw_aut, "automata/forest_fire_stochastic.json")
    state = _random_state(automaton, 0)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="random rules"):
        label_behaviour(automaton, state, rng, LIMIT)


@pytest.mark.parametrize("limit", [0, -3, 2.5])
def test_the_limit_must_be_a_positive_integer(limit):
    automaton = _in_common_world(NOTHING_CHANGES)
    state = _random_state(automaton, 0)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="limit"):
        label_behaviour(automaton, state, rng, limit)


def test_state_at_follows_the_cycle():
    automaton = _in_common_world(BLINKING)
    state = _random_state(automaton, 6)
    walk = walk_until_repeat(automaton, state, np.random.default_rng(0), 50)
    assert len(walk["states"]) == 2
    assert np.array_equal(state_at(walk, 7)["cells"], 1 - state["cells"])
    no_repeat = {"states": walk["states"], "start": None, "length": None}
    with pytest.raises(ValueError):
        state_at(no_repeat, 7)
