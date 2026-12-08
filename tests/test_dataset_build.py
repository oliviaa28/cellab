"""Tests for building a dataset: running the simulations and making the pairs (cellab/dataset.py)."""

import numpy as np
import pytest

from cellab.dataset import (
    check_config, collect_pairs, pairs_of, read_config, simulate, simulation_rng, split_simulations,
)
from cellab.simulation import step


@pytest.fixture(scope="module")
def small():
    config, issues = read_config("datasets/configs/small.json")
    assert issues == []
    return config


def _entry(config, folder):
    for entry in config["automata"]:
        if entry["folder"] == folder:
            return entry
    raise KeyError(folder)


# ---------------------------------------------------------------------------
# the random generator of a simulation
# ---------------------------------------------------------------------------

def test_the_same_simulation_gets_the_same_numbers():
    first = simulation_rng(1, "brians_brain_random", 7).random(5)
    again = simulation_rng(1, "brians_brain_random", 7).random(5)
    assert np.array_equal(first, again)


@pytest.mark.parametrize("other", [
    (2, "brians_brain_random", 7),      # another configuration seed
    (1, "cyclic_random", 7),            # another automaton
    (1, "brians_brain_random", 8),      # another simulation
])
def test_anything_different_gives_other_numbers(other):
    first = simulation_rng(1, "brians_brain_random", 7).random(5)
    assert not np.array_equal(first, simulation_rng(*other).random(5))


# ---------------------------------------------------------------------------
# one simulation
# ---------------------------------------------------------------------------

def test_a_simulation_keeps_every_generation(small):
    grids = simulate(_entry(small, "brians_brain_random"), small["seed"], 0)
    assert grids.shape == (31, 32, 32)          # the start + 30 steps, on 32 x 32


def test_a_1d_simulation_has_one_row(small):
    grids = simulate(_entry(small, "rule_30_random"), small["seed"], 0)
    assert grids.shape == (31, 1, 64)


def test_a_simulation_is_repeated_exactly(small):
    entry = _entry(small, "brians_brain_random")
    assert np.array_equal(simulate(entry, small["seed"], 3), simulate(entry, small["seed"], 3))


def test_simulations_start_from_different_grids(small):
    entry = _entry(small, "brians_brain_random")
    starts = [simulate(entry, small["seed"], number)[0] for number in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            assert not np.array_equal(starts[i], starts[j])


@pytest.mark.parametrize("folder", ["rule_30_random", "brians_brain_random"])
def test_every_generation_is_one_engine_step_after_the_one_before(small, folder):
    entry = _entry(small, folder)
    grids = simulate(entry, small["seed"], 0)
    for t in range(len(grids) - 1):
        state = {"cells": grids[t], "values": {}, "agents": [], "generation": t}
        after = step(entry["automaton"], state, np.random.default_rng(0))
        assert np.array_equal(after["cells"], grids[t + 1])


# ---------------------------------------------------------------------------
# which simulations go to train, val and test
# ---------------------------------------------------------------------------

SPLIT = {"train": 0.7, "val": 0.15, "test": 0.15}


def test_the_simulations_are_split_in_order():
    parts = split_simulations(20, SPLIT)
    assert list(parts["train"]) == list(range(0, 14))
    assert list(parts["val"]) == [14, 15, 16]
    assert list(parts["test"]) == [17, 18, 19]


@pytest.mark.parametrize("simulations", [7, 10, 20, 33, 200])
def test_every_simulation_is_in_exactly_one_part(simulations):
    parts = split_simulations(simulations, SPLIT)
    seen = list(parts["train"]) + list(parts["val"]) + list(parts["test"])
    assert sorted(seen) == list(range(simulations))


# ---------------------------------------------------------------------------
# pairs and still grids
# ---------------------------------------------------------------------------

def _grids(*rows):
    """Generations of a 1 x 3 grid, written as lists: _grids([0, 1, 0], [1, 1, 0])."""
    return np.array([[row] for row in rows])


def test_pairs_are_consecutive_generations():
    grids = _grids([0, 0, 1], [0, 1, 1], [1, 1, 1])
    before, after, left_out = pairs_of(grids)
    assert before.tolist() == [[[0, 0, 1]], [[0, 1, 1]]]
    assert after.tolist() == [[[0, 1, 1]], [[1, 1, 1]]]
    assert left_out == 0


def test_all_still_pairs_are_kept_when_there_is_no_limit():
    grids = _grids([0, 1, 0], [1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1])
    before, _, left_out = pairs_of(grids)
    assert len(before) == 4
    assert left_out == 0


def test_only_the_first_still_pairs_are_kept():
    grids = _grids([0, 1, 0], [1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1])
    before, after, left_out = pairs_of(grids, max_still_pairs=1)
    assert before.tolist() == [[[0, 1, 0]], [[1, 1, 1]]]      # the change, then one still pair
    assert after.tolist() == [[[1, 1, 1]], [[1, 1, 1]]]
    assert left_out == 2


def test_still_pairs_can_be_left_out_completely():
    grids = _grids([0, 1, 0], [1, 1, 1], [1, 1, 1])
    before, _, left_out = pairs_of(grids, max_still_pairs=0)
    assert len(before) == 1
    assert left_out == 1


def test_pairs_that_change_are_never_left_out():
    grids = _grids([0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0])
    before, _, left_out = pairs_of(grids, max_still_pairs=0)
    assert before.tolist() == [[[0, 0, 0]], [[1, 0, 0]]]
    assert left_out == 2


# ---------------------------------------------------------------------------
# all the pairs of some simulations
# ---------------------------------------------------------------------------

def test_collect_pairs_puts_the_simulations_together(small):
    entry = _entry(small, "brians_brain_random")
    before, after, counts = collect_pairs(entry, small["seed"], range(3))
    assert before.shape == after.shape == (90, 32, 32)     # 3 simulations x 30 pairs
    assert counts == {"simulations": 3, "pairs": 90, "still_pairs_left_out": 0}
    second = simulate(entry, small["seed"], 1)
    assert np.array_equal(before[30:60], second[:-1])
    assert np.array_equal(after[30:60], second[1:])


def test_collect_pairs_with_no_simulation(small):
    before, after, counts = collect_pairs(_entry(small, "rule_30_random"), small["seed"], range(0))
    assert before.shape == after.shape == (0, 1, 64)
    assert counts["pairs"] == 0


def test_max_still_pairs_is_read_from_the_configuration():
    config, issues = check_config({
        "name": "t", "seed": 1, "split": SPLIT,
        "automata": [{"experiment": "experiments/brians_brain_random.json",
                      "simulations": 20, "steps": 5, "max_still_pairs": 2}],
    })
    assert issues == []
    assert config["automata"][0]["max_still_pairs"] == 2
