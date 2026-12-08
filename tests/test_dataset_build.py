"""Tests for building a dataset: running the simulations (cellab/dataset.py)."""

import numpy as np
import pytest

from cellab.dataset import read_config, simulate, simulation_rng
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
