"""Tests for building a dataset: the random numbers of every example."""

import numpy as np
import pytest

from cellab.dataset import simulation_rng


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
