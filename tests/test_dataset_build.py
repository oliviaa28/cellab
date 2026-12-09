"""Tests for building a dataset: one example, and the fake pieces used until the real ones are ready."""

import numpy as np
import pytest

from cellab.dataset import (
    BEHAVIOURS, MAX_STATES, RULE_DIM, example_rng, fake_encode_rule, fake_label_behaviour,
    make_example, random_proportions, read_config,
)
from cellab.simulation import step


@pytest.fixture(scope="module")
def small():
    config, issues = read_config("datasets/configs/small.json")
    assert issues == []
    return config


def _rule(config, name):
    for rule in config["rules"] + config["known"]:
        if rule["name"] == name:
            return rule
    raise KeyError(name)


# ---------------------------------------------------------------------------
# the random generator of an example
# ---------------------------------------------------------------------------

def test_the_same_example_gets_the_same_numbers():
    first = example_rng(1, "rule_000", 7).random(5)
    again = example_rng(1, "rule_000", 7).random(5)
    assert np.array_equal(first, again)


@pytest.mark.parametrize("other", [
    (2, "rule_000", 7),      # another configuration seed
    (1, "rule_001", 7),      # another rule
    (1, "rule_000", 8),      # another example
])
def test_anything_different_gives_other_numbers(other):
    first = example_rng(1, "rule_000", 7).random(5)
    assert not np.array_equal(first, example_rng(*other).random(5))


def test_random_proportions_add_up_to_one():
    proportions = random_proportions(["OFF", "FIRING", "DYING"], np.random.default_rng(0))
    assert list(proportions) == ["OFF", "FIRING", "DYING"]
    assert sum(proportions.values()) == pytest.approx(1.0)
    assert all(share >= 0 for share in proportions.values())


# ---------------------------------------------------------------------------
# one example
# ---------------------------------------------------------------------------

def test_an_example_has_the_right_shapes(small):
    example = make_example(_rule(small, "rule_000"), small, 0, fake_label_behaviour)
    assert example["grid"].shape == (16, 16)
    assert example["generations"].shape == (11, 16, 16)       # the initial state + 10 generations
    assert example["final_state"].shape == (16, 16)
    assert example["proportions"].shape == (MAX_STATES,)
    assert example["num_states"] == len(_rule(small, "rule_000")["states"])


def test_the_first_generation_is_the_initial_state(small):
    example = make_example(_rule(small, "rule_003"), small, 2, fake_label_behaviour)
    assert np.array_equal(example["generations"][0], example["grid"])


@pytest.mark.parametrize("name", ["rule_000", "rule_007", "brians_brain_random", "cyclic_random"])
def test_every_generation_is_one_engine_step_after_the_one_before(small, name):
    rule = _rule(small, name)
    grids = make_example(rule, small, 0, fake_label_behaviour)["generations"]
    for t in range(len(grids) - 1):
        state = {"cells": grids[t], "values": {}, "agents": [], "generation": t}
        after = step(rule["automaton"], state, np.random.default_rng(0))
        assert np.array_equal(after["cells"], grids[t + 1])


def test_the_same_example_is_made_again_exactly(small):
    rule = _rule(small, "rule_005")
    first = make_example(rule, small, 3, fake_label_behaviour)
    again = make_example(rule, small, 3, fake_label_behaviour)
    assert np.array_equal(first["generations"], again["generations"])
    assert np.array_equal(first["final_state"], again["final_state"])
    assert first["start_proportions"] == again["start_proportions"]


def test_examples_of_one_rule_start_differently(small):
    rule = _rule(small, "rule_005")
    first = make_example(rule, small, 0, fake_label_behaviour)
    second = make_example(rule, small, 1, fake_label_behaviour)
    assert not np.array_equal(first["grid"], second["grid"])
    assert first["start_proportions"] != second["start_proportions"]


def test_no_generations_kept(small):
    config = {**small, "generations": 0}
    example = make_example(_rule(small, "rule_000"), config, 0, fake_label_behaviour)
    assert example["generations"].shape == (1, 16, 16)


def test_the_label_is_turned_into_numbers(small):
    rule = _rule(small, "brians_brain_random")        # states OFF, FIRING, DYING (codes 0, 1, 2)
    seen = {}

    def label_behaviour(automaton, state, rng, limit):
        seen["state"], seen["limit"] = state, limit
        return {"behaviour": "stable", "start": 4, "length": 1,
                "proportions": {"DYING": 0.25, "OFF": 0.75},
                "final_state": np.zeros((16, 16), dtype=np.int64)}

    example = make_example(rule, small, 0, label_behaviour)
    assert seen["limit"] == 300
    assert np.array_equal(seen["state"]["cells"], example["grid"])   # the label is about the initial state
    assert example["behaviour"] == BEHAVIOURS.index("stable")
    assert (example["start"], example["length"]) == (4, 1)
    assert example["proportions"].tolist() == [0.75, 0.0, 0.25, 0.0]


def test_no_repetition_is_written_as_minus_one(small):
    def label_behaviour(automaton, state, rng, limit):
        return {"behaviour": "no_repeat", "start": None, "length": None,
                "proportions": {"OFF": 1.0}, "final_state": np.zeros((16, 16), dtype=np.int64)}

    example = make_example(_rule(small, "brians_brain_random"), small, 0, label_behaviour)
    assert example["behaviour"] == BEHAVIOURS.index("no_repeat")
    assert (example["start"], example["length"]) == (-1, -1)


# ---------------------------------------------------------------------------
# the fake pieces
# ---------------------------------------------------------------------------

def test_fake_encode_rule_has_the_right_length(small):
    vector = fake_encode_rule(_rule(small, "rule_000")["automaton"])
    assert vector.shape == (RULE_DIM,)
    assert vector.dtype == np.float32


@pytest.mark.parametrize("number", range(10))
def test_fake_label_behaviour_has_the_right_form(small, number):
    rule = _rule(small, "cyclic_random")
    example = make_example(rule, small, number, fake_label_behaviour)
    label = fake_label_behaviour(rule["automaton"], {"cells": example["grid"]}, np.random.default_rng(number), 300)

    assert set(label) == {"behaviour", "start", "length", "proportions", "final_state"}
    assert label["behaviour"] in BEHAVIOURS
    if label["behaviour"] == "no_repeat":
        assert label["start"] is None and label["length"] is None
    else:
        assert 0 <= label["start"] < 300
        assert (label["length"] == 1) == (label["behaviour"] == "stable")
    assert label["final_state"].shape == (16, 16)
    assert sum(label["proportions"].values()) == pytest.approx(1.0)
    counted = np.mean(label["final_state"] == rule["automaton"]["state_codes"]["S0"])
    assert label["proportions"]["S0"] == pytest.approx(counted)
