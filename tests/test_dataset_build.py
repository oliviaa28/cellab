"""Tests for building a dataset: simulations, pairs, the dataset folders and make_dataset.py."""

import json
import shutil

import numpy as np
import pytest

import make_dataset
from cellab.dataset import (
    build_dataset, check_config, collect_pairs, config_fingerprint, load_info, load_pairs, load_split,
    pairs_of, read_config, simulate, simulation_rng, split_simulations,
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


# ---------------------------------------------------------------------------
# the dataset folders
# ---------------------------------------------------------------------------

TINY = {
    "name": "tiny", "seed": 5, "split": SPLIT,
    "automata": [
        {"experiment": "experiments/rule_30_random.json", "simulations": 7, "steps": 6, "world": {"cols": 16}},
        {"experiment": "experiments/brians_brain_random.json", "simulations": 7, "steps": 6,
         "world": {"rows": 8, "cols": 8}},
    ],
}


@pytest.fixture
def tiny():
    config, issues = check_config(TINY)
    assert issues == []
    return config


def test_build_writes_one_folder_per_automaton(tiny, tmp_path):
    target = build_dataset(tiny, tmp_path)
    assert target == tmp_path / "tiny"
    assert json.loads((target / "config.json").read_text(encoding="utf-8")) == TINY
    for folder in ("rule_30_random", "brians_brain_random"):
        for name in ("info.json", "train.npz", "val.npz", "test.npz"):
            assert (target / folder / name).is_file()


def test_the_written_data_can_be_read_with_load_split(tiny, tmp_path):
    target = build_dataset(tiny, tmp_path)
    X, Y, info = load_split(target / "brians_brain_random", "train")
    assert X.shape == (30, 3, 8, 8)          # 5 train simulations x 6 pairs, 3 states, 8 x 8
    assert Y.shape == (30, 8, 8)
    assert info["num_states"] == 3


def test_info_describes_the_data(tiny, tmp_path):
    target = build_dataset(tiny, tmp_path)
    info = load_info(target / "rule_30_random")
    assert info["automaton"] == "Rule 30"
    assert info["states"] == ["OFF", "ON"]                    # in code order
    assert info["boundary"] == "toroidal"
    assert info["outside_code"] is None
    assert info["neighborhood"] == "1d"
    assert (info["rows"], info["cols"]) == (1, 16)
    assert info["simulations"] == {"train": [0, 5], "val": [5, 6], "test": [6, 7]}
    assert info["counts"]["train"] == {"simulations": 5, "pairs": 30, "still_pairs_left_out": 0}
    assert info["seed"] == 5
    assert info["config_fingerprint"] == config_fingerprint(TINY)


def test_the_test_pairs_come_from_the_test_simulations(tiny, tmp_path):
    target = build_dataset(tiny, tmp_path)
    entry = tiny["automata"][1]
    before, after = load_pairs(target / "brians_brain_random", "test")
    grids = simulate(entry, tiny["seed"], 6)                  # simulation 6 is the only test one
    assert np.array_equal(before, grids[:-1])
    assert np.array_equal(after, grids[1:])


def test_the_same_configuration_gives_the_same_data(tiny, tmp_path):
    first = build_dataset(tiny, tmp_path / "first")
    second = build_dataset(tiny, tmp_path / "second")
    for folder in ("rule_30_random", "brians_brain_random"):
        assert load_info(first / folder) == load_info(second / folder)
        for part in ("train", "val", "test"):
            for a, b in zip(load_pairs(first / folder, part), load_pairs(second / folder, part)):
                assert np.array_equal(a, b)


def test_another_seed_gives_other_data(tmp_path):
    config, _ = check_config({**TINY, "seed": 6})
    other = build_dataset(config, tmp_path / "other")
    same, _ = check_config(TINY)
    first = build_dataset(same, tmp_path / "first")
    a, _ = load_pairs(first / "brians_brain_random", "train")
    b, _ = load_pairs(other / "brians_brain_random", "train")
    assert not np.array_equal(a, b)


def test_an_existing_dataset_is_not_replaced_by_mistake(tiny, tmp_path):
    build_dataset(tiny, tmp_path)
    with pytest.raises(FileExistsError, match="already exists"):
        build_dataset(tiny, tmp_path)


def test_overwrite_replaces_the_whole_dataset(tiny, tmp_path):
    target = build_dataset(tiny, tmp_path)
    (target / "old_automaton").mkdir()                       # left from an older configuration
    build_dataset(tiny, tmp_path, overwrite=True)
    assert not (target / "old_automaton").exists()
    assert (target / "rule_30_random" / "info.json").is_file()


def test_a_fixed_boundary_is_written_with_its_outside_state(tmp_path):
    project = tmp_path / "project"
    (project / "automata").mkdir(parents=True)
    (project / "experiments").mkdir()
    shutil.copy("automata/brians_brain.json", project / "automata")
    experiment = {
        "format_version": "2.0",
        "automaton": "automata/brians_brain.json",
        "world": {"rows": 6, "cols": 6, "boundary": "fixed", "outside": {"state": "OFF"}},
        "initial_state": {"cells": {"mode": "random", "proportions": {"FIRING": 0.3, "OFF": 0.7}}},
        "generations": 5, "storage": {"mode": "all"}, "seed": 1,
    }
    (project / "experiments" / "fixed.json").write_text(json.dumps(experiment), encoding="utf-8")
    config, issues = check_config({
        "name": "fixed", "seed": 1, "split": SPLIT,
        "automata": [{"experiment": "experiments/fixed.json", "simulations": 7, "steps": 3}],
    }, project_root=project)
    assert issues == []
    info = load_info(build_dataset(config, tmp_path / "out") / "fixed")
    assert info["boundary"] == "fixed"
    assert info["states"][info["outside_code"]] == "OFF"


# ---------------------------------------------------------------------------
# the command
# ---------------------------------------------------------------------------

def test_the_command_builds_the_small_dataset(tmp_path, capsys):
    assert make_dataset.main(["datasets/configs/small.json", "--output", str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    assert "rule_30_random" in printed
    assert "420 / 90 / 90" in printed
    assert (tmp_path / "small" / "brians_brain_random" / "train.npz").is_file()


def test_the_command_stops_on_a_wrong_configuration(tmp_path, capsys):
    assert make_dataset.main(["datasets/configs/missing.json", "--output", str(tmp_path)]) == 1
    assert "Nothing was generated" in capsys.readouterr().out
    assert not any(tmp_path.iterdir())


def test_the_command_asks_before_replacing(tmp_path, capsys):
    arguments = ["datasets/configs/small.json", "--output", str(tmp_path)]
    assert make_dataset.main(arguments) == 0
    assert make_dataset.main(arguments) == 1
    assert "--overwrite" in capsys.readouterr().out
    assert make_dataset.main(arguments + ["--overwrite"]) == 0
