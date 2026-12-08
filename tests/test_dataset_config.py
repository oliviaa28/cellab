"""Tests for the dataset configuration: schema/dataset.schema.json and cellab/dataset.check_config."""

import json

import pytest

from cellab.dataset import check_config, read_config, split_counts


SPLIT = {"train": 0.7, "val": 0.15, "test": 0.15}


def _config(*entries, split=SPLIT, **extra):
    return {"name": "test", "seed": 1, "split": split, "automata": list(entries), **extra}


def _entry(experiment="experiments/brians_brain_random.json", simulations=20, steps=5, **extra):
    return {"experiment": experiment, "simulations": simulations, "steps": steps, **extra}


def _codes(issues):
    return [issue["code"] for issue in issues]


# ---------------------------------------------------------------------------
# the configurations of the project
# ---------------------------------------------------------------------------

def test_the_small_configuration_is_valid():
    config, issues = read_config("datasets/configs/small.json")
    assert issues == []
    assert config is not None
    assert len(config["automata"]) == 2


def test_an_entry_holds_the_loaded_automaton_and_experiment():
    config, _ = check_config(_config(_entry(steps=12, world={"rows": 20, "cols": 30})))
    entry = config["automata"][0]
    assert entry["folder"] == "brians_brain_random"
    assert entry["steps"] == 12
    assert entry["raw_experiment"]["generations"] == 12
    assert entry["raw_experiment"]["world"]["rows"] == 20
    assert entry["raw_experiment"]["world"]["cols"] == 30
    assert entry["raw_experiment"]["world"]["boundary"] == "toroidal"   # kept from the experiment
    assert entry["automaton"]["name"] == "Brian's Brain"


def test_the_experiment_file_is_not_changed():
    with open("experiments/brians_brain_random.json", encoding="utf-8") as file:
        before = json.load(file)
    check_config(_config(_entry(world={"rows": 7})))
    with open("experiments/brians_brain_random.json", encoding="utf-8") as file:
        assert json.load(file) == before


def test_parameters_can_be_replaced():
    entry = _entry("experiments/forest_fire_stochastic_random.json", parameters={"p": 0.2})
    config, issues = check_config(_config(entry))
    assert issues == []
    assert config["automata"][0]["automaton"]["parameters"]["p"] == 0.2


# ---------------------------------------------------------------------------
# split
# ---------------------------------------------------------------------------

def test_split_counts_use_whole_simulations():
    assert split_counts(200, SPLIT) == {"train": 140, "val": 30, "test": 30}
    for simulations in (7, 10, 33, 101):
        assert sum(split_counts(simulations, SPLIT).values()) == simulations


def test_the_split_must_add_up_to_one():
    config, issues = check_config(_config(_entry(), split={"train": 0.8, "val": 0.15, "test": 0.15}))
    assert config is None
    assert _codes(issues) == ["SPLIT"]
    assert issues[0]["where"] == "/split"


def test_every_part_needs_at_least_one_simulation():
    config, issues = check_config(_config(_entry(simulations=3)))
    assert config is None
    assert _codes(issues) == ["TOO_FEW_SIMULATIONS"]
    assert issues[0]["where"] == "/automata/0/simulations"


# ---------------------------------------------------------------------------
# form (schema)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("change", [
    {"name": "has spaces"},
    {"seed": -1},
    {"automata": []},
    {"extra": 1},
    {"split": {"train": 1.0, "val": 0, "test": 0}},
])
def test_wrong_form_is_reported_by_the_schema(change):
    config, issues = check_config({**_config(_entry()), **change})
    assert config is None
    assert "SCHEMA" in _codes(issues)


@pytest.mark.parametrize("entry", [
    _entry(simulations=0),
    _entry(steps=0),
    _entry(world={"rows": 0}),
    _entry(world={"depth": 3}),
    _entry(jump=True),
])
def test_wrong_entries_are_reported_by_the_schema(entry):
    config, issues = check_config(_config(entry))
    assert config is None
    assert set(_codes(issues)) == {"SCHEMA"}
    assert issues[0]["where"].startswith("/automata/0")


# ---------------------------------------------------------------------------
# the experiments the entries point to
# ---------------------------------------------------------------------------

def test_a_missing_experiment_file():
    config, issues = check_config(_config(_entry("experiments/missing.json")))
    assert config is None
    assert issues[0]["where"] == "/automata/0/experiment"
    assert "missing.json" in issues[0]["message"]


def test_a_path_outside_the_project_is_refused():
    config, issues = check_config(_config(_entry("../outside.json")))
    assert config is None
    assert "inside the project folder" in issues[0]["message"]


def test_automata_with_agents_are_refused():
    config, issues = check_config(_config(_entry("experiments/langtons_ant_center.json")))
    assert config is None
    assert _codes(issues) == ["AGENTS_NOT_SUPPORTED"]


def test_a_deterministic_automaton_needs_a_random_start():
    config, issues = check_config(_config(_entry("experiments/rule_30_center.json")))
    assert config is None
    assert _codes(issues) == ["SAME_START"]
    assert "identical" in issues[0]["message"]


def test_errors_inside_the_experiment_point_to_the_entry():
    entry = _entry("experiments/forest_fire_stochastic_random.json", parameters={"unknown": 1})
    config, issues = check_config(_config(entry))
    assert config is None
    assert _codes(issues) == ["UNKNOWN_PARAMETER"]
    assert issues[0]["where"] == "/automata/0/experiment"
    assert "/parameters/unknown" in issues[0]["message"]


def test_the_same_experiment_twice():
    config, issues = check_config(_config(_entry(), _entry()))
    assert config is None
    assert _codes(issues) == ["DUPLICATE_EXPERIMENT"]
    assert issues[0]["where"] == "/automata/1/experiment"


def test_all_problems_are_reported_at_once():
    config, issues = check_config(_config(
        _entry(simulations=3),
        _entry("experiments/missing.json"),
        _entry("experiments/langtons_ant_center.json"),
    ))
    assert config is None
    assert set(_codes(issues)) == {"TOO_FEW_SIMULATIONS", "SCHEMA", "AGENTS_NOT_SUPPORTED"}


def test_read_config_reports_a_missing_file():
    config, issues = read_config("datasets/configs/missing.json")
    assert config is None
    assert "does not exist" in issues[0]["message"]
