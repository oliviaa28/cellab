"""Tests for the dataset configuration: schema/dataset.schema.json, cellab/dataset.check_config
and make_dataset.py."""

import json
from pathlib import Path

import pytest

import make_dataset
from cellab.conventions import PROJECT_ROOT
from cellab.dataset import check_config, describe, read_config, split_counts
from cellab.validator import has_errors


SPLIT = {"train": 0.7, "val": 0.15, "test": 0.15}

SAMPLE = "datasets/random_automata_sample"


def _config(*known, folder=SAMPLE, count=None, starts=2, **extra):
    random_automata = {"folder": folder, "starts": starts}
    if count is not None:
        random_automata["count"] = count
    config = {
        "name": "test", "seed": 1, "split": SPLIT,
        "world": {"rows": 8, "cols": 8}, "limit": 20,
        "random_automata": random_automata,
        "known": list(known),
    }
    return {**config, **extra}


def _known(experiment="experiments/brians_brain_random.json", starts=3, **extra):
    return {"experiment": experiment, "starts": starts, **extra}


def _codes(issues):
    return [issue["code"] for issue in issues]


def _project(tmp_path, rules):
    """A small project folder with the rules (file name -> automaton) in rules/."""
    folder = tmp_path / "rules"
    folder.mkdir()
    for name, raw in rules.items():
        (folder / name).write_text(json.dumps(raw), encoding="utf-8")
    return tmp_path


def _automaton(name):
    return json.loads((PROJECT_ROOT / "automata" / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# the configurations of the project
# ---------------------------------------------------------------------------

def test_the_small_configuration_is_valid():
    config, issues = read_config("datasets/configs/small.json")
    assert issues == []
    assert len(config["rules"]) == 20
    assert [rule["name"] for rule in config["known"]] == ["brians_brain_random", "cyclic_random"]


def test_a_rule_is_loaded_in_the_common_world():
    config, _ = check_config(_config(count=10))
    rule = config["rules"][0]
    assert rule["name"] == "rule_000"
    assert rule["automaton_path"] == f"{SAMPLE}/rule_000.json"
    assert rule["starts"] == 2
    assert rule["experiment"]["world"] == {"rows": 8, "cols": 8, "boundary": "toroidal"}
    assert rule["experiment"]["initial_state"]["cells"]["mode"] == "random"
    assert rule["automaton"]["state_codes"] == {name: code for code, name in enumerate(rule["states"])}


def test_count_takes_the_first_files_in_name_order():
    config, _ = check_config(_config(count=10))
    assert [rule["name"] for rule in config["rules"]] == [f"rule_{n:03d}" for n in range(10)]


def test_all_files_are_used_without_count():
    config, _ = check_config(_config())
    assert len(config["rules"]) == 20


def test_a_known_automaton_gets_the_common_world():
    # forest_fire_manual.json has a fixed boundary and another size
    config, issues = check_config(_config(_known("experiments/forest_fire_manual.json")))
    assert issues == []
    known = config["known"][0]
    assert known["name"] == "forest_fire_manual"
    assert known["automaton_path"] == "automata/forest_fire.json"
    assert known["automaton"]["world"]["boundary"] == "toroidal"
    assert known["experiment"]["world"] == {"rows": 8, "cols": 8, "boundary": "toroidal"}


def test_a_known_automaton_keeps_the_parameters_of_its_experiment():
    config, _ = check_config(_config(_known("experiments/crystal_growth_at_least_one.json")))
    assert config["known"][0]["automaton"]["parameters"]["max_neighbors"] == 8


def test_the_configuration_can_replace_parameters():
    entry = _known("experiments/crystal_growth_at_least_one.json", parameters={"max_neighbors": 3})
    config, _ = check_config(_config(entry))
    assert config["known"][0]["automaton"]["parameters"]["max_neighbors"] == 3


@pytest.mark.parametrize("experiment", [
    "experiments/brians_brain_random.json",
    "experiments/cyclic_random.json",
    "experiments/crystal_growth_center.json",
    "experiments/forest_fire_statement.json",
    "experiments/voter_random.json",
])
def test_the_known_automata_of_the_plan_can_be_used(experiment):
    config, issues = check_config(_config(_known(experiment)))
    assert issues == []
    assert config is not None


def test_generations_are_ten_if_missing():
    config, _ = check_config(_config())
    assert config["generations"] == 10


# ---------------------------------------------------------------------------
# splitting the rules
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("total, expected", [
    (1000, {"train": 700, "val": 150, "test": 150}),
    (20, {"train": 14, "val": 3, "test": 3}),
    (7, {"train": 5, "val": 1, "test": 1}),
])
def test_split_counts_use_whole_rules(total, expected):
    counts = split_counts(total, SPLIT)
    assert counts == expected
    assert sum(counts.values()) == total


def test_the_split_must_add_up_to_one():
    config, issues = check_config(_config(split={"train": 0.5, "val": 0.2, "test": 0.2}))
    assert config is None
    assert _codes(issues) == ["SPLIT"]


def test_every_part_needs_at_least_one_rule():
    config, issues = check_config(_config(count=3))
    assert config is None
    assert _codes(issues) == ["TOO_FEW_RULES"]
    assert "val, test" in issues[0]["message"]


# ---------------------------------------------------------------------------
# form (schema)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("change", [
    {"name": "has spaces"},
    {"seed": -1},
    {"world": {"rows": 2, "cols": 8}},
    {"world": {"rows": 8}},
    {"world": {"rows": 8, "cols": 8, "boundary": "fixed"}},
    {"limit": 0},
    {"generations": 101},
    {"random_automata": {"folder": SAMPLE}},
    {"random_automata": {"folder": SAMPLE, "starts": 2, "count": 0}},
    {"known": [{"experiment": "experiments/cyclic_random.json"}]},
    {"extra": 1},
])
def test_wrong_form_is_reported_by_the_schema(change):
    config, issues = check_config({**_config(), **change})
    assert config is None
    assert "SCHEMA" in _codes(issues)


def test_more_generations_kept_than_simulated():
    config, issues = check_config(_config(limit=5, generations=6))
    assert config is None
    assert _codes(issues) == ["TOO_MANY_GENERATIONS"]


# ---------------------------------------------------------------------------
# the folder of random rules
# ---------------------------------------------------------------------------

def test_a_missing_folder():
    config, issues = check_config(_config(folder="datasets/missing"))
    assert config is None
    assert _codes(issues) == ["RANDOM_AUTOMATA_FOLDER"]
    assert issues[0]["where"] == "/random_automata/folder"


def test_a_folder_outside_the_project_is_refused():
    config, issues = check_config(_config(folder="../outside"))
    assert config is None
    assert _codes(issues) == ["PATH_OUTSIDE_PROJECT"]


def test_an_empty_folder(tmp_path):
    config, issues = check_config(_config(folder="rules"), project_root=_project(tmp_path, {}))
    assert config is None
    assert _codes(issues) == ["NOT_ENOUGH_AUTOMATA"]


def test_count_larger_than_the_folder():
    config, issues = check_config(_config(count=21))
    assert config is None
    assert _codes(issues) == ["NOT_ENOUGH_AUTOMATA"]
    assert "20 automaton files, 21 are needed" in issues[0]["message"]


def test_a_rule_outside_the_family_is_named(tmp_path):
    rules = {f"rule_{n}.json": _automaton("brians_brain.json") for n in range(6)}
    rules["rule_6.json"] = _automaton("epidemic.json")        # 5 states
    config, issues = check_config(_config(folder="rules"), project_root=_project(tmp_path, rules))
    assert config is None
    assert _codes(issues) == ["NOT_IN_FAMILY"]
    assert issues[0]["message"].startswith("rules/rule_6.json")
    assert "5 states" in issues[0]["message"]


def test_a_wrong_rule_file_is_named(tmp_path):
    broken = _automaton("brians_brain.json")
    broken["rules"][0]["to"] = "PURPLE"
    rules = {f"rule_{n}.json": _automaton("brians_brain.json") for n in range(6)}
    rules["rule_6.json"] = broken
    config, issues = check_config(_config(folder="rules"), project_root=_project(tmp_path, rules))
    assert config is None
    assert all(issue["message"].startswith("rules/rule_6.json") for issue in issues)


# ---------------------------------------------------------------------------
# the known automata
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("experiment, reason", [
    ("experiments/forest_fire_stochastic_random.json", "random rules"),
    ("experiments/rule_30_random.json", "Moore neighborhood"),
    ("experiments/langtons_ant_center.json", "agents"),
    ("experiments/epidemic_center.json", "5 states"),
    ("experiments/sandpile_center.json", "variables"),
])
def test_automata_outside_the_family_are_refused(experiment, reason):
    config, issues = check_config(_config(_known(experiment)))
    assert config is None
    assert _codes(issues) == ["NOT_IN_FAMILY"]
    assert issues[0]["where"] == "/known/0/experiment"
    assert reason in issues[0]["message"]


def test_a_missing_experiment_file():
    config, issues = check_config(_config(_known("experiments/missing.json")))
    assert config is None
    assert issues[0]["where"] == "/known/0/experiment"
    assert "missing.json" in issues[0]["message"]


def test_wrong_parameters_point_to_the_entry():
    config, issues = check_config(_config(_known(parameters={"unknown": 1})))
    assert config is None
    assert _codes(issues) == ["UNKNOWN_PARAMETER"]
    assert issues[0]["where"] == "/known/0/experiment"


def test_the_same_experiment_twice():
    config, issues = check_config(_config(_known(), _known()))
    assert config is None
    assert _codes(issues) == ["DUPLICATE_EXPERIMENT"]
    assert issues[0]["where"] == "/known/1/experiment"


def test_known_automata_are_optional():
    raw = _config()
    del raw["known"]
    config, issues = check_config(raw)
    assert issues == []
    assert config["known"] == []


def test_all_problems_are_reported_at_once():
    config, issues = check_config(_config(
        _known("experiments/missing.json"),
        _known("experiments/rule_30_random.json"),
        count=3,
    ))
    assert config is None
    assert set(_codes(issues)) == {"TOO_FEW_RULES", "SCHEMA", "NOT_IN_FAMILY"}


def test_read_config_reports_a_missing_file():
    config, issues = read_config("datasets/configs/missing.json")
    assert config is None
    assert "does not exist" in issues[0]["message"]


# ---------------------------------------------------------------------------
# what the configuration holds, and the command
# ---------------------------------------------------------------------------

def test_describe_counts_the_examples():
    config, _ = read_config("datasets/configs/small.json")
    text = "\n".join(describe(config))
    assert "16 x 16" in text
    assert "train / val / test: 14 / 3 / 3" in text
    assert "-> 100 examples" in text
    assert "brians_brain_random (10), cyclic_random (10) -> 20 examples" in text


def test_the_command_shows_the_small_configuration(capsys):
    assert make_dataset.main(["datasets/configs/small.json", "--check"]) == 0
    assert "random rules: 20" in capsys.readouterr().out


def test_the_command_stops_on_a_wrong_configuration(capsys):
    assert make_dataset.main(["datasets/configs/missing.json"]) == 1
    out = capsys.readouterr().out
    assert "does not exist" in out
    assert "Nothing was generated." in out


def test_the_main_configuration_is_valid():
    raw = json.loads(Path(PROJECT_ROOT, "datasets/configs/main.json").read_text(encoding="utf-8"))
    assert raw["random_automata"]["count"] == 1000
    # the 1000 rules are added later in datasets/random_automata; the sample folder stands in for them
    raw["random_automata"] = {"folder": "datasets/random_automata_sample", "starts": 5}
    config, issues = check_config(raw)
    assert not has_errors(issues), issues
    assert [rule["name"] for rule in config["known"]] == [
        "brians_brain_random", "cyclic_random", "crystal_growth_center", "forest_fire_statement", "voter_random"]
    assert all(rule["starts"] == 100 for rule in config["known"])
