"""Tests for make_random_rules.py: the random rules of the D3 dataset."""

import json

import numpy as np
import pytest

import make_random_rules
from cellab.dataset import BEHAVIOURS
from make_random_rules import class_targets, make_rules, random_rule, rule_behaviour, rule_vector


def test_a_random_rule_is_moore_with_2_to_4_states_and_no_probabilities():
    rng = np.random.default_rng(0)
    for _ in range(20):
        raw = random_rule(rng)
        assert raw["neighborhood"] == {"type": "moore", "radius": 1}
        assert 2 <= len(raw["states"]) <= 4
        assert all("probability" not in rule for rule in raw["rules"])


def test_a_rule_outside_the_family_has_no_vector():
    raw = random_rule(np.random.default_rng(0))
    raw["rules"][0]["probability"] = 0.5
    assert rule_vector(raw) is None
    raw = random_rule(np.random.default_rng(0))
    raw["neighborhood"]["type"] = "von_neumann"
    assert rule_vector(raw) is None


def test_the_rules_are_different_and_always_the_same_for_a_seed():
    rules = make_rules(6, seed=3)
    vectors = [rule_vector(raw).tobytes() for raw in rules]
    assert len(set(vectors)) == 6
    assert make_rules(6, seed=3) == rules
    assert [raw["name"] for raw in rules] == [f"Random rule {n:04d}" for n in range(6)]


def test_the_same_rule_twice_is_kept_once(monkeypatch):
    same = random_rule(np.random.default_rng(1))
    other = random_rule(np.random.default_rng(2))
    given = iter([same, json.loads(json.dumps(same)), other])
    monkeypatch.setattr(make_random_rules, "random_rule", lambda rng: next(given))
    monkeypatch.setattr(make_random_rules, "rule_behaviour", lambda raw, seed, number: "stable")
    monkeypatch.setattr(make_random_rules, "class_targets", lambda count: {"stable": count})
    rules = make_rules(2, seed=0)
    assert [raw["rules"] for raw in rules] == [same["rules"], other["rules"]]


def test_a_third_of_each_class():
    assert class_targets(9) == {"stable": 3, "cycle": 3, "no_repeat": 3}
    assert class_targets(1000) == {"stable": 334, "cycle": 333, "no_repeat": 333}


def test_a_rule_of_a_full_class_is_thrown_away(monkeypatch):
    # the candidates come as stable, stable, cycle, no_repeat: the second stable is not needed
    classes = iter(["stable", "stable", "cycle", "no_repeat"])
    monkeypatch.setattr(make_random_rules, "rule_behaviour", lambda raw, seed, number: next(classes))
    rules = make_rules(3, seed=0)
    assert len(rules) == 3
    assert next(classes, None) is None


def test_the_behaviour_of_a_rule():
    raw = random_rule(np.random.default_rng(0))
    first = rule_behaviour(raw, seed=1, number=0)
    again = rule_behaviour(raw, seed=1, number=0)
    assert first in BEHAVIOURS
    assert again == first


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """The command writes into a temporary project folder."""
    monkeypatch.setattr(make_random_rules, "PROJECT_ROOT", tmp_path)
    return tmp_path


def test_the_command_writes_the_rules(folder, capsys):
    assert make_random_rules.main(["--count", "3", "--output", "rules"]) == 0
    files = sorted(path.name for path in (folder / "rules").iterdir())
    assert files == ["rule_0000.json", "rule_0001.json", "rule_0002.json"]
    assert "3 rules in rules" in capsys.readouterr().out


def test_the_command_does_not_replace_a_folder(folder, capsys):
    (folder / "rules").mkdir()
    assert make_random_rules.main(["--count", "3", "--output", "rules"]) == 1
    assert "already exists" in capsys.readouterr().out
    assert not any((folder / "rules").iterdir())


def test_the_command_stays_inside_the_project(folder, capsys):
    assert make_random_rules.main(["--count", "3", "--output", "../elsewhere"]) == 1
    assert "inside the project" in capsys.readouterr().out
    assert not (folder.parent / "elsewhere").exists()


def test_the_rules_can_be_used_by_the_dataset(folder):
    make_random_rules.main(["--count", "3", "--output", "rules"])
    raw = json.loads((folder / "rules" / "rule_0000.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "cells"
    assert rule_vector(raw) is not None

