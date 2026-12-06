"""Tests for the agent format: formulas in agent mode, validation and loading of agent automata."""

import json

import numpy as np
import pytest

from cellab.conventions import PROJECT_ROOT
from cellab.expressions import (
    ExpressionError,
    ExpressionRuntimeError,
    agent_rule_formulas,
    agent_rule_random_parts,
    evaluate_for_agent,
    parse_expression,
)
from cellab.loader import load_automaton, load_files
from cellab.validator import validate_automaton

STATES = ["GRASS", "DIRT"]
TYPES = ["SHEEP", "WOLF"]


def agent_formula(text, expected=None, attributes=("energy",), parameters=("gain",)):
    return parse_expression(text, STATES, list(attributes), list(parameters), expected, agent_types=TYPES)


class View:
    """A fake agent surroundings: 3 GRASS cells, 2 SHEEP, 4 free cells ahead."""

    def count(self, state):
        return {"GRASS": 3, "DIRT": 5}[state]

    def near(self, agent_type):
        return {"SHEEP": 2, "WOLF": 0}[agent_type]

    def gap(self):
        return 4


def value(text, energy=5, rng=None):
    formula = agent_formula(text)
    return evaluate_for_agent(formula, {"energy": energy}, {"gain": 3},
                              rng or np.random.default_rng(0), View())


def read(path):
    with open(PROJECT_ROOT / path, encoding="utf-8") as file:
        return json.load(file)


def wolves_and_sheep():
    """A small agent automaton that uses most of the format."""
    return {
        "format_version": "2.0", "kind": "agents", "name": "Wolves and sheep",
        "states": [{"name": "FIELD", "symbol": "."}],
        "neighborhood": {"type": "moore"},
        "parameters": {"gain": 3, "birth": 0.1},
        "agent_types": [
            {"name": "SHEEP", "symbol": "s", "can_enter": ["FIELD"], "attributes": {}},
            {"name": "WOLF", "symbol": "w", "can_enter": ["FIELD"], "attributes": {"energy": 5}},
        ],
        "agent_order": "random",
        "agent_rules": [
            {"agent": "SHEEP", "when": {"expr": "random() < birth"}, "do": [{"spawn": "SHEEP"}]},
            {"agent": "SHEEP", "do": [{"move": "random_free"}]},
            {"agent": "WOLF", "when": {"expr": "energy <= 0"}, "do": [{"die": True}]},
            {"agent": "WOLF", "when": {"near": "SHEEP", "min": 1},
             "do": [{"eat": "SHEEP"}, {"set": {"energy": "energy + gain"}}]},
            {"agent": "WOLF", "do": [{"set": {"energy": "energy - 1"}},
                                     {"first_of": [{"move": "toward", "target": "SHEEP"},
                                                   {"move": "random_free"}]}]},
        ],
        "rules": [],
    }


# ---------- reading formulas in agent mode ----------

def test_near_and_gap_are_read_in_agent_mode():
    formula = agent_formula("near(SHEEP) > 0 and gap() >= 2", "bool")
    assert formula["type"] == "bool"
    assert formula["agent_types"] == ["SHEEP"]


def test_near_and_gap_are_refused_in_cell_formulas():
    with pytest.raises(ExpressionError, match="only be used in the formulas of agents"):
        parse_expression("near(SHEEP)", STATES, [], [])
    with pytest.raises(ExpressionError, match="only be used in the formulas of agents"):
        parse_expression("gap() + 1", STATES, [], [])


@pytest.mark.parametrize("text", ["sum(energy)", "avg(energy)", "min(energy)", "max(energy)",
                                  "count_where(energy > 1)"])
def test_neighbor_functions_are_refused_in_agent_formulas(text):
    with pytest.raises(ExpressionError, match="cannot be used in the formulas of agents"):
        agent_formula(text)


def test_near_needs_a_known_agent_type():
    with pytest.raises(ExpressionError) as error:
        agent_formula("near(FOX)")
    assert error.value.code == "UNKNOWN_AGENT_TYPE"
    with pytest.raises(ExpressionError, match="takes an agent type"):
        agent_formula("near(1)")


def test_gap_takes_no_argument():
    with pytest.raises(ExpressionError, match="takes 0 arguments"):
        agent_formula("gap(1)")


def test_cell_and_agent_formulas_are_remembered_separately():
    # the same text is correct for an agent and wrong for a cell
    assert agent_formula("gap()")["type"] == "number"
    with pytest.raises(ExpressionError):
        parse_expression("gap()", STATES, ["energy"], ["gain"])


# ---------- computing for one agent ----------

@pytest.mark.parametrize("text, expected", [
    ("energy + gain", 8),
    ("energy - 1", 4),
    ("floor(energy / 2)", 2),
    ("energy // 2 + energy % 2", 3),
    ("count(GRASS) * 10 + count(DIRT)", 35),
    ("near(SHEEP) + near(WOLF)", 2),
    ("gap()", 4),
    ("abs(1 - energy)", 4),
    ("-energy", -5),
    ("energy + (energy > 3)", 6),
])
def test_number_formulas(text, expected):
    assert value(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("energy >= 5", True),
    ("1 < energy < 5", False),
    ("near(SHEEP) >= 2 and not near(WOLF) > 0", True),
    ("energy == 0 or gap() == 4", True),
])
def test_condition_formulas(text, expected):
    assert value(text) is expected


def test_division_by_zero_only_where_it_is_used():
    with pytest.raises(ExpressionRuntimeError):
        value("energy / (energy - 5)")
    # the right part of "or" is not used when the left part is already true
    assert value("energy > 1 or 1 / (energy - 5) > 0") is True


def test_every_random_is_drawn_first_in_reading_order():
    reference = np.random.default_rng(42)
    first, _second, third = reference.random(), reference.random(), reference.random()
    # "or" stops after the first part, but both numbers are still drawn
    rng = np.random.default_rng(42)
    assert value("random() < 2 or random() < 0", rng=rng) is True
    assert rng.random() == third
    assert value("random() + 0 * random()", rng=np.random.default_rng(42)) == first


# ---------- helpers that list the formulas and the random parts of a rule ----------

def test_agent_rule_formulas_in_order():
    rule = {"agent": "WOLF", "when": {"all": [{"near": "SHEEP", "min": 1}, {"expr": "energy > 2"}]},
            "do": [{"set": {"energy": "energy - 1"}},
                   {"first_of": [{"move": "forward", "steps": "gap()"},
                                 [{"spawn": "WOLF", "attributes": {"energy": "energy / 2"}}]]}]}
    assert agent_rule_formulas(rule) == [("energy > 2", "bool"), ("energy - 1", "number"),
                                         ("gap()", "number"), ("energy / 2", "number")]


def test_agent_rule_random_parts():
    assert agent_rule_random_parts({"agent": "A", "do": [{"turn": "left"}, {"move": "forward"}]}) == []
    assert len(agent_rule_random_parts({"agent": "A", "do": [{"move": "random_free"}]})) == 1
    assert len(agent_rule_random_parts({"agent": "A", "do": [{"move": "anywhere"}]})) == 1
    assert len(agent_rule_random_parts({"agent": "A", "do": [{"first_of": [{"spawn": "A"}]}]})) == 1
    assert len(agent_rule_random_parts({"agent": "A", "when": {"expr": "random() < 0.5"},
                                        "do": [{"die": True}]})) == 1


# ---------- validation ----------

def test_agent_automata_are_valid():
    for name in ["langtons_ant", "falling_sand"]:
        assert validate_automaton(read(f"automata/{name}.json")) == [], name
    assert validate_automaton(wolves_and_sheep()) == []


def test_an_agents_automaton_needs_agent_types():
    raw = read("automata/langtons_ant.json")
    del raw["agent_types"]
    assert [issue["code"] for issue in validate_automaton(raw)] == ["SCHEMA"]


def test_a_state_that_no_agent_may_enter_is_an_obstacle_not_unused():
    # ROCK appears in no rule, but SAND cannot enter it, so it matters
    assert validate_automaton(read("automata/falling_sand.json")) == []


def test_unused_state_is_reported_for_agent_automata():
    raw = wolves_and_sheep()
    raw["states"].append({"name": "WATER", "symbol": "~"})
    for agent_type in raw["agent_types"]:
        agent_type["can_enter"] = "*"
    codes = [(issue["code"], issue["where"]) for issue in validate_automaton(raw)]
    assert ("UNUSED_STATE", "/states/1") in codes


def test_agent_symbol_must_differ_from_state_symbols():
    raw = read("automata/langtons_ant.json")
    raw["agent_types"][0]["symbol"] = "#"
    codes = [(issue["code"], issue["where"]) for issue in validate_automaton(raw)]
    assert ("DUPLICATE_SYMBOL", "/agent_types/0/symbol") in codes


def test_near_bounds_are_checked_like_count_bounds():
    raw = wolves_and_sheep()
    raw["agent_rules"][3]["when"] = {"near": "SHEEP", "min": 9}
    codes = [(issue["code"], issue["where"]) for issue in validate_automaton(raw)]
    assert ("IMPOSSIBLE_COUNT", "/agent_rules/3/when/min") in codes


# ---------- loading ----------

def test_loading_translates_agent_types_and_rules():
    result = load_files("experiments/langtons_ant_center.json")
    automaton = result["automaton"]
    assert automaton["agent_type_codes"] == {"ANT": 0}
    assert automaton["can_enter"] == {"ANT": [0, 1]}
    assert automaton["agent_defaults"] == {"ANT": {"direction": "N"}}
    first = automaton["compiled_agent_rules"][0]
    assert first["when"] == {"cell": [0]}
    assert first["do"] == [{"turn": "right"}, {"set_cell": 1}, {"move": "forward", "steps": "1"}]


def test_loading_gives_every_first_of_option_as_a_list():
    raw = read("automata/falling_sand.json")
    automaton = load_automaton(raw, {"world": {"rows": 3, "cols": 3, "boundary": "toroidal"}})
    options = automaton["compiled_agent_rules"][0]["do"][0]["first_of"]
    assert options == [[{"move": "S"}], [{"move": "SW"}], [{"move": "SE"}]]


def test_loading_replaces_parameters_in_near_bounds():
    raw = wolves_and_sheep()
    raw["parameters"]["crowd"] = 2
    raw["agent_rules"][3]["when"] = {"near": "SHEEP", "min": "crowd"}
    automaton = load_automaton(raw, {"world": {"rows": 3, "cols": 3, "boundary": "toroidal"}})
    assert automaton["compiled_agent_rules"][3]["when"] == {"near": "SHEEP", "min": 2}


def test_cells_automaton_has_empty_agent_fields():
    automaton = load_files("experiments/forest_fire_statement.json")["automaton"]
    assert automaton["compiled_agent_rules"] == []
    assert automaton["agent_type_codes"] == {}
