"""Tests for cellab.engine_agents: every condition and action, on small worlds computed by hand."""

import copy
import json

import numpy as np
import pytest

from cellab.conventions import PROJECT_ROOT
from cellab.engine_agents import step_agents
from cellab.loader import load_automaton
from cellab.validator import validate_automaton


def automaton(agent_types, agent_rules, states=("EMPTY", "WALL"), order="fixed",
              boundary="toroidal", rules=(), parameters=None, neighborhood="moore"):
    raw = {
        "format_version": "2.0", "kind": "agents", "name": "test",
        "states": [{"name": name, "symbol": ".#~"[i]} for i, name in enumerate(states)],
        "neighborhood": {"type": neighborhood},
        "parameters": parameters or {},
        "agent_types": agent_types, "agent_order": order, "agent_rules": agent_rules,
        "rules": list(rules),
    }
    errors = [issue for issue in validate_automaton(raw) if issue["level"] == "error"]
    assert errors == [], errors
    world = {"rows": 5, "cols": 5, "boundary": boundary}
    if boundary == "fixed":
        world["outside"] = {"state": states[-1]}
    return load_automaton(raw, {"world": world})


def walker(attributes=None, can_enter=("EMPTY",), name="A", symbol="a"):
    return {"name": name, "symbol": symbol, "can_enter": list(can_enter),
            "attributes": {"direction": "N"} if attributes is None else attributes}


def state(agents, cells=None):
    if cells is None:
        cells = np.zeros((5, 5), dtype=np.int64)
    full = []
    for index, (row, col, attributes) in enumerate(agents):
        agent_type = attributes.pop("type", "A")
        full.append({"id": index, "type": agent_type, "row": row, "col": col, "attributes": attributes})
    return {"cells": np.asarray(cells, dtype=np.int64), "values": {}, "agents": full,
            "generation": 0, "next_agent_id": len(full)}


def positions(result):
    return [(agent["id"], agent["row"], agent["col"]) for agent in result["agents"]]


def one_step(aut, start, seed=0):
    return step_agents(aut, start, np.random.default_rng(seed))


# ---------- turning and moving forward ----------

@pytest.mark.parametrize("turn, expected", [("right", "E"), ("left", "W"), ("back", "S")])
def test_turn(turn, expected):
    aut = automaton([walker()], [{"agent": "A", "do": [{"turn": turn}]}])
    result = one_step(aut, state([(2, 2, {"direction": "N"})]))
    assert result["agents"][0]["attributes"]["direction"] == expected


def test_turning_right_four_times_comes_back():
    aut = automaton([walker()], [{"agent": "A", "do": [{"turn": "right"}]}])
    current = state([(2, 2, {"direction": "NE"})])
    seen = []
    for _ in range(4):
        current = one_step(aut, current)
        seen.append(current["agents"][0]["attributes"]["direction"])
    assert seen == ["SE", "SW", "NW", "NE"]


def test_move_forward_and_wrap_around_a_toroidal_grid():
    aut = automaton([walker()], [{"agent": "A", "do": [{"move": "forward"}]}])
    result = one_step(aut, state([(0, 3, {"direction": "N"})]))
    assert positions(result) == [(0, 4, 3)]


def test_move_forward_is_blocked_by_the_fixed_border():
    aut = automaton([walker()], [{"agent": "A", "do": [{"move": "forward"}]}], boundary="fixed")
    result = one_step(aut, state([(0, 3, {"direction": "N"})]))
    assert positions(result) == [(0, 0, 3)]


def test_move_forward_is_blocked_by_a_cell_it_cannot_enter_and_by_another_agent():
    aut = automaton([walker()], [{"agent": "A", "do": [{"move": "forward"}]}])
    cells = np.zeros((5, 5)); cells[1, 0] = 1        # a WALL above agent 0
    start = state([(2, 0, {"direction": "N"}), (2, 2, {"direction": "E"}), (2, 3, {"direction": "N"})], cells)
    result = one_step(aut, start)
    # agent 0: wall; agent 1: agent 2 is in front (agent 2 has not moved yet); agent 2: moves up
    assert positions(result) == [(0, 2, 0), (1, 2, 2), (2, 1, 3)]


def test_move_forward_several_steps_stops_before_an_obstacle():
    aut = automaton([walker({"direction": "E", "speed": 3})],
                    [{"agent": "A", "do": [{"move": "forward", "steps": "speed"}]}])
    cells = np.zeros((5, 5)); cells[0, 3] = 1
    result = one_step(aut, state([(0, 0, {"direction": "E", "speed": 3}),
                                  (2, 0, {"direction": "E", "speed": 3})], cells))
    assert positions(result) == [(0, 0, 2), (1, 2, 3)]


def test_ahead_condition():
    rules = [{"agent": "A", "when": {"ahead": "free"}, "do": [{"move": "forward"}]},
             {"agent": "A", "when": {"ahead": "WALL"}, "do": [{"turn": "back"}]}]
    aut = automaton([walker()], rules)
    cells = np.zeros((5, 5)); cells[1, 0] = 1
    result = one_step(aut, state([(2, 0, {"direction": "N"}), (2, 3, {"direction": "N"})], cells))
    assert result["agents"][0]["attributes"]["direction"] == "S"
    assert positions(result)[1] == (1, 1, 3)


# ---------- choosing among actions, order of the agents ----------

def test_falling_sand_first_of():
    sand = walker({}, name="SAND", symbol="s")
    rule = {"agent": "SAND", "do": [{"first_of": [{"move": "S"}, {"move": "SW"}, {"move": "SE"}]}]}
    aut = automaton([sand], [rule], order="bottom_up", boundary="fixed")
    cells = np.zeros((5, 5)); cells[4, 2] = 1      # rock under the sand
    start = state([(3, 2, {"type": "SAND"})], cells)
    assert positions(one_step(aut, start)) == [(0, 4, 1)]       # S blocked, SW free


def test_bottom_up_lets_a_column_of_sand_fall_together():
    sand = walker({}, name="SAND", symbol="s")
    aut = automaton([sand], [{"agent": "SAND", "do": [{"move": "S"}]}], order="bottom_up", boundary="fixed")
    start = state([(0, 1, {"type": "SAND"}), (1, 1, {"type": "SAND"})])
    assert positions(one_step(aut, start)) == [(0, 1, 1), (1, 2, 1)]
    aut_fixed = automaton([sand], [{"agent": "SAND", "do": [{"move": "S"}]}], order="fixed", boundary="fixed")
    # by id, agent 0 acts first and is still blocked by agent 1
    assert positions(one_step(aut_fixed, start)) == [(0, 0, 1), (1, 2, 1)]


def test_random_order_is_the_same_for_the_same_seed():
    aut = automaton([walker({})], [{"agent": "A", "do": [{"move": "random_free"}]}], order="random")
    start = state([(r, c, {}) for r in range(3) for c in range(3)])
    first = positions(one_step(aut, start, seed=7))
    second = positions(one_step(aut, start, seed=7))
    assert first == second


def test_only_the_first_rule_whose_condition_holds_is_used():
    rules = [{"agent": "A", "when": {"cell": "WALL"}, "do": [{"turn": "left"}]},
             {"agent": "A", "do": [{"turn": "right"}]},
             {"agent": "A", "do": [{"turn": "right"}]}]
    aut = automaton([walker(can_enter=("EMPTY", "WALL"))], rules)
    cells = np.zeros((5, 5)); cells[0, 0] = 1
    result = one_step(aut, state([(0, 0, {"direction": "N"}), (1, 1, {"direction": "N"})], cells))
    assert [agent["attributes"]["direction"] for agent in result["agents"]] == ["W", "E"]


# ---------- the other actions ----------

def test_set_is_sequential():
    aut = automaton([walker({"x": 1, "y": 0})], [{"agent": "A", "do": [{"set": {"x": "x + 1", "y": "x * 10"}}]}])
    result = one_step(aut, state([(0, 0, {"x": 1, "y": 0})]))
    assert result["agents"][0]["attributes"] == {"x": 2, "y": 20}


def test_set_cell_is_seen_by_the_next_agents():
    rules = [{"agent": "A", "when": {"ahead": "WALL"}, "do": [{"turn": "back"}]},
             {"agent": "A", "do": [{"set_cell": "WALL"}, {"move": "forward"}]}]
    aut = automaton([walker(can_enter=("EMPTY", "WALL"))], rules)
    result = one_step(aut, state([(0, 1, {"direction": "E"}), (0, 0, {"direction": "E"})]))
    # agent 0 paints (0, 1) and moves to (0, 2); agent 1 already sees the wall in front of it
    assert result["cells"][0, 1] == 1
    assert positions(result) == [(0, 0, 2), (1, 0, 0)]
    assert result["agents"][1]["attributes"]["direction"] == "W"


def test_eat_and_the_eaten_agent_does_not_act():
    wolf = walker({}, name="WOLF", symbol="w")
    sheep = walker({}, name="SHEEP", symbol="s")
    rules = [{"agent": "WOLF", "do": [{"eat": "SHEEP"}]},
             {"agent": "SHEEP", "do": [{"move": "N"}]}]
    aut = automaton([wolf, sheep], rules)
    start = state([(2, 2, {"type": "WOLF"}), (2, 3, {"type": "SHEEP"}), (4, 4, {"type": "SHEEP"})])
    assert positions(one_step(aut, start)) == [(0, 2, 2), (2, 3, 4)]


def test_spawn_gets_a_new_id_and_acts_from_the_next_step():
    rules = [{"agent": "A", "do": [{"spawn": "A", "attributes": {"energy": "energy / 2"}}, {"move": "N"}]}]
    aut = automaton([walker({"energy": 10})], rules)
    result = one_step(aut, state([(2, 2, {"energy": 10})]))
    assert result["next_agent_id"] == 2
    child = result["agents"][1]
    assert child["id"] == 1
    assert child["attributes"] == {"energy": 5}
    assert max(abs(child["row"] - 2), abs(child["col"] - 2)) == 1
    assert len(one_step(aut, result)["agents"]) == 4


def test_die_stops_the_other_actions_and_ids_are_not_reused():
    rules = [{"agent": "A", "when": {"expr": "energy <= 0"}, "do": [{"die": True}, {"set_cell": "WALL"}]},
             {"agent": "A", "do": [{"set": {"energy": "energy - 1"}}]}]
    aut = automaton([walker({"energy": 1})], rules)
    start = state([(0, 0, {"energy": 0}), (1, 1, {"energy": 3})])
    result = one_step(aut, start)
    assert positions(result) == [(1, 1, 1)]
    assert result["cells"][0, 0] == 0
    assert result["next_agent_id"] == 2


def test_near_condition_counts_agents_of_a_type_around():
    rules = [{"agent": "A", "when": {"near": "A", "min": 2}, "do": [{"set": {"crowd": "1"}}]}]
    aut = automaton([walker({"crowd": 0})], rules)
    start = state([(0, 0, {"crowd": 0}), (0, 1, {"crowd": 0}), (1, 1, {"crowd": 0}), (4, 4, {"crowd": 0})])
    # (4, 4) is next to (0, 0) on a toroidal grid
    crowd = [agent["attributes"]["crowd"] for agent in one_step(aut, start)["agents"]]
    assert crowd == [1, 1, 1, 0]


def test_move_anywhere_goes_to_a_free_cell():
    aut = automaton([walker({})], [{"agent": "A", "do": [{"move": "anywhere"}]}])
    cells = np.ones((5, 5)); cells[4, 4] = 0
    result = one_step(aut, state([(0, 0, {})], cells))
    assert positions(result) == [(0, 4, 4)]


def test_move_toward_gets_closer_or_stays():
    wolf = walker({}, name="WOLF", symbol="w")
    sheep = walker({}, name="SHEEP", symbol="s")
    rules = [{"agent": "WOLF", "do": [{"move": "toward", "target": "SHEEP"}]}]
    aut = automaton([wolf, sheep], rules, boundary="fixed")
    result = one_step(aut, state([(0, 0, {"type": "WOLF"}), (3, 3, {"type": "SHEEP"})]))
    assert positions(result)[0] == (0, 1, 1)
    # already next to the sheep: no cell is closer, so it does not move
    result = one_step(aut, state([(2, 2, {"type": "WOLF"}), (3, 3, {"type": "SHEEP"})]))
    assert positions(result)[0] == (0, 2, 2)


def test_formulas_see_count_gap_and_parameters():
    rules = [{"agent": "A", "do": [{"set": {"x": "count(WALL) * 10 + gap() + bonus"}}]}]
    aut = automaton([walker({"direction": "E", "x": 0})], rules, parameters={"bonus": 100})
    cells = np.zeros((5, 5)); cells[0, 4] = 1; cells[1, 1] = 1
    result = one_step(aut, state([(0, 0, {"direction": "E", "x": 0})], cells))
    # walls around (0, 0) on a torus: (0, 4) and (1, 1); free ahead: (0, 1), (0, 2), (0, 3)
    assert result["agents"][0]["attributes"]["x"] == 123


# ---------- the step as a whole ----------

def test_the_input_state_is_not_changed():
    aut = automaton([walker()], [{"agent": "A", "do": [{"turn": "right"}, {"set_cell": "WALL"}, {"move": "forward"}]}])
    start = state([(2, 2, {"direction": "N"})])
    before = copy.deepcopy(start)
    result = one_step(aut, start)
    assert np.array_equal(start["cells"], before["cells"])
    assert start["agents"] == before["agents"]
    assert result["generation"] == 1


def test_agents_stay_sorted_by_id_and_one_per_cell():
    aut = automaton([walker({})], [{"agent": "A", "do": [{"move": "random_free"}]}], order="random")
    current = state([(r, c, {}) for r in range(5) for c in range(0, 5, 2)])
    rng = np.random.default_rng(3)
    for _ in range(20):
        current = step_agents(aut, current, rng)
        ids = [agent["id"] for agent in current["agents"]]
        assert ids == sorted(ids)
        assert len({(agent["row"], agent["col"]) for agent in current["agents"]}) == len(ids)


@pytest.mark.parametrize("name", ["langtons_ant", "falling_sand", "schelling", "predator_prey",
                                  "ecosystem", "traffic_speeds"])
def test_every_agent_automaton_of_the_project_is_valid(name):
    with open(PROJECT_ROOT / "automata" / f"{name}.json", encoding="utf-8") as file:
        assert validate_automaton(json.load(file)) == []
