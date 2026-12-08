"""Tests for cell rules inside agent automata (Ecosystem) and for the neighbor-count cache.

In an agent automaton the agents act first, then the cell rules run once, synchronously,
on the cells left by the agents (engine_cells.step_cells, the same engine as for cells).
"""

import json

import numpy as np

from cellab.conventions import PROJECT_ROOT
from cellab.engine_agents import step_agents
from cellab.engine_cells import step_cells
from cellab.loader import load_automaton

WORLD = {"world": {"rows": 4, "cols": 4, "boundary": "toroidal"}}


def ecosystem(**parameters):
    with open(PROJECT_ROOT / "automata" / "ecosystem.json", encoding="utf-8") as file:
        raw = json.load(file)
    raw["parameters"].update(parameters)
    return load_automaton(raw, WORLD)


def state(cells, agents):
    return {"cells": np.array(cells, dtype=np.int64), "values": {}, "agents": agents,
            "generation": 0, "next_agent_id": len(agents)}


def sheep(agent_id, row, col, energy):
    return {"id": agent_id, "type": "SHEEP", "row": row, "col": col, "attributes": {"energy": energy}}


DIRT, GRASS = 0, 1


def test_grass_regrows_everywhere_with_probability_1():
    automaton = ecosystem(regrow=1)
    result = step_agents(automaton, state(np.zeros((4, 4)), []), np.random.default_rng(0))
    assert (result["cells"] == GRASS).all()


def test_grass_never_regrows_with_probability_0():
    automaton = ecosystem(regrow=0)
    result = step_agents(automaton, state(np.zeros((4, 4)), []), np.random.default_rng(0))
    assert (result["cells"] == DIRT).all()


def test_cell_rules_see_the_cells_left_by_the_agents():
    # the sheep eats the grass it stands on (GRASS -> DIRT) ...
    cells = np.zeros((4, 4)); cells[1, 1] = GRASS
    start = state(cells, [sheep(0, 1, 1, 5)])
    result = step_agents(ecosystem(regrow=0), start, np.random.default_rng(0))
    assert result["cells"][1, 1] == DIRT
    assert result["agents"][0]["attributes"]["energy"] == 5 + 6
    # ... and with regrow = 1 the same cell is GRASS again at the end of the same step
    result = step_agents(ecosystem(regrow=1), start, np.random.default_rng(0))
    assert result["cells"][1, 1] == GRASS


def test_cell_rules_use_the_rng_after_the_agents():
    # the sheep has no grass and no energy: it dies, without random numbers;
    # then the cells draw exactly what step_cells alone would draw
    automaton = ecosystem(regrow=0.5)
    start = state(np.zeros((4, 4)), [sheep(0, 0, 0, 0)])
    result = step_agents(automaton, start, np.random.default_rng(9))
    alone = step_cells(automaton, state(np.zeros((4, 4)), []), np.random.default_rng(9))
    assert result["agents"] == []
    assert np.array_equal(result["cells"], alone["cells"])


def test_values_are_kept_by_an_agent_automaton_without_cell_rules():
    with open(PROJECT_ROOT / "automata" / "langtons_ant.json", encoding="utf-8") as file:
        automaton = load_automaton(json.load(file), WORLD)
    start = state(np.zeros((4, 4)), [{"id": 0, "type": "ANT", "row": 0, "col": 0,
                                      "attributes": {"direction": "N"}}])
    result = step_agents(automaton, start, np.random.default_rng(0))
    assert result["values"] == {} and result["generation"] == 1


# ---------- the neighbor-count cache ----------

def cells_automaton(rules):
    raw = {"format_version": "2.0", "kind": "cells", "name": "t",
           "states": [{"name": "A", "symbol": "a"}, {"name": "B", "symbol": "b"}, {"name": "C", "symbol": "c"}],
           "neighborhood": {"type": "moore"}, "rules": rules}
    return load_automaton(raw, {"world": {"rows": 6, "cols": 6, "boundary": "toroidal"}})


def test_the_same_count_in_two_rules_gives_the_same_result_as_written_once():
    cells = np.random.default_rng(1).integers(0, 3, size=(6, 6))
    start = {"cells": cells, "values": {}, "agents": [], "generation": 0}
    twice = cells_automaton([
        {"from": "A", "to": "B", "when": {"count": "B", "min": 3}},
        {"from": "B", "to": "C", "when": {"count": "B", "max": 2}},
        {"from": "C", "to": "A", "when": {"count": ["B", "C"], "in": [4, 5]}},
        {"from": "A", "to": "C", "when": {"count": ["C", "B"], "min": 6}},
    ])
    result = step_cells(twice, start, np.random.default_rng(0))["cells"]

    expected = cells.copy()
    count_b = sum(np.roll(cells == 1, (dr, dc), (0, 1)) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                  if (dr, dc) != (0, 0))
    count_bc = sum(np.roll(cells >= 1, (dr, dc), (0, 1)) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                   if (dr, dc) != (0, 0))
    first = (cells == 0) & (count_b >= 3)
    expected[first] = 1
    expected[(cells == 1) & (count_b <= 2)] = 2
    expected[(cells == 2) & np.isin(count_bc, [4, 5])] = 0
    expected[(cells == 0) & ~first & (count_bc >= 6)] = 2
    assert np.array_equal(result, expected)
