"""Tests for agent automata as a whole: initial agents, simulation, saving and the questions.

Langton's Ant is checked by hand for its first steps and against a separate, very
simple implementation for 11000 steps.
"""

import shutil

import numpy as np
import pytest

from cellab.initial_state import create_initial_state
from cellab.loader import load_files
from cellab.questions import find_cycle, is_deterministic, when_stable
from cellab.simulation import run, step
from cellab.storage import fingerprint, load_run, save_run


def loaded(path):
    result = load_files(path)
    assert result["automaton"] is not None, result
    return result["automaton"], result["experiment"]


def start(path, seed=None):
    automaton, experiment = loaded(path)
    rng = np.random.default_rng(experiment["seed"] if seed is None else seed)
    return automaton, experiment, create_initial_state(automaton, experiment, rng), rng


# ---------- Langton's Ant ----------

def ant(state):
    agent = state["agents"][0]
    return agent["row"], agent["col"], agent["attributes"]["direction"]


def test_langtons_ant_first_steps_by_hand():
    automaton, _experiment, state, rng = start("experiments/langtons_ant_center.json")
    assert ant(state) == (40, 40, "N")
    expected = [
        (40, 41, "E"),   # white: turn right (N -> E), paint black, step east
        (41, 41, "S"),   # white: turn right (E -> S)
        (41, 40, "W"),   # white: turn right (S -> W)
        (40, 40, "N"),   # white: turn right (W -> N), back at the start, which is black now
        (40, 39, "W"),   # black: turn left (N -> W), paint white, step west
    ]
    for row, col, direction in expected:
        state = step(automaton, state, rng)
        assert ant(state) == (row, col, direction)
    black = automaton["state_codes"]["BLACK"]
    assert sorted(map(tuple, np.argwhere(state["cells"] == black))) == [(40, 41), (41, 40), (41, 41)]


def simple_langton(steps, size=80):
    """Langton's Ant written directly, without CelLab."""
    grid = [[0] * size for _ in range(size)]
    row = col = size // 2
    direction = 0                                     # 0 N, 1 E, 2 S, 3 W
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    for _ in range(steps):
        direction = (direction + (1 if grid[row][col] == 0 else -1)) % 4
        grid[row][col] = 1 - grid[row][col]
        row = (row + moves[direction][0]) % size
        col = (col + moves[direction][1]) % size
    return np.array(grid), (row, col, "NESW"[direction])


def test_langtons_ant_11000_steps_match_a_simple_implementation():
    automaton, experiment, state, rng = start("experiments/langtons_ant_center.json")
    result = run(automaton, state, experiment["generations"], {"mode": "last"}, rng=rng)
    grid, position = simple_langton(experiment["generations"])
    assert np.array_equal(result["last_state"]["cells"], grid)
    assert ant(result["last_state"]) == position


# ---------- initial agents ----------

def test_list_agents_get_ids_defaults_and_next_agent_id():
    automaton, experiment = loaded("experiments/falling_sand_pile.json")
    state = create_initial_state(automaton, experiment, np.random.default_rng(0))
    assert [agent["id"] for agent in state["agents"]] == list(range(12))
    assert state["agents"][0] == {"id": 0, "type": "SAND", "row": 0, "col": 7, "attributes": {}}
    assert state["next_agent_id"] == 12


def test_list_agent_on_a_cell_it_cannot_enter_is_refused():
    automaton, experiment = loaded("experiments/falling_sand_pile.json")
    experiment["initial_state"]["agents"]["agents"].append({"type": "SAND", "position": [6, 6]})   # a ROCK
    with pytest.raises(ValueError, match="cannot enter"):
        create_initial_state(automaton, experiment, np.random.default_rng(0))


def test_random_agents_are_on_different_allowed_cells():
    automaton, experiment = loaded("experiments/ecosystem_random.json")
    state = create_initial_state(automaton, experiment, np.random.default_rng(5))
    counts = experiment["initial_state"]["agents"]["counts"]
    assert len(state["agents"]) == sum(counts.values())
    assert len({(agent["row"], agent["col"]) for agent in state["agents"]}) == len(state["agents"])
    wolves = [agent for agent in state["agents"] if agent["type"] == "WOLF"]
    assert len(wolves) == counts["WOLF"]
    assert all(agent["attributes"] == {"energy": 10} for agent in wolves)

def test_random_agents_are_the_same_for_the_same_seed():
    automaton, experiment = loaded("experiments/schelling_random.json")
    first = create_initial_state(automaton, experiment, np.random.default_rng(3))
    second = create_initial_state(automaton, experiment, np.random.default_rng(3))
    assert first["agents"] == second["agents"]


def test_too_many_random_agents_for_the_allowed_cells():
    automaton, experiment = loaded("experiments/falling_sand_pile.json")
    experiment["initial_state"]["agents"] = {"mode": "random", "counts": {"SAND": 236}}   # 240 cells, 9 ROCK
    with pytest.raises(ValueError, match="do not fit"):
        create_initial_state(automaton, experiment, np.random.default_rng(0))


# ---------- simulation ----------

def test_falling_sand_ends_stable_and_keeps_every_grain():
    automaton, experiment, state, rng = start("experiments/falling_sand_pile.json", seed=0)
    result = run(automaton, state, 30, {"mode": "last"}, rng=rng)
    last = result["last_state"]
    assert len(last["agents"]) == 12
    assert step(automaton, last, rng)["agents"] == last["agents"]


def test_traffic_cars_never_overlap_and_never_pass_vmax():
    automaton, experiment, state, rng = start("experiments/traffic_speeds_road.json")
    for _ in range(50):
        state = step(automaton, state, rng)
        cells = [(agent["row"], agent["col"]) for agent in state["agents"]]
        assert len(set(cells)) == 25
        assert all(0 <= agent["attributes"]["speed"] <= 5 for agent in state["agents"])


# ---------- saving and reloading ----------

@pytest.mark.parametrize("path", ["experiments/predator_prey_random.json",
                                  "experiments/ecosystem_random.json",
                                  "experiments/langtons_ant_center.json"])
def test_recovery_10_plus_10_with_agents(path):
    automaton, experiment, state, rng = start(path)
    first = run(automaton, state, 10, {"mode": "every", "every": 5}, rng=rng)
    run_dir = save_run("test_agents", {"kind": "agents", "name": "test"}, {}, first)
    try:
        reloaded = load_run(run_dir)
        assert reloaded["last_state"]["agents"] == first["last_state"]["agents"]
        assert reloaded["last_state"]["next_agent_id"] == first["last_state"]["next_agent_id"]
        assert [s["agents"] for s in reloaded["states"]] == [s["agents"] for s in first["states"]]
        continued = run(automaton, reloaded["last_state"], 10, {"mode": "last"}, rng=reloaded["rng"])
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)

    automaton, experiment, state, rng = start(path)
    direct = run(automaton, state, 20, {"mode": "last"}, rng=rng)
    assert fingerprint(continued["last_state"]) == fingerprint(direct["last_state"])
    assert continued["last_state"]["next_agent_id"] == direct["last_state"]["next_agent_id"]


# ---------- questions ----------

def test_which_agent_automata_are_deterministic():
    assert is_deterministic(loaded("experiments/langtons_ant_center.json")[0])
    assert is_deterministic(loaded("experiments/falling_sand_pile.json")[0])
    for path in ["experiments/schelling_random.json", "experiments/predator_prey_random.json",
                 "experiments/ecosystem_random.json", "experiments/traffic_speeds_road.json"]:
        assert not is_deterministic(loaded(path)[0]), path


def test_falling_sand_becomes_stable_for_sure():
    automaton, _experiment, state, rng = start("experiments/falling_sand_pile.json", seed=0)
    answer = when_stable(automaton, state, rng, limit=100)
    assert answer["stable"]
    assert answer["certain"]
    cycle = find_cycle(automaton, state, np.random.default_rng(0), limit=100)
    assert cycle["length"] == 1
    assert cycle["start"] == answer["generation"]