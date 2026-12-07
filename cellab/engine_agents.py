"""The engine for agent automata (kind "agents").

An agent stands on one cell and has a type and attributes, for example
    {"id": 3, "type": "WOLF", "row": 5, "col": 7, "attributes": {"energy": 4}}
A cell holds at most one agent.

One step (one generation):
  1. The agents act one after the other, in the order given by agent_order:
       fixed      by id
       random     a new random order at every step (one rng.permutation)
       bottom_up  from the last row up (then by column, then by id); needed for falling sand
     Each agent uses the FIRST rule of its type whose condition is true and does its actions.
     Unlike cells, agents see the changes made by the agents before them (a cell that was
     just left is free, a cell that was just painted has its new state).
     An agent removed before its turn (eaten) does not act. A new agent (spawn) acts from
     the next step.
  2. The cell rules (if the automaton has any) are applied once, synchronously, with
     engine_cells.step_cells, on the cells left by the agents.
  3. generation + 1.

A cell is free for an agent type when it is inside the grid (or the grid is toroidal),
its state is one the type may enter (can_enter), and no agent stands on it.

Random numbers come only from the rng passed in, always in the same order for the same
state, so a seed gives the same run every time.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from cellab.conventions import DIRECTION_OFFSETS, DIRECTIONS
from cellab.engine_cells import step_cells
from cellab.expressions import ExpressionRuntimeError, evaluate_for_agent, parse_expression

# how many places in DIRECTIONS each turn moves (clockwise)
_TURNS = {"right": 2, "left": -2, "back": 4}


class _World:
    """The grid and the agents during one step; every change is made here."""

    def __init__(self, automaton: Mapping[str, Any], state: Mapping[str, Any], rng):
        self.automaton = automaton
        self.rng = rng
        self.cells = np.array(state["cells"], copy=True)
        self.rows, self.cols = self.cells.shape
        world = automaton["world"]
        self.toroidal = world["boundary"] == "toroidal"
        self.outside_code = world.get("outside_code")
        self.can_enter = automaton["can_enter"]

        self.agents = {}            # id -> agent (only the living ones)
        self.where = {}             # (row, col) -> id
        self.occupied = np.zeros(self.cells.shape, dtype=bool)   # the same, as a matrix
        for agent in state.get("agents", []):
            copied = dict(agent, attributes=dict(agent.get("attributes", {})))
            self.agents[copied["id"]] = copied
            self.where[(copied["row"], copied["col"])] = copied["id"]
            self.occupied[copied["row"], copied["col"]] = True

        if "next_agent_id" in state:
            self.next_id = int(state["next_agent_id"])
        else:
            self.next_id = max(self.agents, default=-1) + 1

    # ----- cells -----

    def cell_at(self, row: int, col: int, dr: int, dc: int):
        """The cell at (row + dr, col + dc), wrapped on a toroidal grid; None if it is outside."""
        r, c = row + dr, col + dc
        if self.toroidal:
            return r % self.rows, c % self.cols
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return r, c
        return None

    def state_of(self, position) -> int:
        """The state code of a cell; outside a fixed grid it is the outside state."""
        if position is None:
            return self.outside_code
        return int(self.cells[position])

    def is_free(self, position, agent_type: str) -> bool:
        if position is None or position in self.where:
            return False
        return int(self.cells[position]) in self.can_enter[agent_type]

    def free_neighbors(self, agent, agent_type: str) -> list:
        """The free cells around the agent, in the order of the neighborhood."""
        cells = []
        for dr, dc in self.automaton["neighbor_offsets"]:
            position = self.cell_at(agent["row"], agent["col"], dr, dc)
            if self.is_free(position, agent_type) and position not in cells:
                cells.append(position)
        return cells

    def neighbor_cells(self, agent) -> list:
        """The cells around the agent (None for those outside a fixed grid)."""
        return [self.cell_at(agent["row"], agent["col"], dr, dc)
                for dr, dc in self.automaton["neighbor_offsets"]]

    # ----- agents -----

    def place(self, agent, position) -> None:
        del self.where[(agent["row"], agent["col"])]
        self.occupied[agent["row"], agent["col"]] = False
        agent["row"], agent["col"] = position
        self.where[position] = agent["id"]
        self.occupied[position] = True

    def remove(self, agent) -> None:
        del self.agents[agent["id"]]
        del self.where[(agent["row"], agent["col"])]
        self.occupied[agent["row"], agent["col"]] = False

    def add(self, agent_type: str, position, attributes: dict) -> dict:
        agent = {"id": self.next_id, "type": agent_type, "row": position[0], "col": position[1],
                 "attributes": attributes}
        self.next_id += 1
        self.agents[agent["id"]] = agent
        self.where[position] = agent["id"]
        self.occupied[position] = True
        return agent

    def agent_on(self, position):
        if position is None or position not in self.where:
            return None
        return self.agents[self.where[position]]

    def near(self, agent, agent_type: str) -> int:
        """How many agents of agent_type are on the cells around the agent."""
        total = 0
        for position in self.neighbor_cells(agent):
            other = self.agent_on(position)
            if other is not None and other["type"] == agent_type and other["id"] != agent["id"]:
                total += 1
        return total

    def gap(self, agent) -> int:
        """How many free cells there are in front of the agent, one after the other."""
        dr, dc = DIRECTION_OFFSETS[agent["attributes"]["direction"]]
        count = 0
        row, col = agent["row"], agent["col"]
        while count < max(self.rows, self.cols):
            position = self.cell_at(row, col, dr, dc)
            if not self.is_free(position, agent["type"]):
                break
            count += 1
            row, col = position
        return count

    def order(self) -> list:
        """The ids of the agents, in the order they act in this step."""
        ids = sorted(self.agents)
        how = self.automaton.get("agent_order", "fixed")
        if how == "random":
            return [ids[index] for index in self.rng.permutation(len(ids))]
        if how == "bottom_up":
            return sorted(ids, key=lambda i: (-self.agents[i]["row"], self.agents[i]["col"], i))
        return ids


class _AgentView:
    """What count(S), near(T) and gap() mean in the formula of one agent.

    A view lives for one formula, so near(T) used twice in it is counted once.
    """

    def __init__(self, world: _World, agent):
        self.world = world
        self.agent = agent
        self.counted = {}

    def count(self, state_name: str) -> int:
        code = self.world.automaton["state_codes"][state_name]
        return sum(1 for position in self.world.neighbor_cells(self.agent)
                   if self.world.state_of(position) == code)

    def near(self, agent_type: str) -> int:
        if agent_type not in self.counted:
            self.counted[agent_type] = self.world.near(self.agent, agent_type)
        return self.counted[agent_type]

    def gap(self) -> int:
        return self.world.gap(self.agent)


def _compute(text: str, expected: str, world: _World, agent) -> float | bool:
    """The value of one formula for one agent."""
    automaton = world.automaton
    attributes = {name: value for name, value in agent["attributes"].items() if name != "direction"}
    formula = parse_expression(text, automaton["state_names"], list(attributes),
                               list(automaton.get("parameters", {})), expected,
                               agent_types=list(automaton["agent_type_codes"]))
    return evaluate_for_agent(formula, attributes, automaton.get("parameters", {}), world.rng,
                              _AgentView(world, agent))


# ---------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------

def _holds(condition, world: _World, agent) -> bool:
    if condition is None:
        return True
    if "cell" in condition:
        return world.state_of((agent["row"], agent["col"])) in condition["cell"]
    if "ahead" in condition:
        dr, dc = DIRECTION_OFFSETS[agent["attributes"]["direction"]]
        position = world.cell_at(agent["row"], agent["col"], dr, dc)
        if condition["ahead"] == "free":
            return world.is_free(position, agent["type"])
        return world.state_of(position) in condition["ahead"]
    if "near" in condition:
        count = world.near(agent, condition["near"])
        return condition.get("min", 0) <= count <= condition.get("max", count)
    if "all" in condition:
        return all(_holds(part, world, agent) for part in condition["all"])
    if "any" in condition:
        return any(_holds(part, world, agent) for part in condition["any"])
    if "not" in condition:
        return not _holds(condition["not"], world, agent)
    return bool(_compute(condition["expr"], "bool", world, agent))


# ---------------------------------------------------------------------
# Actions: each returns True if it was done, False if it could not be done
# ---------------------------------------------------------------------

def _do(actions: list, world: _World, agent) -> None:
    """Do the actions in order. A failed action does not stop the others; dying does."""
    for action in actions:
        _act(action, world, agent)
        if agent["id"] not in world.agents:
            return


def _first_of(action, world: _World, agent) -> bool:
    # the first option whose first action works is done completely
    for option in action["first_of"]:
        if _act(option[0], world, agent):
            _do(option[1:], world, agent)
            return True
    return False


def _turn(action, world: _World, agent) -> bool:
    index = DIRECTIONS.index(agent["attributes"]["direction"])
    agent["attributes"]["direction"] = DIRECTIONS[(index + _TURNS[action["turn"]]) % 8]
    return True


def _set_cell(action, world: _World, agent) -> bool:
    world.cells[agent["row"], agent["col"]] = action["set_cell"]
    return True


def _set(action, world: _World, agent) -> bool:
    # one after the other: a later formula sees the attributes already set
    for name, text in action["set"].items():
        agent["attributes"][name] = _compute(text, "number", world, agent)
    return True


def _eat(action, world: _World, agent) -> bool:
    for position in world.neighbor_cells(agent):
        prey = world.agent_on(position)
        if prey is not None and prey["type"] == action["eat"]:
            world.remove(prey)
            return True
    return False


def _die(action, world: _World, agent) -> bool:
    world.remove(agent)
    return True


def _act(action, world: _World, agent) -> bool:
    for key, handler in _ACTIONS.items():
        if key in action:
            return handler(action, world, agent)
    return _die(action, world, agent)


def _move_forward(action, world: _World, agent) -> bool:
    wanted = int(np.floor(_compute(action["steps"], "number", world, agent)))
    if wanted <= 0:
        return True                       # it did not want to move
    dr, dc = DIRECTION_OFFSETS[agent["attributes"]["direction"]]
    moved = 0
    while moved < wanted:
        position = world.cell_at(agent["row"], agent["col"], dr, dc)
        if not world.is_free(position, agent["type"]):
            break
        world.place(agent, position)
        moved += 1
    return moved > 0


def _move_one_step(kind, world: _World, agent) -> bool:
    position = world.cell_at(agent["row"], agent["col"], *DIRECTION_OFFSETS[kind])
    if not world.is_free(position, agent["type"]):
        return False
    world.place(agent, position)
    return True


def _move(action, world: _World, agent) -> bool:
    kind = action["move"]
    if kind == "forward":
        return _move_forward(action, world, agent)
    if kind in DIRECTION_OFFSETS:
        return _move_one_step(kind, world, agent)

    if kind == "toward":
        choices = _best_toward(world, agent, action["target"])
    elif kind == "random_free":
        choices = world.free_neighbors(agent, agent["type"])
    else:   # "anywhere"
        choices = _FreeEverywhere(world, agent["type"])

    if len(choices) == 0:
        return False
    if kind == "toward":
        world.place(agent, choices[0])
    else:
        world.place(agent, choices[int(world.rng.integers(len(choices)))])
    return True


class _FreeEverywhere:
    """Every free cell of the grid for one agent type, row by row, without building a list."""

    def __init__(self, world: _World, agent_type: str):
        allowed = np.isin(world.cells, world.can_enter[agent_type]) & ~world.occupied
        self.flat = np.flatnonzero(allowed)
        self.cols = world.cols

    def __len__(self):
        return len(self.flat)

    def __getitem__(self, index):
        row, col = divmod(int(self.flat[index]), self.cols)
        return row, col


def _distances(world: _World, position, targets: np.ndarray) -> np.ndarray:
    """Chebyshev distance (king moves) from position to every target, across the edges
    on a toroidal grid. targets is an array of [row, col]."""
    dr = np.abs(targets[:, 0] - position[0])
    dc = np.abs(targets[:, 1] - position[1])
    if world.toroidal:
        dr = np.minimum(dr, world.rows - dr)
        dc = np.minimum(dc, world.cols - dc)
    return np.maximum(dr, dc)


def _best_toward(world: _World, agent, target_type: str) -> list:
    """[the free neighbor closest to an agent of target_type], if it gets the agent closer; else []."""
    targets = np.array([(other["row"], other["col"]) for other in world.agents.values()
                        if other["type"] == target_type], dtype=np.int64)
    if len(targets) == 0:
        return []

    best = None
    best_distance = _distances(world, (agent["row"], agent["col"]), targets).min()
    for position in world.free_neighbors(agent, agent["type"]):
        distance = _distances(world, position, targets).min()
        if distance < best_distance:     # ties keep the earlier neighbor
            best, best_distance = position, distance
    return [] if best is None else [best]


def _spawn(action, world: _World, parent) -> bool:
    """A new agent on a random free cell around the parent; its attributes are computed by the parent."""
    child_type = action["spawn"]
    attributes = dict(world.automaton["agent_defaults"][child_type])
    for name, text in action.get("attributes", {}).items():
        attributes[name] = _compute(text, "number", world, parent)
    choices = world.free_neighbors(parent, child_type)
    if not choices:
        return False
    world.add(child_type, choices[int(world.rng.integers(len(choices)))], attributes)
    return True


# ---------------------------------------------------------------------
# One step
# ---------------------------------------------------------------------


_ACTIONS = {
    "first_of": _first_of, "turn": _turn, "move": _move, "set_cell": _set_cell,
    "set": _set, "eat": _eat, "spawn": _spawn, "die": _die,
}


def step_agents(
    automaton: Mapping[str, Any],
    state: Mapping[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Apply one generation to an agent automaton and return a new state.

    The input state is never modified.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    world = _World(automaton, state, rng)
    generation = state.get("generation", 0)

    rules_by_type = {}
    for index, rule in enumerate(automaton["compiled_agent_rules"]):
        rules_by_type.setdefault(rule["agent"], []).append((index, rule))

    for agent_id in world.order():
        agent = world.agents.get(agent_id)
        if agent is None:
            continue                          # removed earlier in this step
        for index, rule in rules_by_type.get(agent["type"], []):
            try:
                if _holds(rule["when"], world, agent):
                    _do(rule["do"], world, agent)
                    break
            except ExpressionRuntimeError as error:
                raise ExpressionRuntimeError(
                    f"agent rule {index}, agent {agent_id}, generation {generation + 1}: {error}") from None

    cells = world.cells
    values = state.get("values", {})
    if automaton.get("compiled_rules"):
        after = step_cells(automaton, {"cells": cells, "values": values, "generation": generation}, rng)
        cells, values = after["cells"], after["values"]
    else:
        values = {name: np.array(matrix, copy=True) for name, matrix in values.items()}

    new_state = dict(state)
    new_state["cells"] = cells
    new_state["values"] = values
    new_state["agents"] = [world.agents[agent_id] for agent_id in sorted(world.agents)]
    new_state["generation"] = generation + 1
    new_state["next_agent_id"] = world.next_id
    return new_state
