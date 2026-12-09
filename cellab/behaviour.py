"""behaviour.py – The label of one example of the D3 dataset.

From an initial state, what does a deterministic automaton do in the first
`limit` generations?

    stable     – it reaches a state that does not change any more (a cycle of length 1)
    cycle      – it comes back to a state seen before, with a period of 2 or more
    no_repeat  – no state is seen twice in `limit` generations

and how many cells of each state are there at generation `limit`.

The repetition is found with fingerprints, like find_cycle in questions.py.
find_cycle stops at the first repetition and keeps only the last state, so here
every state of the walk is kept (16 x 16 cells x 300 generations is very little
memory): once the cycle is known, the state at generation `limit` is one of them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cellab.questions import count_all, is_deterministic
from cellab.simulation import step
from cellab.storage import fingerprint


def walk_until_repeat(automaton: dict[str, Any], state: dict[str, Any], rng: np.random.Generator,
                      limit: int) -> dict[str, Any]:
    """Simulate from `state` until a state comes back, for at most `limit` generations.

    Returns {"states": every state simulated, the initial one at index 0,
             "start": first generation of the repetition or None,
             "length": its period or None}.
    Generations are counted from `state` (it is generation 0).
    """
    seen = {fingerprint(state): 0}
    states = [state]
    current = state
    for generation in range(1, limit + 1):
        current = step(automaton, current, rng)
        key = fingerprint(current)
        if key in seen:
            return {"states": states, "start": seen[key], "length": generation - seen[key]}
        seen[key] = generation
        states.append(current)
    return {"states": states, "start": None, "length": None}


def state_at(walk: dict[str, Any], generation: int) -> dict[str, Any]:
    """The state at `generation`, from a walk (before or after the repetition)."""
    states = walk["states"]
    if generation < len(states):
        return states[generation]
    if walk["start"] is None:
        raise ValueError(f"generation {generation} was not simulated ({len(states) - 1} generations)")
    start, length = walk["start"], walk["length"]
    return states[start + (generation - start) % length]


def label_behaviour(automaton: dict[str, Any], state: dict[str, Any], rng: np.random.Generator,
                    limit: int) -> dict[str, Any]:
    """The label of an initial state.

    Returns:
        behaviour   – "stable", "cycle" or "no_repeat" (the names of BEHAVIOURS in dataset.py)
        start       – generation where the repetition starts, None for no_repeat
        length      – period of the repetition (1 = stable), None for no_repeat
        proportions – {state name: share of the cells} at generation `limit`
        final_state – the cells (H, W) at generation `limit`
    """
    if not is_deterministic(automaton):
        raise ValueError(f"{automaton['name']} has random rules: the same state does not always have "
                         f"the same future, so it cannot be labelled stable / cycle / no_repeat.")
    if not isinstance(limit, int) or limit < 1:
        raise ValueError(f"limit must be a positive integer, got {limit!r}")

    walk = walk_until_repeat(automaton, state, rng, limit)
    if walk["start"] is None:
        behaviour = "no_repeat"
    elif walk["length"] == 1:
        behaviour = "stable"
    else:
        behaviour = "cycle"

    final = state_at(walk, limit)
    counts = count_all(automaton, final)
    total = sum(counts.values())
    return {
        "behaviour": behaviour,
        "start": walk["start"],
        "length": walk["length"],
        "proportions": {name: count / total for name, count in counts.items()},
        "final_state": np.asarray(final["cells"]).copy(),
    }

