"""Conventions shared by the loader and the validator 

Everything here is written once, so the loader and the validator can never
disagree about, for example, the order of the neighbors.
"""

from __future__ import annotations

from pathlib import Path

# The project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

FORMAT_VERSION = "2.0"

# Neighbor offsets as (row change, column change)
NEIGHBOR_OFFSETS = {
    # NW, N, NE, W, E, SW, S, SE
    "moore": [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)],
    # N, W, E, S
    "von_neumann": [(-1, 0), (0, -1), (0, 1), (1, 0)],
    # W, E
    "1d": [(0, -1), (0, 1)],
}

# The 8 directions of an agent, clockwise from north, with their (row change, column change).
# Turning right is one quarter (2 places) clockwise; turning left is 2 places back.
DIRECTIONS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
DIRECTION_OFFSETS = {
    "N": (-1, 0), "NE": (-1, 1), "E": (0, 1), "SE": (1, 1),
    "S": (1, 0), "SW": (1, -1), "W": (0, -1), "NW": (-1, -1),
}


def json_pointer(path) -> str:
    """Turn a path like ["rules", 2, "when"] into the JSON Pointer "/rules/2/when".

    The empty path (the whole file) is the empty string, as in the standard.
    Inside a name, "~" is written "~0" and "/" is written "~1".
    """
    text = ""
    for part in path:
        part = str(part).replace("~", "~0").replace("/", "~1")
        text = text + "/" + part
    return text


def merge_parameters(raw_automaton: dict, raw_experiment: dict | None) -> dict:
    """Final parameter values: the automaton's, overridden by the experiment's."""
    merged = dict(raw_automaton.get("parameters", {}))
    if raw_experiment is not None:
        for name, value in raw_experiment.get("parameters", {}).items():
            merged[name] = value
    return merged