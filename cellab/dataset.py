"""dataset.py – The dataset of the neural network experiment (Deliverable 3).

One example is a rule and an initial state, with what the engine says happens
after them: the behaviour (stable, cycle or no repetition within L generations),
the proportion of every state at generation L, and some of the generations.
Every part of the experiment reads and writes the data only through the functions
below, so the model, the evaluation and the baselines all see it in the same form.

Layout of one dataset folder:

    <folder>/
        info.json   – what the data is (written by the generator: the world, the
                      limit L, the automata of every part, how many examples of
                      each class); any keys are kept as they are
        train.npz   – the examples of the rules used for training
        val.npz     – the examples of other rules, for validation
        test.npz    – the examples of rules never seen in training
        known.npz   – the examples of known automata of the project, only for testing

Arrays of every <part>.npz (N examples, grids of H x W cells):

    grids         (N, H, W)        initial states, state codes
    rules         (N, RULE_DIM)    the rule of every example, as a vector
    behaviour     (N,)             0 = stable, 1 = cycle, 2 = no repetition (see BEHAVIOURS)
    proportions   (N, MAX_STATES)  share of every state at generation L; column = state code,
                                   0 for the states the automaton does not have
    num_states    (N,)             how many states the automaton has
    start         (N,)             generation where the repetition starts, -1 if none
    length        (N,)             length of the cycle (1 = stable), -1 if none
    rule_id       (N,)             which rule of the dataset (examples of one rule share it)
    generations   (N, G + 1, H, W) the initial state and the first G generations
    final_state   (N, H, W)        generation L

Everywhere, the index of a state is its code in automaton["state_codes"]
(the order of the states in the automaton file).

For the network, a grid of codes becomes one channel per state (one-hot):
encode() does this, decode() turns the network output back into codes.
load_split() gives the grids already encoded, with MAX_STATES channels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


SPLITS = ("train", "val", "test", "known")

MAX_STATES = 4          # the network has one channel per state, for at most this many states

BEHAVIOURS = ("stable", "cycle", "no_repeat")       # the code of a behaviour is its index

LABEL_KEYS = ("behaviour", "proportions", "num_states", "start", "length", "rule_id")

INFO_FILE = "info.json"


# ---------------------------------------------------------------------------
# One-hot encoding
# ---------------------------------------------------------------------------

def encode(cells: np.ndarray, num_states: int) -> np.ndarray:
    """State codes -> one channel per state, with 1.0 where the cell is in that state.

    Works on one grid, (H, W) -> (num_states, H, W),
    and on a batch of grids, (N, H, W) -> (N, num_states, H, W).
    """
    cells = np.asarray(cells)
    if cells.ndim not in (2, 3):
        raise ValueError(f"cells must have shape (H, W) or (N, H, W), got {cells.shape}")
    if num_states < 1:
        raise ValueError(f"num_states must be at least 1, got {num_states}")
    if cells.size and (cells.min() < 0 or cells.max() >= num_states):
        raise ValueError(
            f"cell codes must be between 0 and {num_states - 1}, "
            f"found {int(cells.min())}..{int(cells.max())}"
        )
    codes = np.arange(num_states).reshape(-1, 1, 1)
    return (np.expand_dims(cells, -3) == codes).astype(np.float32)


def decode(channels: np.ndarray) -> np.ndarray:
    """One channel per state (one-hot or probabilities) -> state codes.

    (num_states, H, W) -> (H, W), (N, num_states, H, W) -> (N, H, W).
    Each cell gets the state with the largest value.
    """
    channels = np.asarray(channels)
    if channels.ndim not in (3, 4):
        raise ValueError(
            f"channels must have shape (num_states, H, W) or (N, num_states, H, W), got {channels.shape}"
        )
    return channels.argmax(axis=-3).astype(np.int64)


def proportions_vector(proportions: dict[str, float], state_codes: dict[str, int]) -> np.ndarray:
    """{state name: share} -> a vector of MAX_STATES shares, at the index of each state code."""
    vector = np.zeros(MAX_STATES, dtype=np.float32)
    for name, share in proportions.items():
        if name not in state_codes:
            raise ValueError(f"unknown state {name!r}, the automaton has {', '.join(state_codes)}")
        if state_codes[name] >= MAX_STATES:
            raise ValueError(f"state {name!r} has code {state_codes[name]}, at most {MAX_STATES} states are used")
        vector[state_codes[name]] = share
    return vector


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}, got {split!r}")


def save_info(folder: str | Path, info: dict[str, Any]) -> Path:
    """Write info.json."""
    if not isinstance(info, dict):
        raise ValueError(f"info must be a dictionary, got {type(info).__name__}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / INFO_FILE
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _check_shape(name: str, array: np.ndarray, shape: tuple) -> None:
    """shape may hold None where any size is accepted."""
    expected = "(" + ", ".join("any" if size is None else str(size) for size in shape) + ")"
    if array.ndim != len(shape):
        raise ValueError(f"{name} must have shape {expected}, got {array.shape}")
    for size, wanted in zip(array.shape, shape):
        if wanted is not None and size != wanted:
            raise ValueError(f"{name} must have shape {expected}, got {array.shape}")


def _check_codes(name: str, cells: np.ndarray, num_states: np.ndarray) -> None:
    """Every cell of example i is a state of its automaton: 0 <= code < num_states[i]."""
    if cells.size == 0:
        return
    if cells.min() < 0:
        raise ValueError(f"{name}: cell codes must not be negative")
    largest = cells.reshape(len(cells), -1).max(axis=1)
    wrong = np.flatnonzero(largest >= num_states)
    if wrong.size:
        i = int(wrong[0])
        raise ValueError(f"{name}: example {i} has code {int(largest[i])}, "
                         f"but its automaton has {int(num_states[i])} states")


def _check_labels(labels: dict[str, np.ndarray], n: int) -> dict[str, np.ndarray]:
    missing = [key for key in LABEL_KEYS if key not in labels]
    if missing:
        raise ValueError(f"labels are missing: {', '.join(missing)}")
    labels = {key: np.asarray(labels[key]) for key in LABEL_KEYS}
    for key in LABEL_KEYS:
        if key != "proportions":
            _check_shape(key, labels[key], (n,))
    _check_shape("proportions", labels["proportions"], (n, MAX_STATES))

    if n and (labels["behaviour"].min() < 0 or labels["behaviour"].max() >= len(BEHAVIOURS)):
        raise ValueError(f"behaviour must be a code between 0 and {len(BEHAVIOURS) - 1}")
    if n and (labels["num_states"].min() < 1 or labels["num_states"].max() > MAX_STATES):
        raise ValueError(f"num_states must be between 1 and {MAX_STATES}")
    if n:
        columns = np.arange(MAX_STATES)
        outside = labels["proportions"][columns >= labels["num_states"][:, None]]
        if np.any(outside != 0):
            raise ValueError("proportions must be 0 for the states an automaton does not have")
    return labels


def save_split(folder: str | Path, split: str, grids: np.ndarray, rules: np.ndarray,
               labels: dict[str, np.ndarray], generations: np.ndarray, final_state: np.ndarray) -> Path:
    """Write <split>.npz with N examples (see the arrays at the top of this file)."""
    _check_split(split)
    grids = np.asarray(grids)
    rules = np.asarray(rules)
    generations = np.asarray(generations)
    final_state = np.asarray(final_state)

    _check_shape("grids", grids, (None, None, None))
    n, rows, cols = grids.shape
    _check_shape("rules", rules, (n, None))
    _check_shape("generations", generations, (n, None, rows, cols))
    _check_shape("final_state", final_state, (n, rows, cols))
    if generations.shape[1] < 1:
        raise ValueError("generations must hold at least the initial state")
    labels = _check_labels(labels, n)

    num_states = labels["num_states"]
    _check_codes("grids", grids, num_states)
    _check_codes("generations", generations, num_states)
    _check_codes("final_state", final_state, num_states)
    if not np.array_equal(generations[:, 0], grids):
        raise ValueError("generations[:, 0] must be the initial states (grids)")

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{split}.npz"
    # codes are small numbers (at most MAX_STATES states), so one byte per cell is enough
    np.savez_compressed(
        path,
        grids=grids.astype(np.uint8),
        rules=rules.astype(np.float32),
        behaviour=labels["behaviour"].astype(np.int8),
        proportions=labels["proportions"].astype(np.float32),
        num_states=labels["num_states"].astype(np.uint8),
        start=labels["start"].astype(np.int32),
        length=labels["length"].astype(np.int32),
        rule_id=labels["rule_id"].astype(np.int32),
        generations=generations.astype(np.uint8),
        final_state=final_state.astype(np.uint8),
    )
    return path


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def load_info(folder: str | Path) -> dict[str, Any]:
    """Read info.json."""
    path = Path(folder) / INFO_FILE
    return json.loads(path.read_text(encoding="utf-8"))


def load_split(folder: str | Path, split: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """One part of the dataset, ready for a network.

    Returns (grids, rules, labels, info):
        grids  – (N, MAX_STATES, H, W) float32, the initial states, one-hot
        rules  – (N, RULE_DIM) float32
        labels – {"behaviour", "num_states", "start", "length", "rule_id"}: (N,) int64,
                 "proportions": (N, MAX_STATES) float32
        info   – the content of info.json
    """
    _check_split(split)
    info = load_info(folder)
    with np.load(Path(folder) / f"{split}.npz") as data:
        grids = encode(data["grids"].astype(np.int64), MAX_STATES)
        rules = data["rules"].astype(np.float32)
        labels = {}
        for key in LABEL_KEYS:
            labels[key] = data[key].astype(np.float32 if key == "proportions" else np.int64)
    return grids, rules, labels, info


def load_generations(folder: str | Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """The generations of one part, as state codes (uint8).

    Returns (generations, final_state):
        generations – (N, G + 1, H, W), the initial state and the first G generations
        final_state – (N, H, W), generation L
    """
    _check_split(split)
    with np.load(Path(folder) / f"{split}.npz") as data:
        return data["generations"], data["final_state"]
