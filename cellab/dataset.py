"""dataset.py – The generation datasets used by the neural network experiments (Deliverable 3).

A dataset holds pairs (generation t, generation t+1) of one automaton. Every part
of the experiment reads and writes it only through the functions below, so the
model, the evaluation and the classification all see the data in the same form.

Layout of one dataset folder (one automaton):

    <folder>/
        info.json   – what the data is: "automaton" (name), "states" (state names,
                      in code order), "boundary"; any other keys are kept as they are
        train.npz   – arrays "before" and "after", shape (N, H, W), state codes
        val.npz     – the same, for validation
        test.npz    – the same, for the final test

"before"[i] is a generation and "after"[i] is the generation that follows it.
1D automata are stored like 2D ones, with H = 1.

For the network, a grid of codes becomes one channel per state (one-hot):
encode() does this, decode() turns the network output back into codes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


SPLITS = ("train", "val", "test")

REQUIRED_INFO_KEYS = ("automaton", "states", "boundary")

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


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}, got {split!r}")


def save_info(folder: str | Path, info: dict[str, Any]) -> Path:
    """Write info.json. It must have at least "automaton", "states" and "boundary"."""
    missing = [key for key in REQUIRED_INFO_KEYS if key not in info]
    if missing:
        raise ValueError(f"info is missing: {', '.join(missing)}")
    if not info["states"]:
        raise ValueError("info['states'] must list at least one state")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / INFO_FILE
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def save_split(folder: str | Path, split: str, before: np.ndarray, after: np.ndarray) -> Path:
    """Write <split>.npz with the pairs (before[i], after[i])."""
    _check_split(split)
    before = np.asarray(before)
    after = np.asarray(after)
    if before.ndim != 3:
        raise ValueError(f"before must have shape (N, H, W), got {before.shape}")
    if before.shape != after.shape:
        raise ValueError(f"before and after must have the same shape, got {before.shape} and {after.shape}")
    if before.size and min(before.min(), after.min()) < 0:
        raise ValueError("cell codes must not be negative")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{split}.npz"
    # codes are small numbers (at most a few states), so one byte per cell is enough
    np.savez_compressed(path, before=before.astype(np.uint8), after=after.astype(np.uint8))
    return path


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def load_info(folder: str | Path) -> dict[str, Any]:
    """Read info.json and add "num_states" (the number of state names)."""
    path = Path(folder) / INFO_FILE
    info = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED_INFO_KEYS if key not in info]
    if missing:
        raise ValueError(f"{path} is missing: {', '.join(missing)}")
    info["num_states"] = len(info["states"])
    return info


def load_pairs(folder: str | Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """The raw pairs of one split, as state codes: before (N, H, W), after (N, H, W)."""
    _check_split(split)
    with np.load(Path(folder) / f"{split}.npz") as data:
        return data["before"].astype(np.int64), data["after"].astype(np.int64)


def load_split(folder: str | Path, split: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """One split, ready for a network.

    Returns (X, Y, info):
        X    – (N, num_states, H, W) float32, generation t, one-hot
        Y    – (N, H, W) int64, generation t+1, state codes
        info – the content of info.json, with "num_states" added
    """
    _check_split(split)
    info = load_info(folder)
    before, after = load_pairs(folder, split)
    return encode(before, info["num_states"]), after, info
