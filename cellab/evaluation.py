"""evaluation.py – How well a model answers the D3 questions (Deliverable 3).

A model is anything with

    model.predict(automaton, cells) -> {"behaviour": "stable" / "cycle" / "no_repeat",
                                        "probabilities": {behaviour: p},
                                        "proportions": {state name: share at generation L}}

so the network, the budget engine and the simple models below are measured by
the same code, on the same examples.

What is measured, on one part of the dataset (test: rules never seen in
training; known: the automata of the project):
    - the accuracy of the behaviour, overall and for each behaviour, and the confusion matrix;
    - the error of the proportions at generation L, and the same error in cells
      (question 4: how many cells of type X);
    - the time of one answer.

Simple models, always available:
    PerfectModel       – calls label_behaviour (the exact answer, for testing the evaluation)
    MostFrequentModel  – always the most frequent behaviour of train (the lower limit)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from cellab.behaviour import label_behaviour
from cellab.conventions import PROJECT_ROOT
from cellab.dataset import BEHAVIOURS, MAX_STATES, check_config, decode, load_info, load_split, proportions_vector


# ---------------------------------------------------------------------------
# Simple models
# ---------------------------------------------------------------------------

def _as_state(cells: np.ndarray) -> dict[str, Any]:
    return {"cells": np.asarray(cells, dtype=np.int64), "values": {}, "agents": [], "generation": 0}


def _certain(behaviour: str) -> dict[str, float]:
    return {name: float(name == behaviour) for name in BEHAVIOURS}


class PerfectModel:
    """The exact answer: label_behaviour with the limit of the dataset."""

    def __init__(self, limit: int):
        self.limit = limit

    def predict(self, automaton: dict[str, Any], cells: np.ndarray) -> dict[str, Any]:
        label = label_behaviour(automaton, _as_state(cells), np.random.default_rng(0), self.limit)
        return {"behaviour": label["behaviour"], "probabilities": _certain(label["behaviour"]),
                "proportions": label["proportions"]}


class MostFrequentModel:
    """Always the same behaviour; for the proportions it guesses that nothing changes.

    The proportions of the initial grid are the simplest guess that still depends
    on the example (a constant guess would not even match the number of states).
    """

    def __init__(self, behaviour: str):
        if behaviour not in BEHAVIOURS:
            raise ValueError(f"behaviour must be one of {', '.join(BEHAVIOURS)}, got {behaviour!r}")
        self.behaviour = behaviour

    @classmethod
    def from_labels(cls, behaviour_codes: np.ndarray) -> MostFrequentModel:
        """The most frequent behaviour of some labels (the first one on a tie)."""
        counts = np.bincount(np.asarray(behaviour_codes, dtype=np.int64), minlength=len(BEHAVIOURS))
        return cls(BEHAVIOURS[int(np.argmax(counts))])

    def predict(self, automaton: dict[str, Any], cells: np.ndarray) -> dict[str, Any]:
        cells = np.asarray(cells)
        proportions = {name: float(np.mean(cells == code)) for name, code in automaton["state_codes"].items()}
        return {"behaviour": self.behaviour, "probabilities": _certain(self.behaviour),
                "proportions": proportions}


def budget_fallback(labels: dict[str, np.ndarray], k: int) -> str:
    """The answer of the budget engine when it sees no repetition in k generations.

    It is the most frequent behaviour, in train, among the examples whose
    repetition is not seen in the first k generations (it is seen at generation
    start + length).
    """
    behaviour = np.asarray(labels["behaviour"])
    seen_at = np.asarray(labels["start"]) + np.asarray(labels["length"])
    unseen = (np.asarray(labels["start"]) < 0) | (seen_at > k)
    if not unseen.any():
        return "no_repeat"
    counts = np.bincount(behaviour[unseen], minlength=len(BEHAVIOURS))
    return BEHAVIOURS[int(np.argmax(counts))]


# ---------------------------------------------------------------------------
# Reading a dataset
# ---------------------------------------------------------------------------

def dataset_automata(folder, project_root=PROJECT_ROOT) -> dict[int, dict[str, Any]]:
    """rule_id -> the loaded automaton, in the world of the dataset.

    The automata are loaded again from the configuration copied in the dataset
    folder, exactly as the generator loaded them.
    """
    folder = Path(folder)
    raw_config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config, issues = check_config(raw_config, project_root)
    if config is None:
        messages = "; ".join(issue["message"] for issue in issues if issue["level"] == "error")
        raise ValueError(f"{folder / 'config.json'}: {messages}")
    by_name = {rule["name"]: rule["automaton"] for rule in config["rules"] + config["known"]}
    automata = {}
    for rule in load_info(folder)["rules"]:
        if rule["name"] not in by_name:
            raise ValueError(f"{rule['name']} is in info.json but not in config.json")
        automata[rule["rule_id"]] = by_name[rule["name"]]
    return automata


def load_part(folder, part: str) -> dict[str, Any]:
    """One part, as the evaluation uses it: the initial grids as state codes and the labels."""
    grids, _, labels, info = load_split(folder, part)
    cells = decode(grids) if len(grids) else np.zeros((0,) + grids.shape[2:], dtype=np.int64)
    return {"cells": cells, "labels": labels, "info": info, "examples": len(cells)}


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------

def predict_part(model, automata: dict[int, dict[str, Any]], data: dict[str, Any]) -> dict[str, np.ndarray]:
    """The answers of a model for every example of a part.

    Returns behaviour (N,) codes, proportions (N, MAX_STATES) at the index of the
    state codes, seconds (N,) the time of each answer.
    """
    count = data["examples"]
    behaviour = np.zeros(count, dtype=np.int64)
    proportions = np.zeros((count, MAX_STATES), dtype=np.float64)
    seconds = np.zeros(count, dtype=np.float64)
    for index in range(count):
        automaton = automata[int(data["labels"]["rule_id"][index])]
        started = time.perf_counter()
        answer = model.predict(automaton, data["cells"][index])
        seconds[index] = time.perf_counter() - started
        behaviour[index] = BEHAVIOURS.index(answer["behaviour"])
        proportions[index] = proportions_vector(answer["proportions"], automaton["state_codes"])
    return {"behaviour": behaviour, "proportions": proportions, "seconds": seconds}


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------

def confusion_matrix(true: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """(3, 3): row = the true behaviour, column = the predicted one."""
    size = len(BEHAVIOURS)
    matrix = np.zeros((size, size), dtype=np.int64)
    np.add.at(matrix, (np.asarray(true, dtype=np.int64), np.asarray(predicted, dtype=np.int64)), 1)
    return matrix


def behaviour_metrics(true: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    """Accuracy overall and for each behaviour (None if the part has no example of it)."""
    matrix = confusion_matrix(true, predicted)
    total = int(matrix.sum())
    per_class = {}
    for code, name in enumerate(BEHAVIOURS):
        examples = int(matrix[code].sum())
        per_class[name] = float(matrix[code, code] / examples) if examples else None
    return {
        "accuracy": float(np.trace(matrix) / total) if total else None,
        "per_class": per_class,
        "confusion": matrix,
    }


def proportion_errors(true: np.ndarray, predicted: np.ndarray, num_states: np.ndarray,
                      cells: int) -> dict[str, Any]:
    """The mean absolute error of the proportions, over the states each automaton has.

    cells_error is the same error in cells (question 4): mean_abs_error x cells of the grid.
    """
    true = np.asarray(true, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if not len(true):
        return {"mean_abs_error": None, "cells_error": None}
    present = np.arange(MAX_STATES) < np.asarray(num_states).reshape(-1, 1)
    per_example = (np.abs(true - predicted) * present).sum(axis=1) / present.sum(axis=1)
    error = float(per_example.mean())
    return {"mean_abs_error": error, "cells_error": error * cells}


def evaluate_part(model, automata: dict[int, dict[str, Any]], data: dict[str, Any]) -> dict[str, Any]:
    """Every measurement of one model on one part, with its predictions."""
    predictions = predict_part(model, automata, data)
    labels = data["labels"]
    cells = int(np.prod(data["cells"].shape[1:])) if data["examples"] else 0
    return {
        **behaviour_metrics(labels["behaviour"], predictions["behaviour"]),
        **proportion_errors(labels["proportions"], predictions["proportions"], labels["num_states"], cells),
        "seconds_per_example": float(predictions["seconds"].mean()) if data["examples"] else None,
        "examples": data["examples"],
        "predictions": predictions,
    }


def per_automaton(data: dict[str, Any], predictions: dict[str, np.ndarray],
                  names: dict[int, str]) -> list[dict[str, Any]]:
    """The results of one model for each automaton of a part (the table of the known automata)."""
    labels = data["labels"]
    rows = []
    for rule_id in sorted(set(int(value) for value in labels["rule_id"])):
        chosen = labels["rule_id"] == rule_id
        true = labels["behaviour"][chosen]
        guessed = predictions["behaviour"][chosen]
        cells = int(np.prod(data["cells"].shape[1:]))
        errors = proportion_errors(labels["proportions"][chosen], predictions["proportions"][chosen],
                                   labels["num_states"][chosen], cells)
        rows.append({
            "automaton": names[rule_id],
            "examples": int(chosen.sum()),
            "accuracy": float(np.mean(true == guessed)),
            "true": {name: int(np.sum(true == code)) for code, name in enumerate(BEHAVIOURS)},
            "predicted": {name: int(np.sum(guessed == code)) for code, name in enumerate(BEHAVIOURS)},
            "mean_abs_error": errors["mean_abs_error"],
        })
    return rows
