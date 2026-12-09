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

What goes into a dataset is written in a configuration file (datasets/configs/*.json,
checked against schema/dataset.schema.json): a folder of random rules, split
between train, val and test by rule, and a few known automata of the project,
kept apart for the final test. Every automaton runs in the same toroidal world,
from random initial states. read_config() reads and checks such a file;
build_dataset() makes every example and writes the dataset folder;
write_questions() adds the questions of the submission with their exact answers.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from cellab.conventions import PROJECT_ROOT
from cellab.initial_state import create_initial_state
from cellab.loader import load_automaton, load_experiment, read_json, safe_path
from cellab.questions import is_deterministic
from cellab.simulation import run
from cellab.validator import check_form, has_errors, make_issue, validate_automaton, validate_experiment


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


# ---------------------------------------------------------------------------
# The configuration file
# ---------------------------------------------------------------------------

DEFAULT_GENERATIONS = 10


def split_counts(total: int, split: dict[str, float]) -> dict[str, int]:
    """How many whole rules go to each part.

    val and test are rounded, train gets the rest, so the three always add up
    to the total. Example: 1000 with 0.7 / 0.15 / 0.15 -> 700 / 150 / 150.
    """
    val = round(total * split["val"])
    test = round(total * split["test"])
    return {"train": total - val - test, "val": val, "test": test}


def _check_split_sum(split: dict) -> list:
    total = split["train"] + split["val"] + split["test"]
    if abs(total - 1.0) > 1e-9:
        message = f"train + val + test must be 1, got {total:g}."
        return [make_issue("SPLIT", ["split"], message)]
    return []


def _file_issue(issue: dict, path: list, file: str) -> dict:
    """An issue found inside an automaton or experiment file, shown where the configuration names it."""
    where = f" at {issue['where']}" if issue["where"] else ""
    return make_issue(issue["code"], path, f"{file}{where}: {issue['message']}", issue["level"])


def _family_problem(raw_aut: dict) -> str | None:
    """Why an automaton is not one the experiment can use, or None if it is."""
    if raw_aut["kind"] != "cells":
        return "it has agents; the experiment only uses grids of cells"
    if raw_aut.get("variables"):
        return "it has number variables; the experiment only uses states"
    neighborhood = raw_aut["neighborhood"]
    if neighborhood["type"] != "moore" or neighborhood.get("radius", 1) != 1:
        return "the experiment only uses the Moore neighborhood with radius 1"
    if not 2 <= len(raw_aut["states"]) <= MAX_STATES:
        return f"it has {len(raw_aut['states'])} states; the experiment uses 2 to {MAX_STATES}"
    return None


def common_experiment(automaton_path: str, raw_aut: dict, world: dict, limit: int,
                      parameters: dict | None = None) -> dict:
    """The experiment every example of an automaton runs in.

    The same toroidal world for every automaton, a random initial state (the
    proportions here are only a placeholder: every example gets its own) and
    the generations needed for the labels.
    """
    names = [state["name"] for state in raw_aut["states"]]
    raw_exp = {
        "format_version": "2.0",
        "automaton": automaton_path,
        "world": {"rows": world["rows"], "cols": world["cols"], "boundary": "toroidal"},
        "initial_state": {"cells": {"mode": "random", "proportions": {name: 1 / len(names) for name in names}}},
        "generations": limit,
        "storage": {"mode": "all"},
        "seed": 0,
    }
    if parameters:
        raw_exp["parameters"] = dict(parameters)
    return raw_exp


def _prepare_rule(automaton_path: str, parameters: dict, raw_config: dict, path: list,
                  project_root, keep_warnings: bool = True) -> tuple[dict | None, list]:
    """Read one automaton, check that the experiment can use it and load it in the common world.

    Returns (rule, issues); rule is None if there is any error.
    """
    raw_aut, problem = read_json(automaton_path, project_root)
    if problem is not None:
        return None, [_file_issue(problem, path, automaton_path)]

    issues = []
    for issue in validate_automaton(raw_aut):
        if keep_warnings or issue["level"] == "error":
            issues.append(_file_issue(issue, path, automaton_path))
    if has_errors(issues):
        return None, issues

    reason = _family_problem(raw_aut)
    if reason is not None:
        return None, issues + [make_issue("NOT_IN_FAMILY", path, f"{automaton_path}: {reason}.")]

    raw_exp = common_experiment(automaton_path, raw_aut, raw_config["world"], raw_config["limit"], parameters)
    for issue in validate_experiment(raw_exp, raw_aut):
        if keep_warnings or issue["level"] == "error":
            issues.append(_file_issue(issue, path, automaton_path))
    if has_errors(issues):
        return None, issues

    automaton = load_automaton(raw_aut, raw_exp)
    if not is_deterministic(automaton):
        message = f"{automaton_path}: it has random rules; the experiment only uses deterministic automata."
        return None, issues + [make_issue("NOT_IN_FAMILY", path, message)]

    rule = {
        "automaton_path": automaton_path,
        "automaton_name": raw_aut["name"],
        "states": [state["name"] for state in raw_aut["states"]],
        "raw_automaton": raw_aut,
        "raw_experiment": raw_exp,
        "automaton": automaton,
        "experiment": load_experiment(raw_exp, automaton),
    }
    return rule, issues


def _automaton_files(spec: dict, project_root) -> tuple[list[str], list]:
    """The automaton files of the random rules, as paths relative to the project."""
    path = ["random_automata", "folder"]
    folder = safe_path(spec["folder"], project_root)
    if folder is None:
        message = f"{spec['folder']} is outside the project folder."
        return [], [make_issue("PATH_OUTSIDE_PROJECT", path, message)]
    if not folder.is_dir():
        message = f"{spec['folder']} is not a folder."
        return [], [make_issue("RANDOM_AUTOMATA_FOLDER", path, message)]

    files = []
    for file in sorted(folder.glob("*.json")):
        files.append((Path(spec["folder"]) / file.name).as_posix())
    wanted = spec.get("count", len(files))
    if not files or wanted > len(files):
        message = f"{spec['folder']} has {len(files)} automaton files, {wanted} are needed."
        return [], [make_issue("NOT_ENOUGH_AUTOMATA", ["random_automata"], message)]
    return files[:wanted], []


def _random_rules(raw_config: dict, project_root) -> tuple[list, list]:
    spec = raw_config["random_automata"]
    files, issues = _automaton_files(spec, project_root)
    if issues:
        return [], issues

    counts = split_counts(len(files), raw_config["split"])
    empty = [part for part, count in counts.items() if count < 1]
    if empty:
        message = f"{len(files)} rules are too few: {', '.join(empty)} would get no rule."
        issues.append(make_issue("TOO_FEW_RULES", ["random_automata"], message))

    rules = []
    for file in files:
        # generated files: only their errors are shown, a warning on each of hundreds of files would hide them
        rule, rule_issues = _prepare_rule(file, {}, raw_config, ["random_automata", "folder"],
                                          project_root, keep_warnings=False)
        issues += rule_issues
        if rule is not None:
            rule["name"] = Path(file).stem
            rule["starts"] = spec["starts"]
            rules.append(rule)
    return rules, issues


def _known_automata(raw_config: dict, project_root) -> tuple[list, list]:
    issues = []
    known = []
    seen = {}
    for index, entry in enumerate(raw_config.get("known", [])):
        path = ["known", index, "experiment"]
        name = Path(entry["experiment"]).stem
        if name in seen:
            message = f"{entry['experiment']} is used twice (also at /known/{seen[name]})."
            issues.append(make_issue("DUPLICATE_EXPERIMENT", path, message))
            continue
        seen[name] = index

        raw_exp, problem = read_json(entry["experiment"], project_root)
        if problem is not None:
            issues.append(_file_issue(problem, path, entry["experiment"]))
            continue
        if not isinstance(raw_exp, dict) or not isinstance(raw_exp.get("automaton"), str):
            message = f"{entry['experiment']} is not an experiment (it needs an 'automaton' path)."
            issues.append(make_issue("SCHEMA", path, message))
            continue

        parameters = {**raw_exp.get("parameters", {}), **entry.get("parameters", {})}
        rule, rule_issues = _prepare_rule(raw_exp["automaton"], parameters, raw_config, path, project_root)
        issues += rule_issues
        if rule is not None:
            rule["name"] = name
            rule["starts"] = entry["starts"]
            known.append(rule)
    return known, issues


def check_config(raw_config, project_root=PROJECT_ROOT) -> tuple[dict | None, list]:
    """Check a configuration already read from JSON.

    Returns (config, issues). config is None if there is any error; otherwise
    config["rules"] (the random rules) and config["known"] hold every automaton
    loaded in the common world, with its name and its number of initial states.
    """
    issues = check_form(raw_config, "dataset")
    if has_errors(issues):
        return None, issues

    issues += _check_split_sum(raw_config["split"])
    generations = raw_config.get("generations", DEFAULT_GENERATIONS)
    if generations > raw_config["limit"]:
        message = f"{generations} generations are kept, but only {raw_config['limit']} are simulated (limit)."
        issues.append(make_issue("TOO_MANY_GENERATIONS", ["generations"], message))

    rules, rule_issues = _random_rules(raw_config, project_root)
    known, known_issues = _known_automata(raw_config, project_root)
    issues += rule_issues + known_issues
    if has_errors(issues):
        return None, issues

    config = {
        "name": raw_config["name"],
        "seed": raw_config["seed"],
        "split": dict(raw_config["split"]),
        "world": dict(raw_config["world"]),
        "limit": raw_config["limit"],
        "generations": generations,
        "rules": rules,
        "known": known,
        "raw": raw_config,
    }
    return config, issues


def read_config(path, project_root=PROJECT_ROOT) -> tuple[dict | None, list]:
    """Read and check a configuration file. Returns (config, issues), like check_config."""
    raw_config, problem = read_json(path, project_root)
    if problem is not None:
        return None, [problem]
    return check_config(raw_config, project_root)


def describe(config: dict) -> list[str]:
    """What a checked configuration will generate, in a few lines of text."""
    world = config["world"]
    counts = split_counts(len(config["rules"]), config["split"])
    starts = config["rules"][0]["starts"]
    lines = [
        f"world {world['rows']} x {world['cols']} (toroidal), limit {config['limit']}, "
        f"first {config['generations']} generations kept",
        f"random rules: {len(config['rules'])} from {config['raw']['random_automata']['folder']}, "
        f"train / val / test: {counts['train']} / {counts['val']} / {counts['test']}, "
        f"{starts} initial states each -> {len(config['rules']) * starts} examples",
    ]
    if config["known"]:
        names = ", ".join(f"{rule['name']} ({rule['starts']})" for rule in config["known"])
        total = sum(rule["starts"] for rule in config["known"])
        lines.append(f"known: {names} -> {total} examples")
    return lines


# ---------------------------------------------------------------------------
# One example
# ---------------------------------------------------------------------------

RULE_DIM = 2640         # length of the rule vector given by encode_rule (cellab/rule_encoding.py)


def example_rng(seed: int, name: str, number: int) -> np.random.Generator:
    """The random generator of one example.

    It depends on the seed of the configuration, on the automaton (by its name,
    not by its place in the list, so adding an automaton changes nothing for the
    others) and on the number of the example.
    """
    name_key = zlib.crc32(name.encode("utf-8"))
    return np.random.default_rng([seed, name_key, number])


def random_proportions(names: list[str], rng: np.random.Generator) -> dict[str, float]:
    """A random share for every state, adding up to 1 (every mix is equally likely)."""
    shares = rng.dirichlet(np.ones(len(names)))
    return {name: float(share) for name, share in zip(names, shares)}


def make_example(rule: dict, config: dict, number: int, label_behaviour) -> dict:
    """Example number `number` of one rule: a random initial state, its first generations and its label.

    label_behaviour(automaton, state, rng, limit) is the function that gives the label
    (the real one, or fake_label_behaviour while the real one is not ready).
    """
    rng = example_rng(config["seed"], rule["name"], number)
    automaton = rule["automaton"]

    # 1. the initial state, with random proportions of the states
    proportions = random_proportions(rule["states"], rng)
    experiment = {**rule["experiment"], "initial_state": {"cells": {"mode": "random", "proportions": proportions}}}
    state = create_initial_state(automaton, experiment, rng)

    # 2. the first generations
    result = run(automaton, state, config["generations"], {"mode": "all"}, rng=rng)
    generations = np.stack([step_state["cells"] for step_state in result["states"]])

    # 3. the label
    label = label_behaviour(automaton, state, rng, config["limit"])

    return {
        "number": number,
        "start_proportions": proportions,
        "grid": state["cells"],
        "generations": generations,
        "final_state": np.asarray(label["final_state"]),
        "behaviour": BEHAVIOURS.index(label["behaviour"]),
        "start": -1 if label["start"] is None else label["start"],
        "length": -1 if label["length"] is None else label["length"],
        "proportions": proportions_vector(label["proportions"], automaton["state_codes"]),
        "num_states": len(rule["states"]),
    }


# ---------------------------------------------------------------------------
# Fake pieces, until the real ones are ready
# ---------------------------------------------------------------------------

def fake_encode_rule(_automaton: dict) -> np.ndarray:
    """Stands in for encode_rule: a vector of zeros with the right length (the automaton is not used)."""
    return np.zeros(RULE_DIM, dtype=np.float32)


def fake_label_behaviour(automaton: dict, state: dict, rng: np.random.Generator, limit: int) -> dict:
    """Stands in for label_behaviour: a random label with the right form.

    The final state is a random grid and the proportions are counted on it.
    """
    behaviour = BEHAVIOURS[int(rng.integers(len(BEHAVIOURS)))]
    if behaviour == "stable":
        start, length = int(rng.integers(limit)), 1
    elif behaviour == "cycle":
        start, length = int(rng.integers(limit)), int(rng.integers(2, 10))
    else:
        start, length = None, None

    names = list(automaton["state_codes"])
    final_state = rng.integers(len(names), size=state["cells"].shape)
    proportions = {}
    for code, name in enumerate(names):
        proportions[name] = float(np.mean(final_state == code))

    return {"behaviour": behaviour, "start": start, "length": length,
            "proportions": proportions, "final_state": final_state}


# ---------------------------------------------------------------------------
# Writing the whole dataset
# ---------------------------------------------------------------------------

DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "generated"


def config_fingerprint(raw_config: dict) -> str:
    """A short code computed from the configuration: the same configuration, the same code.

    It is written in every info.json, so anyone can check that two copies of a
    dataset were made from the same configuration.
    """
    text = json.dumps(raw_config, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


MIN_CLASS_SHARE = 0.15      # below this, a behaviour is too rare for the network to learn it well


def split_rules(names: list[str], split: dict[str, float], seed: int) -> dict[str, list[str]]:
    """Which rules go to train, val and test.

    The names are put in order, shuffled with the seed and cut by split_counts,
    so every rule goes to exactly one part, the same way every time.
    """
    order = sorted(names)
    np.random.default_rng(seed).shuffle(order)
    counts = split_counts(len(order), split)
    end_train = counts["train"]
    end_val = end_train + counts["val"]
    return {"train": order[:end_train], "val": order[end_train:end_val], "test": order[end_val:]}


def make_part(rules: list[dict], config: dict, rule_ids: dict[str, int],
              encode_rule, label_behaviour) -> dict:
    """All the examples of some rules, as the arrays save_split() writes."""
    rows, cols = config["world"]["rows"], config["world"]["cols"]
    grids, vectors, generations, final_states = [], [], [], []
    labels = {key: [] for key in LABEL_KEYS}

    for rule in rules:
        vector = encode_rule(rule["automaton"])        # once per rule, the same for all its examples
        for number in range(rule["starts"]):
            example = make_example(rule, config, number, label_behaviour)
            grids.append(example["grid"])
            vectors.append(vector)
            generations.append(example["generations"])
            final_states.append(example["final_state"])
            for key in LABEL_KEYS:
                if key == "rule_id":
                    labels[key].append(rule_ids[rule["name"]])
                else:
                    labels[key].append(example[key])

    if not grids:       # a part with no example (no known automata, for example)
        return {
            "grids": np.zeros((0, rows, cols)),
            "rules": np.zeros((0, RULE_DIM)),
            "labels": {key: np.zeros((0, MAX_STATES) if key == "proportions" else 0) for key in LABEL_KEYS},
            "generations": np.zeros((0, config["generations"] + 1, rows, cols)),
            "final_state": np.zeros((0, rows, cols)),
        }
    return {
        "grids": np.stack(grids),
        "rules": np.stack(vectors),
        "labels": {key: np.array(values) for key, values in labels.items()},
        "generations": np.stack(generations),
        "final_state": np.stack(final_states),
    }


def behaviour_counts(behaviour: np.ndarray) -> dict[str, int]:
    """How many examples of each behaviour: {"stable": ..., "cycle": ..., "no_repeat": ...}."""
    counts = {}
    for code, name in enumerate(BEHAVIOURS):
        counts[name] = int(np.sum(behaviour == code))
    return counts


def class_warnings(counts: dict[str, int]) -> list[str]:
    """A warning for every behaviour with less than MIN_CLASS_SHARE of the examples."""
    total = sum(counts.values())
    warnings = []
    for name, count in counts.items():
        if total and count / total < MIN_CLASS_SHARE:
            warnings.append(f"only {count / total:.0%} of the examples are '{name}' "
                            f"(less than {MIN_CLASS_SHARE:.0%})")
    return warnings


def build_dataset(config: dict, encode_rule, label_behaviour, output=DEFAULT_OUTPUT,
                  overwrite: bool = False, report=None) -> Path:
    """Make every example and write the dataset folder <output>/<name>/.

    encode_rule and label_behaviour are the real functions, or fake_encode_rule and
    fake_label_behaviour while the real ones are not ready.
    report(part, info_of_part), if given, is called after each part is written.
    Returns the folder of the dataset.
    """
    # the name comes from the configuration file, so the folder is checked to stay inside output
    target = safe_path(config["name"], output)
    if target is None:
        raise ValueError(f"the dataset name {config['name']!r} must give a folder inside {output}")
    if target.exists():
        if not overwrite:
            raise FileExistsError(f"{target} already exists.")
        shutil.rmtree(target)       # nothing left from an older configuration
    started = time.perf_counter()

    # every rule gets a number; the known automata come after the random rules
    all_rules = config["rules"] + config["known"]
    rule_ids = {rule["name"]: number for number, rule in enumerate(all_rules)}
    by_name = {rule["name"]: rule for rule in config["rules"]}

    names = split_rules(list(by_name), config["split"], config["seed"])
    rules_of_part = {part: [by_name[name] for name in names[part]] for part in ("train", "val", "test")}
    rules_of_part["known"] = config["known"]

    parts = {}
    random_counts = dict.fromkeys(BEHAVIOURS, 0)
    for part in SPLITS:
        arrays = make_part(rules_of_part[part], config, rule_ids, encode_rule, label_behaviour)
        save_split(target, part, arrays["grids"], arrays["rules"], arrays["labels"],
                   arrays["generations"], arrays["final_state"])
        counts = behaviour_counts(arrays["labels"]["behaviour"])
        parts[part] = {
            "rules": [rule["name"] for rule in rules_of_part[part]],
            "examples": len(arrays["grids"]),
            "behaviours": counts,
        }
        if part != "known":
            for name in BEHAVIOURS:
                random_counts[name] += counts[name]
        if report is not None:
            report(part, parts[part])

    rules_info = []
    for rule in all_rules:
        part = next(name for name in SPLITS if rule["name"] in parts[name]["rules"])
        rules_info.append({"rule_id": rule_ids[rule["name"]], "name": rule["name"],
                           "automaton": rule["automaton_name"], "file": rule["automaton_path"],
                           "states": rule["states"], "part": part})

    info = {
        "name": config["name"],
        "seed": config["seed"],
        "world": {**config["world"], "boundary": "toroidal"},
        "limit": config["limit"],
        "generations": config["generations"],
        "max_states": MAX_STATES,
        "behaviours": list(BEHAVIOURS),
        "parts": parts,
        "rules": rules_info,
        "warnings": class_warnings(random_counts),
        "fake": encode_rule is fake_encode_rule or label_behaviour is fake_label_behaviour,
        "seconds": round(time.perf_counter() - started, 1),
        "config_fingerprint": config_fingerprint(config["raw"]),
    }
    save_info(target, info)
    (target / "config.json").write_text(json.dumps(config["raw"], indent=2, ensure_ascii=False), encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# Questions and answers, for the submission
# ---------------------------------------------------------------------------

QUESTIONS_FILE = "questions.json"

QUESTION_TEXT = {
    2: "Does the system become stable within {limit} generations, and from which generation?",
    4: "How many cells of each state are there after {limit} generations?",
    5: "Does the system enter a cycle within {limit} generations? From which generation, "
       "and how long is the cycle? (a stable state is a cycle of length 1)",
}


def exact_answers(labels: dict[str, np.ndarray], i: int, states: list[str], cells: int, limit: int) -> list[dict]:
    """Questions 2, 4 and 5 for example i, with the exact answers read from its labels."""
    behaviour = BEHAVIOURS[int(labels["behaviour"][i])]
    start = int(labels["start"][i])
    length = int(labels["length"][i])
    stable = behaviour == "stable"
    repeats = behaviour != "no_repeat"

    counts = {}
    for code, name in enumerate(states):
        counts[name] = round(float(labels["proportions"][i][code]) * cells)

    return [
        {"question": 2, "text": QUESTION_TEXT[2].format(limit=limit),
         "exact": {"stable": stable, "from_generation": start if stable else None}},
        {"question": 4, "text": QUESTION_TEXT[4].format(limit=limit),
         "exact": counts},
        {"question": 5, "text": QUESTION_TEXT[5].format(limit=limit),
         "exact": {"cycle": repeats,
                   "from_generation": start if repeats else None,
                   "length": length if repeats else None}},
    ]


def questions_and_answers(folder: str | Path, parts=("test", "known")) -> dict:
    """The questions of the submission for every example of some parts, with the exact answers.

    Every example also has its initial state (one string of state codes per row)
    and its number among the examples of its rule: make_example(rule, config, number)
    makes it again from the configuration.
    """
    info = load_info(folder)
    rules = {rule["rule_id"]: rule for rule in info["rules"]}
    cells = info["world"]["rows"] * info["world"]["cols"]

    examples = []
    for part in parts:
        _, _, labels, _ = load_split(folder, part)
        generations, _ = load_generations(folder, part)
        numbers = {}        # the examples of a rule are written one after the other: 0, 1, 2, ...
        for i, rule_id in enumerate(labels["rule_id"].tolist()):
            rule = rules[rule_id]
            number = numbers.get(rule_id, 0)
            numbers[rule_id] = number + 1
            examples.append({
                "part": part,
                "rule": rule["name"],
                "automaton": rule["automaton"],
                "file": rule["file"],
                "states": rule["states"],
                "example": number,
                "initial_state": ["".join(str(code) for code in row) for row in generations[i, 0]],
                "questions": exact_answers(labels, i, rule["states"], cells, info["limit"]),
            })

    return {
        "dataset": info["name"],
        "seed": info["seed"],
        "config_fingerprint": info["config_fingerprint"],
        "world": info["world"],
        "limit": info["limit"],
        "fake": info["fake"],
        "examples": examples,
    }


def write_questions(folder: str | Path, parts=("test", "known")) -> Path:
    """Write questions.json in the dataset folder."""
    path = Path(folder) / QUESTIONS_FILE
    content = questions_and_answers(folder, parts)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
