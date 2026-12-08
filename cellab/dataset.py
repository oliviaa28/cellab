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

What goes into a dataset is written in a configuration file (datasets/configs/*.json,
checked against schema/dataset.schema.json). Each entry points to an existing
experiment: its automaton, world and initial state are used, run many times with
different seeds. read_config() reads and checks such a file.

build_dataset() runs the simulations and writes one folder per automaton;
make_dataset.py is the command that does it from a configuration file.
"""

import copy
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
from cellab.loader import load_automaton, load_experiment, read_json
from cellab.questions import is_deterministic
from cellab.simulation import run
from cellab.validator import check_form, has_errors, make_issue, validate_automaton, validate_experiment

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


# The configuration file


def split_counts(simulations: int, split: dict[str, float]) -> dict[str, int]:
    """How many whole simulations go to each part.

    val and test are rounded, train gets the rest, so the three always add up
    to the number of simulations. Example: 200 with 0.7 / 0.15 / 0.15 -> 140 / 30 / 30.
    """
    val = round(simulations * split["val"])
    test = round(simulations * split["test"])
    return {"train": simulations - val - test, "val": val, "test": test}


def _check_proportions(config: dict) -> list:
    issues = []
    split = config["split"]
    total = split["train"] + split["val"] + split["test"]
   
    if abs(total - 1.0) > 1e-9:
        message = f"train + val + test must be 1, got {total:g}."
        issues.append(make_issue("SPLIT", ["split"], message))
        return issues

    for index, entry in enumerate(config["automata"]):
        counts = split_counts(entry["simulations"], split)
        empty = [part for part in SPLITS if counts[part] < 1]
        if empty:
            message = (f"{entry['simulations']} simulations are too few: "
                       f"{', '.join(empty)} would get no simulation")
            issues.append(make_issue("TOO_FEW_SIMULATIONS", ["automata", index, "simulations"], message))
    return issues


def _random_start(raw_exp: dict) -> bool:
    """True if the initial state changes with the seed."""
    initial = raw_exp["initial_state"]
    if initial["cells"]["mode"] == "random":
        return True
    for spec in initial.get("values", {}).values():
        if spec["mode"] == "random":
            return True
    return False


def _experiment_issue(issue: dict, index: int, experiment: str) -> dict:
    """An issue found inside an experiment or automaton file, shown at its entry in the configuration."""
    where = f" at {issue['where']}" if issue["where"] else ""
    message = f"{experiment}{where}: {issue['message']}"
    return make_issue(issue["code"], ["automata", index, "experiment"], message, issue["level"])


def _prepare_entry(entry: dict, index: int, project_root) -> tuple[dict | None, list]:
    """Read the experiment of one entry, apply the entry's changes and check the result.

    Returns (prepared entry, issues). The prepared entry is None if there is any error.
    """
    path = entry["experiment"]
    raw_exp, problem = read_json(path, project_root)
    if problem is not None:
        return None, [_experiment_issue(problem, index, path)]
    if not isinstance(raw_exp, dict) or not isinstance(raw_exp.get("automaton"), str):
        message = f"{path} is not an experiment (it needs an 'automaton' path)."
        return None, [make_issue("SCHEMA", ["automata", index, "experiment"], message)]

    raw_aut, problem = read_json(raw_exp["automaton"], project_root)
    if problem is not None:
        return None, [_experiment_issue(problem, index, path)]

    issues = []
    for issue in validate_automaton(raw_aut):
        issues.append(_experiment_issue(issue, index, raw_exp["automaton"]))
    if has_errors(issues):
        return None, issues
    if raw_aut["kind"] != "cells":
        message = (f"{raw_exp['automaton']} is an automaton with agents; "
                   f"the dataset only holds grids of cells.")
        return None, [make_issue("AGENTS_NOT_SUPPORTED", ["automata", index, "experiment"], message)]

    # the same experiment, with the size, parameters and length asked for here
    raw_exp = copy.deepcopy(raw_exp)
    raw_exp["world"].update(entry.get("world", {}))
    if "parameters" in entry:
        raw_exp["parameters"] = {**raw_exp.get("parameters", {}), **entry["parameters"]}
    raw_exp["generations"] = entry["steps"]
    raw_exp["storage"] = {"mode": "all"}
    raw_exp["seed"] = 0        # every simulation gets its own seed when the data is built

    for issue in validate_experiment(raw_exp, raw_aut):
        issues.append(_experiment_issue(issue, index, path))
    if has_errors(issues):
        return None, issues

    automaton = load_automaton(raw_aut, raw_exp)
    experiment = load_experiment(raw_exp, automaton)
    if is_deterministic(automaton) and not _random_start(raw_exp):
        message = (f"{path} always starts from the same grid and {raw_exp['automaton']} has no "
                   f"randomness, so all {entry['simulations']} simulations would be identical. "
                   f"Use an experiment with a random initial state.")
        issues.append(make_issue("SAME_START", ["automata", index, "experiment"], message))
        return None, issues

    prepared = {
        "experiment_path": path,
        "folder": Path(path).stem,
        "simulations": entry["simulations"],
        "steps": entry["steps"],
        "max_still_pairs": entry.get("max_still_pairs"),
        "raw_automaton": raw_aut,
        "raw_experiment": raw_exp,
        "automaton": automaton,
        "experiment": experiment,
    }
    return prepared, issues


def check_config(raw_config, project_root=PROJECT_ROOT) -> tuple[dict | None, list]:
    """Check a configuration already read from JSON.

    Returns (config, issues). config is None if there is any error; otherwise every
    entry of config["automata"] also holds its loaded automaton and experiment.
    """
    issues = check_form(raw_config, "dataset")
    if has_errors(issues):
        return None, issues

    issues += _check_proportions(raw_config)

    seen = {}
    for index, entry in enumerate(raw_config["automata"]):
        folder = Path(entry["experiment"]).stem
        
        if folder in seen:
            message = (f"{entry['experiment']} is used twice (also at /automata/{seen[folder]}); "
                       f"each experiment gets one folder in the dataset.")
            issues.append(make_issue("DUPLICATE_EXPERIMENT", ["automata", index, "experiment"], message))
        seen.setdefault(folder, index)

    prepared_entries = []
    for index, entry in enumerate(raw_config["automata"]):
        prepared, entry_issues = _prepare_entry(entry, index, project_root)
        issues += entry_issues
        prepared_entries.append(prepared)

    if has_errors(issues):
        return None, issues
    config = {
        "name": raw_config["name"],
        "seed": raw_config["seed"],
        "split": dict(raw_config["split"]),
        "automata": prepared_entries,
        "raw": raw_config,
    }
    return config, issues


def read_config(path, project_root=PROJECT_ROOT) -> tuple[dict | None, list]:
    """Read and check a configuration file. Returns (config, issues), like check_config."""
    raw_config, problem = read_json(path, project_root)
   
    if problem is not None:
        return None, [problem]
    return check_config(raw_config, project_root)


# ---------------------------------------------------------------------------
# Running the simulations
# ---------------------------------------------------------------------------

def simulation_rng(seed: int, folder: str, number: int) -> np.random.Generator:
    """The random generator of one simulation.

    It depends on the seed of the configuration, on the automaton (by its folder
    name, not by its place in the list, so adding an automaton changes nothing
    for the others) and on the number of the simulation.
    """
    automaton_key = zlib.crc32(folder.encode("utf-8"))
    return np.random.default_rng([seed, automaton_key, number])


def simulate(entry: dict, seed: int, number: int) -> np.ndarray:
    """Run simulation `number` of one configuration entry.

    Returns every generation, the initial one included: shape (steps + 1, H, W).
    """
    rng = simulation_rng(seed, entry["folder"], number)
    start = create_initial_state(entry["automaton"], entry["experiment"], rng)
    result = run(entry["automaton"], start, entry["steps"], {"mode": "all"}, rng=rng)
    return np.stack([state["cells"] for state in result["states"]])


# ---------------------------------------------------------------------------
# From simulations to pairs
# ---------------------------------------------------------------------------

def split_simulations(simulations: int, split: dict[str, float]) -> dict[str, range]:
    """The numbers of the simulations in each part: the first ones train, then val, then test.

    Whole simulations go to one part. Two generations of the same simulation look
    almost the same, so if one were in train and the next one in test, the test
    would be too easy.
    """
    counts = split_counts(simulations, split)
    first_val = counts["train"]
    first_test = first_val + counts["val"]
    return {
        "train": range(0, first_val),
        "val": range(first_val, first_test),
        "test": range(first_test, simulations),
    }


def pairs_of(grids: np.ndarray, max_still_pairs: int | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """The pairs (t, t+1) of one simulation.

    A pair is "still" when the grid did not change. A simulation that stops
    changing early would fill the dataset with copies of the same pair, so only
    the first max_still_pairs still pairs are kept (all of them if it is None).
    Returns (before, after, number of still pairs left out).
    """
    before, after = grids[:-1], grids[1:]
    if max_still_pairs is None:
        return before, after, 0
    still = np.all(before == after, axis=(1, 2))
    still_seen = np.cumsum(still)
    keep = ~still | (still_seen <= max_still_pairs)
    return before[keep], after[keep], int(np.count_nonzero(~keep))


def collect_pairs(entry: dict, seed: int, numbers) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Run the given simulations of one entry and put all their pairs together.

    Returns (before, after, counts): before and after have shape (N, H, W);
    counts says how many simulations ran, how many pairs were kept and left out.
    """
    all_before, all_after = [], []
    counts = {"simulations": 0, "pairs": 0, "still_pairs_left_out": 0}
    for number in numbers:
        before, after, left_out = pairs_of(simulate(entry, seed, number), entry["max_still_pairs"])
        all_before.append(before)
        all_after.append(after)
        counts["simulations"] += 1
        counts["pairs"] += len(before)
        counts["still_pairs_left_out"] += left_out
    if not all_before:
        rows, cols = entry["raw_experiment"]["world"]["rows"], entry["raw_experiment"]["world"]["cols"]
        empty = np.zeros((0, rows, cols), dtype=np.int64)
        return empty, empty.copy(), counts
    return np.concatenate(all_before), np.concatenate(all_after), counts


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


def _info(config: dict, entry: dict, parts: dict, counts: dict) -> dict:
    """What info.json says about the data of one automaton."""
    automaton = entry["automaton"]
    codes = automaton["state_codes"]
    states = sorted(codes, key=codes.get)             # names in code order: states[code]
    world = entry["raw_experiment"]["world"]
    return {
        "automaton": automaton["name"],
        "states": states,
        "boundary": world["boundary"],
        "outside_code": automaton["world"]["outside_code"],     # None for toroidal grids
        "neighborhood": automaton["neighborhood"]["type"],
        "rows": world["rows"],
        "cols": world["cols"],
        "experiment": entry["experiment_path"],
        "steps": entry["steps"],
        "max_still_pairs": entry["max_still_pairs"],
        "simulations": {part: [numbers.start, numbers.stop] for part, numbers in parts.items()},
        "counts": counts,
        "seed": config["seed"],
        "config_fingerprint": config_fingerprint(config["raw"]),
    }


def build_dataset(config: dict, output=DEFAULT_OUTPUT, overwrite: bool = False, report=None) -> Path:
    """Run every simulation of a checked configuration and write the dataset.

    Writes <output>/<name>/config.json (the configuration used) and, for every
    automaton, a folder with info.json and train.npz, val.npz, test.npz.
    An existing dataset with the same name is replaced only if overwrite is True.
    report, if given, is called after each automaton with (folder name, info).
    Returns the folder of the dataset.
    """
    output = Path(output)
    target = output / config["name"]
    if target.exists():
        if not overwrite:
            raise FileExistsError(f"{target} already exists; use overwrite to replace it.")
        shutil.rmtree(target)        # the name only has letters, digits, _ and -, so it stays in output

    target.mkdir(parents=True)
    (target / "config.json").write_text(
        json.dumps(config["raw"], indent=2, ensure_ascii=False), encoding="utf-8")

    for entry in config["automata"]:
        started = time.perf_counter()
        folder = target / entry["folder"]
        parts = split_simulations(entry["simulations"], config["split"])
        counts = {}
        for part, numbers in parts.items():
            before, after, counts[part] = collect_pairs(entry, config["seed"], numbers)
            save_split(folder, part, before, after)
        info = _info(config, entry, parts, counts)
        save_info(folder, info)
        if report is not None:
            report(entry["folder"], {**info, "seconds": time.perf_counter() - started})
    return target
