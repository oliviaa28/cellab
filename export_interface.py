"""Write the data files read by the pages in interface/.

Usage (from the project folder):
    python export_interface.py                        files + palettes + the newest saved run
    python export_interface.py runs/<run folder> ...  files + palettes + these runs
    python export_interface.py --last 5               files + palettes + the 5 newest runs
    python export_interface.py --no-runs              only files + palettes

The pages are opened straight from disk (double click on interface/index.html), so
they cannot read the project folder themselves. This script copies what they need
into small JavaScript files:

    interface/data/files.js     automata/*.json and experiments/*.json, as text, and the
                                generation 0 of every experiment with a random start
    interface/data/palettes.js  interface/painting_palettes.json
    interface/data/runs.js      the saved runs of demo.py (runs/<folder>/), generation by generation

A run is read with cellab.storage.load_run, so the page "Rulari salvate" shows exactly
the generations computed by the Python engines (also for agents, 1D automata and
automata with numeric values).
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from cellab.conventions import PROJECT_ROOT
from cellab.initial_state import create_initial_state
from cellab.loader import load_files, safe_path
from cellab.storage import load_run

INTERFACE = PROJECT_ROOT / "interface"
DATA = INTERFACE / "data"
PALETTES = INTERFACE / "painting_palettes.json"
RUNS = PROJECT_ROOT / "runs"
META = "meta.json"        # every saved run folder has it (cellab/storage.py)

# A run with more cells than this (all stored generations together) is skipped:
# the page would load too slowly. Use storage "every" in the experiment for long runs.
MAX_CELLS = 20_000_000


def _write_js(path: Path, variable: str, data: Any, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    path.write_text(f"// Written by export_interface.py from {source}. Do not edit.\n"
                    f"window.{variable} = {text};\n", encoding="utf-8")


def project_files(root: Path = PROJECT_ROOT) -> dict[str, dict[str, str]]:
    """The text of every automaton and experiment, by its path relative to the project."""
    files: dict[str, dict[str, str]] = {"automata": {}, "experiments": {}}
    for folder in files:
        for path in sorted((root / folder).glob("*.json")):
            files[folder][f"{folder}/{path.name}"] = path.read_text(encoding="utf-8")
    return files


def _bytes_text(array: np.ndarray) -> str:
    """A grid of small integers (0..255) as base64, one byte per cell, row by row."""
    return base64.b64encode(np.ascontiguousarray(array, dtype=np.uint8).tobytes()).decode("ascii")


def random_starts(experiments: dict[str, str], root: Path = PROJECT_ROOT) -> dict[str, dict[str, Any]]:
    """Generation 0 of every experiment with a random start, built by cellab.initial_state.

    The page engine has its own random generator, so without these grids a random start
    in the browser would not be the one of the Python run with the same seed.
    Experiments that do not load (errors in the files) are left out.
    """
    starts = {}
    for path, text in experiments.items():
        cells = json.loads(text).get("initial_state", {}).get("cells", {})
        if cells.get("mode") != "random":
            continue
        loaded = load_files(path, root)
        if loaded["automaton"] is None:
            continue
        experiment = loaded["experiment"]
        seed = 0 if experiment["seed"] is None else int(experiment["seed"])
        grid = create_initial_state(loaded["automaton"], experiment, np.random.default_rng(seed))["cells"]
        starts[path] = {"rows": int(grid.shape[0]), "cols": int(grid.shape[1]), "cells": _bytes_text(grid)}
    return starts


def _scaled(matrices: list[np.ndarray]) -> tuple[list[str], float, float]:
    """Numeric values as bytes: 0 is the smallest value of the whole run, 255 the largest."""
    low = float(min(m.min() for m in matrices))
    high = float(max(m.max() for m in matrices))
    span = high - low or 1.0
    return [_bytes_text(np.rint((m - low) / span * 255)) for m in matrices], low, high


def export_run(run_dir: str | Path) -> dict[str, Any]:
    """One saved run in the form read by interface/runs.html."""
    loaded = load_run(run_dir)
    states = loaded["states"] or [loaded["last_state"]]
    if states[-1]["generation"] != loaded["last_state"]["generation"]:
        states = states + [loaded["last_state"]]

    first = np.asarray(states[0]["cells"])
    if first.ndim != 2:
        raise ValueError(f"{run_dir}: the cells of a generation must be a 2D grid")
    if int(max(np.max(st["cells"]) for st in states)) > 255:
        raise ValueError(f"{run_dir}: more than 256 states cannot be shown")

    values = {}
    for name in states[0].get("values", {}):
        grids, low, high = _scaled([np.asarray(st["values"][name], dtype=float) for st in states])
        values[name] = {"min": low, "max": high, "grids": grids}

    return {
        "folder": Path(run_dir).name,
        "created": loaded["meta"].get("created", ""),
        "automaton": loaded["automaton_raw"],
        "experiment": loaded["experiment_raw"],
        "rows": int(first.shape[0]),
        "cols": int(first.shape[1]),
        "generations": [int(st["generation"]) for st in states],
        "cells": [_bytes_text(st["cells"]) for st in states],
        "values": values,
        "agents": [[[a["type"], int(a["row"]), int(a["col"])] for a in st.get("agents", [])] for st in states],
    }


def newest_runs(count: int, runs: Path | None = None) -> list[Path]:
    """The newest saved runs (a run folder has a meta.json), newest first."""
    runs = RUNS if runs is None else runs
    if not runs.is_dir():
        return []
    found = [path for path in runs.iterdir() if (path / META).is_file()]
    return sorted(found, key=lambda path: (path / META).stat().st_mtime, reverse=True)[:count]


def _run_size(run_dir: Path) -> int:
    meta = json.loads((run_dir / META).read_text(encoding="utf-8"))
    experiment = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    world = experiment.get("world", {})
    return len(meta.get("stored_generations", [])) * int(world.get("rows", 1)) * int(world.get("cols", 1))


def _chosen_runs(args: argparse.Namespace) -> list[Path] | None:
    """The run folders to export, or None if one of them is not a run inside the project."""
    if args.no_runs:
        return []
    if not args.runs:
        return newest_runs(args.last)
    chosen = []
    for name in args.runs:
        path = safe_path(name, PROJECT_ROOT)
        if path is None or not (path / META).is_file():
            print(f"Not a saved run inside the project folder: {name}")
            return None
        chosen.append(path)
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the data files read by the pages in interface/.")
    parser.add_argument("runs", nargs="*", help="saved runs to show, e.g. runs/forest_fire_20261209_001")
    parser.add_argument("--last", type=int, default=1, help="without run folders: how many of the newest runs")
    parser.add_argument("--no-runs", action="store_true", help="do not touch interface/data/runs.js")
    args = parser.parse_args(argv)
    if args.last < 0:
        parser.error("--last must be 0 or more")

    chosen = _chosen_runs(args)
    if chosen is None:
        return 1

    files = project_files()
    files["random_starts"] = random_starts(files["experiments"])
    _write_js(DATA / "files.js", "CELLAB_FILES", files, "automata/ and experiments/")
    print(f"✓ {len(files['automata'])} automata, {len(files['experiments'])} experiments "
          f"({len(files['random_starts'])} random starts) -> interface/data/files.js")

    palettes = json.loads(PALETTES.read_text(encoding="utf-8"))
    _write_js(DATA / "palettes.js", "PALETTES", palettes["palettes"], "interface/painting_palettes.json")
    print(f"✓ {len(palettes['palettes'])} palettes -> interface/data/palettes.js")

    if args.no_runs:
        return 0
    exported = []
    for run_dir in chosen:
        if _run_size(run_dir) > MAX_CELLS:
            print(f"  skipped {run_dir.name}: too many stored cells (use storage 'every' for long runs)")
            continue
        try:
            exported.append(export_run(run_dir))
        except (ValueError, KeyError, OSError) as error:
            print(f"  skipped {run_dir.name}: {error}")
    _write_js(DATA / "runs.js", "CELLAB_RUNS", exported, "runs/")
    names = ", ".join(run["folder"] for run in exported) or "none (run demo.py first)"
    print(f"✓ runs -> interface/data/runs.js: {names}")
    print("Open interface/index.html in the browser (saved runs: interface/runs.html).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
