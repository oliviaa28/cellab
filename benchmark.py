"""benchmark.py – How fast the engines are, in milliseconds per generation.

Usage:
    python benchmark.py                 (every experiment, 50 generations each)
    python benchmark.py 200             (200 generations each)
    python benchmark.py 100 --size 200  (cell experiments on a 200 x 200 grid)

For each experiment: the grid size, the number of agents at the start, and the
average time of one generation (initial state not included).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from cellab.initial_state import create_initial_state
from cellab.loader import load_files
from cellab.simulation import step

PROJECT_ROOT = Path(__file__).resolve().parent


def measure(path: Path, generations: int, size: int | None) -> tuple[str, str, int, float] | None:
    """(grid size, kind, agents at the start, ms per generation) for one experiment."""
    result = load_files(path.relative_to(PROJECT_ROOT).as_posix(), project_root=PROJECT_ROOT)
    automaton, experiment = result["automaton"], result["experiment"]
    if automaton is None:
        return None
    if size is not None and automaton["kind"] == "cells" and experiment["initial_state"]["cells"]["mode"] in ("fill", "random"):
        experiment["world"]["rows"] = experiment["world"]["cols"] = size

    rng = np.random.default_rng(experiment["seed"] or 0)
    state = create_initial_state(automaton, experiment, rng)
    agents = len(state["agents"])
    started = time.perf_counter()
    for _ in range(generations):
        state = step(automaton, state, rng)
    elapsed = (time.perf_counter() - started) / generations * 1000
    shape = f"{state['cells'].shape[0]}x{state['cells'].shape[1]}"
    return shape, automaton["kind"], agents, elapsed


def main(argv: list[str]) -> int:
    generations = int(argv[0]) if argv and argv[0].isdigit() else 50
    size = int(argv[argv.index("--size") + 1]) if "--size" in argv else None

    print(f"{'experiment':34} {'grid':>9} {'kind':>7} {'agents':>7} {'ms/gen':>9}")
    for path in sorted((PROJECT_ROOT / "experiments").glob("*.json")):
        row = measure(path, generations, size)
        if row is None:
            print(f"{path.stem:34} (not valid)")
            continue
        shape, kind, agents, elapsed = row
        print(f"{path.stem:34} {shape:>9} {kind:>7} {agents:>7} {elapsed:9.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
