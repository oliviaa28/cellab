"""Tests for export_interface.py: the data files read by the pages in interface/."""

import base64
import json
import os

import numpy as np
import pytest

import export_interface
from cellab.initial_state import create_initial_state
from cellab.loader import load_files, read_json
from cellab.simulation import run
from cellab.storage import save_run


def decode(text, shape):
    return np.frombuffer(base64.b64decode(text), dtype=np.uint8).reshape(shape)


def read_js(path, variable):
    prefix = f"window.{variable} = "
    line = next(line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith(prefix))
    return json.loads(line[len(prefix):].rstrip(";"))


@pytest.fixture
def saved(tmp_path, monkeypatch):
    """Save the run of an experiment under tmp_path/runs/ and return its folder."""
    monkeypatch.setattr("cellab.storage._project_root", lambda: tmp_path)

    def save(experiment_path, generations, storage=None):
        loaded = load_files(experiment_path)
        automaton, experiment = loaded["automaton"], loaded["experiment"]
        rng = np.random.default_rng(experiment["seed"] or 0)
        state = create_initial_state(automaton, experiment, rng)
        result = run(automaton, state, generations, storage or {"mode": "all"}, rng=rng)
        raw_exp, _ = read_json(experiment_path)
        raw_aut, _ = read_json(raw_exp["automaton"])
        return save_run(raw_aut["name"], raw_aut, raw_exp, result), result

    return save


# ---------------------------------------------------------------------------
# the project files
# ---------------------------------------------------------------------------

def test_every_automaton_and_experiment_is_copied_as_text():
    files = export_interface.project_files()
    root = export_interface.PROJECT_ROOT
    for folder in ("automata", "experiments"):
        on_disk = sorted(f"{folder}/{path.name}" for path in (root / folder).glob("*.json"))
        assert sorted(files[folder]) == on_disk
    forest = files["automata"]["automata/forest_fire.json"]
    assert json.loads(forest) == read_json("automata/forest_fire.json")[0]


# ---------------------------------------------------------------------------
# one run
# ---------------------------------------------------------------------------

def test_the_cells_of_every_stored_generation_are_the_ones_of_the_engine(saved):
    run_dir, result = saved("experiments/forest_fire_manual.json", 4)
    exported = export_interface.export_run(run_dir)
    assert exported["generations"] == [0, 1, 2, 3, 4]
    assert exported["folder"] == run_dir.name
    assert exported["automaton"]["name"] == "Forest Fire"
    shape = (exported["rows"], exported["cols"])
    for text, state in zip(exported["cells"], result["states"]):
        assert np.array_equal(decode(text, shape), state["cells"])
    assert exported["values"] == {}
    assert exported["agents"] == [[] for _ in range(5)]


def test_the_last_state_is_shown_even_if_it_is_not_stored(saved):
    run_dir, result = saved("experiments/forest_fire_manual.json", 5, {"mode": "every", "every": 2})
    exported = export_interface.export_run(run_dir)
    assert exported["generations"] == [0, 2, 4, 5]
    last = decode(exported["cells"][-1], (exported["rows"], exported["cols"]))
    assert np.array_equal(last, result["last_state"]["cells"])


def test_numeric_values_go_from_0_to_255_over_the_whole_run(saved):
    run_dir, result = saved("experiments/sandpile_center.json", 30, {"mode": "every", "every": 10})
    grains = export_interface.export_run(run_dir)["values"]["grains"]
    stored = [state["values"]["grains"] for state in result["states"]]
    assert grains["min"] == min(float(m.min()) for m in stored)
    assert grains["max"] == max(float(m.max()) for m in stored)
    span = grains["max"] - grains["min"]
    for text, matrix in zip(grains["grids"], stored):
        expected = np.rint((matrix - grains["min"]) / span * 255)
        assert np.array_equal(decode(text, matrix.shape), expected)


def test_agents_are_type_row_and_column(saved):
    run_dir, result = saved("experiments/langtons_ant_center.json", 3)
    agents = export_interface.export_run(run_dir)["agents"]
    for exported, state in zip(agents, result["states"]):
        assert exported == [[a["type"], a["row"], a["col"]] for a in state["agents"]]


# ---------------------------------------------------------------------------
# the command
# ---------------------------------------------------------------------------

@pytest.fixture
def output(tmp_path, monkeypatch):
    monkeypatch.setattr(export_interface, "DATA", tmp_path / "data")
    monkeypatch.setattr(export_interface, "RUNS", tmp_path / "runs")
    return tmp_path / "data"


def test_the_newest_run_is_exported_by_default(saved, output):
    older, _ = saved("experiments/forest_fire_manual.json", 2)
    newer, _ = saved("experiments/crystal_growth_center.json", 2)
    stamp = (older / "meta.json").stat().st_mtime
    os.utime(newer / "meta.json", (stamp + 10, stamp + 10))

    assert export_interface.main([]) == 0
    runs = read_js(output / "runs.js", "CELLAB_RUNS")
    assert [r["folder"] for r in runs] == [newer.name]
    assert read_js(output / "files.js", "CELLAB_FILES")["automata"]
    assert read_js(output / "palettes.js", "PALETTES")[0]["colors"]

    assert export_interface.main(["--last", "5"]) == 0
    assert len(read_js(output / "runs.js", "CELLAB_RUNS")) == 2


def test_without_runs_the_page_gets_an_empty_list(output):
    assert export_interface.main([]) == 0
    assert read_js(output / "runs.js", "CELLAB_RUNS") == []


def test_no_runs_leaves_runs_js_alone(output):
    assert export_interface.main(["--no-runs"]) == 0
    assert (output / "files.js").exists()
    assert not (output / "runs.js").exists()


def test_a_folder_that_is_not_a_run_is_refused(output, capsys):
    assert export_interface.main(["automata"]) == 1
    assert export_interface.main(["../outside"]) == 1
    assert "Not a saved run" in capsys.readouterr().out
    assert not output.exists()


def test_a_run_too_big_for_the_page_is_skipped(saved, output, monkeypatch, capsys):
    saved("experiments/forest_fire_manual.json", 3)
    monkeypatch.setattr(export_interface, "MAX_CELLS", 10)
    assert export_interface.main([]) == 0
    assert read_js(output / "runs.js", "CELLAB_RUNS") == []
    assert "too many stored cells" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# random starts
# ---------------------------------------------------------------------------

def test_a_random_start_is_the_generation_0_of_the_python_run():
    files = export_interface.project_files()
    starts = export_interface.random_starts(files["experiments"])
    assert "experiments/brians_brain_random.json" in starts
    assert "experiments/forest_fire_statement.json" not in starts    # not random: the page builds it the same
    loaded = load_files("experiments/brians_brain_random.json")
    experiment = loaded["experiment"]
    state = create_initial_state(loaded["automaton"], experiment, np.random.default_rng(experiment["seed"]))
    start = starts["experiments/brians_brain_random.json"]
    assert np.array_equal(decode(start["cells"], (start["rows"], start["cols"])), state["cells"])


def test_an_experiment_with_errors_has_no_random_start(tmp_path):
    (tmp_path / "automata").mkdir()
    (tmp_path / "automata" / "bad.json").write_text('{"name": "bad"}', encoding="utf-8")
    experiment = {"format_version": "2.0", "automaton": "automata/bad.json",
                  "initial_state": {"cells": {"mode": "random", "proportions": {"A": 1}}}}
    texts = {"experiments/bad.json": json.dumps(experiment)}
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "bad.json").write_text(texts["experiments/bad.json"], encoding="utf-8")
    assert export_interface.random_starts(texts, tmp_path) == {}
