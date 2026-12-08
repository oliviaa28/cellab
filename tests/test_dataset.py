"""Tests for cellab/dataset.py: one-hot encoding and the dataset folder format."""

import json

import numpy as np
import pytest

from cellab.dataset import (
    decode, encode, load_info, load_pairs, load_split, save_info, save_split,
)


INFO = {"automaton": "Brian's Brain", "states": ["OFF", "ON", "DYING"], "boundary": "toroidal"}


def _random_pairs(rng, n=6, rows=5, cols=7, num_states=3):
    before = rng.integers(0, num_states, size=(n, rows, cols))
    after = rng.integers(0, num_states, size=(n, rows, cols))
    return before, after


# ---------------------------------------------------------------------------
# encode / decode
# ---------------------------------------------------------------------------

def test_encode_one_grid():
    cells = np.array([[0, 1, 2],
                      [1, 0, 0]])
    channels = encode(cells, 3)
    assert channels.shape == (3, 2, 3)
    assert channels.dtype == np.float32
    assert channels[0].tolist() == [[1, 0, 0], [0, 1, 1]]
    assert channels[1].tolist() == [[0, 1, 0], [1, 0, 0]]
    assert channels[2].tolist() == [[0, 0, 1], [0, 0, 0]]


def test_encode_a_batch():
    cells = np.zeros((4, 5, 6), dtype=np.int64)
    channels = encode(cells, 2)
    assert channels.shape == (4, 2, 5, 6)
    assert channels[:, 0].min() == 1.0
    assert channels[:, 1].max() == 0.0


def test_every_cell_is_in_exactly_one_state():
    rng = np.random.default_rng(0)
    cells = rng.integers(0, 4, size=(10, 8, 8))
    assert np.all(encode(cells, 4).sum(axis=1) == 1.0)


def test_decode_gives_back_the_grid():
    rng = np.random.default_rng(1)
    cells = rng.integers(0, 5, size=(3, 6, 9))
    assert np.array_equal(decode(encode(cells, 5)), cells)
    assert np.array_equal(decode(encode(cells[0], 5)), cells[0])


def test_decode_picks_the_most_likely_state():
    probabilities = np.array([[[0.2, 0.7]],
                              [[0.5, 0.1]],
                              [[0.3, 0.2]]])          # (3 states, 1 row, 2 cells)
    assert decode(probabilities).tolist() == [[1, 0]]


def test_a_1d_grid_is_a_grid_with_one_row():
    cells = np.array([[0, 1, 1, 0, 1]])
    assert encode(cells, 2).shape == (2, 1, 5)


@pytest.mark.parametrize("cells", [np.array([[0, 3]]), np.array([[-1, 0]])])
def test_encode_refuses_codes_outside_the_states(cells):
    with pytest.raises(ValueError, match="between 0 and 2"):
        encode(cells, 3)


def test_encode_refuses_a_wrong_shape():
    with pytest.raises(ValueError, match="shape"):
        encode(np.array([0, 1, 0]), 2)


# ---------------------------------------------------------------------------
# the dataset folder
# ---------------------------------------------------------------------------

def test_save_and_load_split(tmp_path):
    rng = np.random.default_rng(2)
    before, after = _random_pairs(rng)
    save_info(tmp_path, INFO)
    save_split(tmp_path, "train", before, after)

    X, Y, info = load_split(tmp_path, "train")
    assert X.shape == (6, 3, 5, 7)
    assert X.dtype == np.float32
    assert Y.shape == (6, 5, 7)
    assert Y.dtype == np.int64
    assert np.array_equal(decode(X), before)
    assert np.array_equal(Y, after)
    assert info["num_states"] == 3
    assert info["states"] == ["OFF", "ON", "DYING"]


def test_the_three_splits_are_kept_apart(tmp_path):
    rng = np.random.default_rng(3)
    save_info(tmp_path, INFO)
    saved = {}
    for split in ("train", "val", "test"):
        saved[split] = _random_pairs(rng, n=2)
        save_split(tmp_path, split, *saved[split])
    for split, (before, after) in saved.items():
        loaded_before, loaded_after = load_pairs(tmp_path, split)
        assert np.array_equal(loaded_before, before)
        assert np.array_equal(loaded_after, after)


def test_extra_info_keys_are_kept(tmp_path):
    save_info(tmp_path, {**INFO, "seed": 42, "rows": 64})
    info = load_info(tmp_path)
    assert info["seed"] == 42
    assert info["rows"] == 64
    assert json.loads((tmp_path / "info.json").read_text(encoding="utf-8"))["seed"] == 42


def test_an_unknown_split_is_refused(tmp_path):
    with pytest.raises(ValueError, match="split must be one of"):
        save_split(tmp_path, "training", *_random_pairs(np.random.default_rng(4)))
    with pytest.raises(ValueError, match="split must be one of"):
        load_split(tmp_path, "training")


def test_before_and_after_must_match(tmp_path):
    with pytest.raises(ValueError, match="same shape"):
        save_split(tmp_path, "train", np.zeros((2, 3, 3)), np.zeros((2, 3, 4)))
    with pytest.raises(ValueError, match="shape"):
        save_split(tmp_path, "train", np.zeros((3, 3)), np.zeros((3, 3)))


def test_info_needs_the_states_and_the_boundary(tmp_path):
    with pytest.raises(ValueError, match="boundary"):
        save_info(tmp_path, {"automaton": "x", "states": ["A"]})
    with pytest.raises(ValueError, match="at least one state"):
        save_info(tmp_path, {"automaton": "x", "states": [], "boundary": "fixed"})


def test_a_missing_split_file_is_reported(tmp_path):
    save_info(tmp_path, INFO)
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path, "test")


def test_real_generations_from_the_engine(tmp_path):
    """Pairs made with the real engine come back unchanged."""
    from cellab.initial_state import create_initial_state
    from cellab.loader import load_files
    from cellab.simulation import run

    loaded = load_files("experiments/brians_brain_random.json")
    automaton, experiment = loaded["automaton"], loaded["experiment"]
    rng = np.random.default_rng(5)
    start = create_initial_state(automaton, experiment, rng)
    result = run(automaton, start, 4, {"mode": "all"}, rng=rng)
    grids = np.stack([state["cells"] for state in result["states"]])

    state_names = [state["name"] for state in automaton["states"]]
    save_info(tmp_path, {"automaton": automaton["name"], "states": state_names,
                         "boundary": experiment["world"]["boundary"]})
    save_split(tmp_path, "train", grids[:-1], grids[1:])

    X, Y, info = load_split(tmp_path, "train")
    assert X.shape[0] == 4
    assert info["num_states"] == len(state_names)
    assert np.array_equal(decode(X), grids[:-1])
    assert np.array_equal(Y, grids[1:])
