"""Tests for cellab/dataset.py: one-hot encoding and the dataset folder format."""

import json

import numpy as np
import pytest

from cellab.dataset import (
    LABEL_KEYS, MAX_STATES, SPLITS, decode, encode, load_generations, load_info, load_split,
    proportions_vector, save_info, save_split,
)


INFO = {"world": {"rows": 5, "cols": 7}, "limit": 300}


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

def _examples(rng, num_states=(2, 3, 4, 3), rows=5, cols=7, generations=4, rule_dim=12):
    """Consistent arrays for len(num_states) examples, as the generator would write them."""
    n = len(num_states)
    num_states = np.array(num_states)
    steps = [rng.integers(0, k, size=(generations + 1, rows, cols)) for k in num_states]
    generations_array = np.stack(steps)
    proportions = np.zeros((n, MAX_STATES), dtype=np.float32)
    for i, k in enumerate(num_states):
        proportions[i, :k] = rng.dirichlet(np.ones(k))
    labels = {
        "behaviour": rng.integers(0, 3, size=n),
        "proportions": proportions,
        "num_states": num_states,
        "start": rng.integers(-1, 50, size=n),
        "length": rng.integers(-1, 5, size=n),
        "rule_id": np.arange(n),
    }
    return {
        "grids": generations_array[:, 0].copy(),
        "rules": rng.random((n, rule_dim)),
        "labels": labels,
        "generations": generations_array,
        "final_state": np.stack([rng.integers(0, k, size=(rows, cols)) for k in num_states]),
    }


def _save(folder, split, example):
    return save_split(folder, split, example["grids"], example["rules"], example["labels"],
                      example["generations"], example["final_state"])


def test_save_and_load_split(tmp_path):
    example = _examples(np.random.default_rng(2))
    save_info(tmp_path, INFO)
    _save(tmp_path, "train", example)

    grids, rules, labels, info = load_split(tmp_path, "train")
    assert grids.shape == (4, MAX_STATES, 5, 7)
    assert grids.dtype == np.float32
    assert np.array_equal(decode(grids), example["grids"])
    assert rules.shape == (4, 12)
    assert rules.dtype == np.float32
    assert np.allclose(rules, example["rules"])
    assert set(labels) == set(LABEL_KEYS)
    for key in LABEL_KEYS:
        assert np.allclose(labels[key], example["labels"][key])
    assert labels["proportions"].dtype == np.float32
    assert labels["behaviour"].dtype == np.int64
    assert info == INFO


def test_grids_always_get_max_states_channels(tmp_path):
    example = _examples(np.random.default_rng(3), num_states=(2, 2))
    save_info(tmp_path, INFO)
    _save(tmp_path, "train", example)
    grids, _, _, _ = load_split(tmp_path, "train")
    assert grids.shape[1] == MAX_STATES
    assert grids[:, 2:].max() == 0.0         # states 2 and 3 do not exist in these automata
    assert np.all(grids.sum(axis=1) == 1.0)


def test_the_four_parts_are_kept_apart(tmp_path):
    rng = np.random.default_rng(4)
    save_info(tmp_path, INFO)
    saved = {}
    for split in SPLITS:
        saved[split] = _examples(rng)
        _save(tmp_path, split, saved[split])
    for split, example in saved.items():
        grids, _, labels, _ = load_split(tmp_path, split)
        assert np.array_equal(decode(grids), example["grids"])
        assert np.array_equal(labels["rule_id"], example["labels"]["rule_id"])


def test_load_generations(tmp_path):
    example = _examples(np.random.default_rng(5))
    save_info(tmp_path, INFO)
    _save(tmp_path, "test", example)
    generations, final_state = load_generations(tmp_path, "test")
    assert generations.shape == (4, 5, 5, 7)
    assert generations.dtype == np.uint8
    assert np.array_equal(generations, example["generations"])
    assert np.array_equal(final_state, example["final_state"])
    assert np.array_equal(generations[:, 0], decode(load_split(tmp_path, "test")[0]))


def test_an_empty_part_can_be_saved(tmp_path):
    empty = {
        "grids": np.zeros((0, 5, 7)), "rules": np.zeros((0, 12)),
        "labels": {key: np.zeros((0, MAX_STATES) if key == "proportions" else 0) for key in LABEL_KEYS},
        "generations": np.zeros((0, 3, 5, 7)), "final_state": np.zeros((0, 5, 7)),
    }
    save_info(tmp_path, INFO)
    _save(tmp_path, "known", empty)
    grids, rules, labels, _ = load_split(tmp_path, "known")
    assert grids.shape == (0, MAX_STATES, 5, 7)
    assert rules.shape == (0, 12)
    assert labels["behaviour"].shape == (0,)


def test_info_is_kept_as_it_is(tmp_path):
    save_info(tmp_path, {**INFO, "seed": 42})
    assert load_info(tmp_path)["seed"] == 42
    assert json.loads((tmp_path / "info.json").read_text(encoding="utf-8"))["limit"] == 300


def test_an_unknown_split_is_refused(tmp_path):
    with pytest.raises(ValueError, match="split must be one of"):
        _save(tmp_path, "training", _examples(np.random.default_rng(6)))
    with pytest.raises(ValueError, match="split must be one of"):
        load_split(tmp_path, "training")
    with pytest.raises(ValueError, match="split must be one of"):
        load_generations(tmp_path, "training")


def test_a_missing_split_file_is_reported(tmp_path):
    save_info(tmp_path, INFO)
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path, "test")


# ---------------------------------------------------------------------------
# wrong data is refused before it is written
# ---------------------------------------------------------------------------

def _changed(**changes):
    example = _examples(np.random.default_rng(7))
    labels = {**example["labels"], **changes.pop("labels", {})}
    return {**example, "labels": labels, **changes}


@pytest.mark.parametrize("example, message", [
    (_changed(grids=np.zeros((4, 5))), "grids must have shape"),
    (_changed(rules=np.zeros((3, 12))), "rules must have shape"),
    (_changed(generations=np.zeros((4, 5, 6, 7))), "generations must have shape"),
    (_changed(final_state=np.zeros((4, 5, 8))), "final_state must have shape"),
    (_changed(labels={"start": np.zeros(5)}), "start must have shape"),
    (_changed(labels={"proportions": np.zeros((4, 3))}), "proportions must have shape"),
])
def test_wrong_shapes(tmp_path, example, message):
    with pytest.raises(ValueError, match=message):
        _save(tmp_path, "train", example)
    assert not (tmp_path / "train.npz").exists()


def test_a_missing_label(tmp_path):
    example = _examples(np.random.default_rng(8))
    del example["labels"]["rule_id"]
    with pytest.raises(ValueError, match="labels are missing: rule_id"):
        _save(tmp_path, "train", example)


def test_a_code_the_automaton_does_not_have(tmp_path):
    example = _examples(np.random.default_rng(9), num_states=(2, 3))
    example["final_state"][0, 0, 0] = 2       # the first automaton has only the states 0 and 1
    with pytest.raises(ValueError, match="final_state: example 0 has code 2, but its automaton has 2 states"):
        _save(tmp_path, "train", example)


def test_the_first_generation_is_the_initial_state(tmp_path):
    example = _examples(np.random.default_rng(10), num_states=(4, 4))
    example["generations"][1, 0] = (example["grids"][1] + 1) % 4
    with pytest.raises(ValueError, match=r"generations\[:, 0\] must be the initial states"):
        _save(tmp_path, "train", example)


@pytest.mark.parametrize("labels, message", [
    ({"behaviour": np.array([0, 1, 2, 3])}, "behaviour must be a code"),
    ({"num_states": np.array([2, 3, 4, 5])}, "num_states must be between 1 and 4"),
])
def test_wrong_label_values(tmp_path, labels, message):
    with pytest.raises(ValueError, match=message):
        _save(tmp_path, "train", _changed(labels=labels))


def test_no_proportion_for_a_state_that_does_not_exist(tmp_path):
    example = _examples(np.random.default_rng(11), num_states=(2, 4))
    example["labels"]["proportions"][0] = [0.5, 0.3, 0.2, 0.0]
    with pytest.raises(ValueError, match="proportions must be 0"):
        _save(tmp_path, "train", example)


# ---------------------------------------------------------------------------
# proportions as a vector
# ---------------------------------------------------------------------------

def test_proportions_go_to_the_index_of_the_state_code():
    codes = {"OFF": 0, "FIRING": 1, "DYING": 2}
    vector = proportions_vector({"DYING": 0.25, "OFF": 0.75}, codes)
    assert vector.tolist() == [0.75, 0.0, 0.25, 0.0]
    assert vector.dtype == np.float32


def test_proportions_of_an_unknown_state_are_refused():
    with pytest.raises(ValueError, match="unknown state 'ON'"):
        proportions_vector({"ON": 1.0}, {"OFF": 0, "FIRING": 1})


def test_real_generations_from_the_engine(tmp_path):
    """One example made with the real engine comes back unchanged."""
    from cellab.initial_state import create_initial_state
    from cellab.loader import load_files
    from cellab.questions import count_all
    from cellab.simulation import run

    loaded = load_files("experiments/brians_brain_random.json")
    automaton, experiment = loaded["automaton"], loaded["experiment"]
    rng = np.random.default_rng(12)
    start = create_initial_state(automaton, experiment, rng)
    result = run(automaton, start, 4, {"mode": "all"}, rng=rng)
    grids = np.stack([state["cells"] for state in result["states"]])

    final = result["states"][-1]
    cells = final["cells"].size
    shares = {name: count / cells for name, count in count_all(automaton, final).items()}
    labels = {
        "behaviour": np.array([2]),
        "proportions": proportions_vector(shares, automaton["state_codes"])[None],
        "num_states": np.array([len(automaton["states"])]),
        "start": np.array([-1]), "length": np.array([-1]), "rule_id": np.array([0]),
    }
    save_info(tmp_path, INFO)
    save_split(tmp_path, "known", grids[:1], np.zeros((1, 12)), labels, grids[None], grids[-1:])

    loaded_grids, _, loaded_labels, _ = load_split(tmp_path, "known")
    generations, final_state = load_generations(tmp_path, "known")
    assert np.array_equal(decode(loaded_grids)[0], grids[0])
    assert np.array_equal(generations[0], grids)
    assert np.array_equal(final_state[0], grids[-1])
    assert np.isclose(loaded_labels["proportions"].sum(), 1.0)
