"""Tests for building a dataset: one example, the fake pieces used until the real ones are ready,
the split by rules, the whole dataset folder, the questions file and make_dataset.py."""

import json
import sys

import numpy as np
import pytest

import make_dataset

from cellab.dataset import (
    BEHAVIOURS, MAX_STATES, RULE_DIM, SPLITS, behaviour_counts, build_dataset, check_config,
    class_warnings, config_fingerprint, decode, exact_answers, example_rng, fake_encode_rule,
    fake_label_behaviour, load_generations, load_info, load_split, make_example, questions_and_answers,
    random_proportions, read_config, split_rules, write_questions,
)
from cellab.simulation import step


@pytest.fixture(scope="module")
def small():
    config, issues = read_config("datasets/configs/small.json")
    assert issues == []
    return config


def _rule(config, name):
    for rule in config["rules"] + config["known"]:
        if rule["name"] == name:
            return rule
    raise KeyError(name)


# ---------------------------------------------------------------------------
# the random generator of an example
# ---------------------------------------------------------------------------

def test_the_same_example_gets_the_same_numbers():
    first = example_rng(1, "rule_000", 7).random(5)
    again = example_rng(1, "rule_000", 7).random(5)
    assert np.array_equal(first, again)


@pytest.mark.parametrize("other", [
    (2, "rule_000", 7),      # another configuration seed
    (1, "rule_001", 7),      # another rule
    (1, "rule_000", 8),      # another example
])
def test_anything_different_gives_other_numbers(other):
    first = example_rng(1, "rule_000", 7).random(5)
    assert not np.array_equal(first, example_rng(*other).random(5))


def test_random_proportions_add_up_to_one():
    proportions = random_proportions(["OFF", "FIRING", "DYING"], np.random.default_rng(0))
    assert list(proportions) == ["OFF", "FIRING", "DYING"]
    assert sum(proportions.values()) == pytest.approx(1.0)
    assert all(share >= 0 for share in proportions.values())


# ---------------------------------------------------------------------------
# one example
# ---------------------------------------------------------------------------

def test_an_example_has_the_right_shapes(small):
    example = make_example(_rule(small, "rule_000"), small, 0, fake_label_behaviour)
    assert example["grid"].shape == (16, 16)
    assert example["generations"].shape == (11, 16, 16)       # the initial state + 10 generations
    assert example["final_state"].shape == (16, 16)
    assert example["proportions"].shape == (MAX_STATES,)
    assert example["num_states"] == len(_rule(small, "rule_000")["states"])


def test_the_first_generation_is_the_initial_state(small):
    example = make_example(_rule(small, "rule_003"), small, 2, fake_label_behaviour)
    assert np.array_equal(example["generations"][0], example["grid"])


@pytest.mark.parametrize("name", ["rule_000", "rule_007", "brians_brain_random", "cyclic_random"])
def test_every_generation_is_one_engine_step_after_the_one_before(small, name):
    rule = _rule(small, name)
    grids = make_example(rule, small, 0, fake_label_behaviour)["generations"]
    for t in range(len(grids) - 1):
        state = {"cells": grids[t], "values": {}, "agents": [], "generation": t}
        after = step(rule["automaton"], state, np.random.default_rng(0))
        assert np.array_equal(after["cells"], grids[t + 1])


def test_the_same_example_is_made_again_exactly(small):
    rule = _rule(small, "rule_005")
    first = make_example(rule, small, 3, fake_label_behaviour)
    again = make_example(rule, small, 3, fake_label_behaviour)
    assert np.array_equal(first["generations"], again["generations"])
    assert np.array_equal(first["final_state"], again["final_state"])
    assert first["start_proportions"] == again["start_proportions"]


def test_examples_of_one_rule_start_differently(small):
    rule = _rule(small, "rule_005")
    first = make_example(rule, small, 0, fake_label_behaviour)
    second = make_example(rule, small, 1, fake_label_behaviour)
    assert not np.array_equal(first["grid"], second["grid"])
    assert first["start_proportions"] != second["start_proportions"]


def test_no_generations_kept(small):
    config = {**small, "generations": 0}
    example = make_example(_rule(small, "rule_000"), config, 0, fake_label_behaviour)
    assert example["generations"].shape == (1, 16, 16)


def test_the_label_is_turned_into_numbers(small):
    rule = _rule(small, "brians_brain_random")        # states OFF, FIRING, DYING (codes 0, 1, 2)
    seen = {}

    def label_behaviour(automaton, state, rng, limit):
        seen["state"], seen["limit"] = state, limit
        return {"behaviour": "stable", "start": 4, "length": 1,
                "proportions": {"DYING": 0.25, "OFF": 0.75},
                "final_state": np.zeros((16, 16), dtype=np.int64)}

    example = make_example(rule, small, 0, label_behaviour)
    assert seen["limit"] == 300
    assert np.array_equal(seen["state"]["cells"], example["grid"])   # the label is about the initial state
    assert example["behaviour"] == BEHAVIOURS.index("stable")
    assert (example["start"], example["length"]) == (4, 1)
    assert example["proportions"].tolist() == [0.75, 0.0, 0.25, 0.0]


def test_no_repetition_is_written_as_minus_one(small):
    def label_behaviour(automaton, state, rng, limit):
        return {"behaviour": "no_repeat", "start": None, "length": None,
                "proportions": {"OFF": 1.0}, "final_state": np.zeros((16, 16), dtype=np.int64)}

    example = make_example(_rule(small, "brians_brain_random"), small, 0, label_behaviour)
    assert example["behaviour"] == BEHAVIOURS.index("no_repeat")
    assert (example["start"], example["length"]) == (-1, -1)


# ---------------------------------------------------------------------------
# the fake pieces
# ---------------------------------------------------------------------------

def test_fake_encode_rule_has_the_right_length(small):
    vector = fake_encode_rule(_rule(small, "rule_000")["automaton"])
    assert vector.shape == (RULE_DIM,)
    assert vector.dtype == np.float32


@pytest.mark.parametrize("number", range(10))
def test_fake_label_behaviour_has_the_right_form(small, number):
    rule = _rule(small, "cyclic_random")
    example = make_example(rule, small, number, fake_label_behaviour)
    label = fake_label_behaviour(rule["automaton"], {"cells": example["grid"]}, np.random.default_rng(number), 300)

    assert set(label) == {"behaviour", "start", "length", "proportions", "final_state"}
    assert label["behaviour"] in BEHAVIOURS
    if label["behaviour"] == "no_repeat":
        assert label["start"] is None
        assert label["length"] is None
    else:
        assert 0 <= label["start"] < 300
        assert (label["length"] == 1) == (label["behaviour"] == "stable")
    assert label["final_state"].shape == (16, 16)
    assert sum(label["proportions"].values()) == pytest.approx(1.0)
    counted = np.mean(label["final_state"] == rule["automaton"]["state_codes"]["S0"])
    assert label["proportions"]["S0"] == pytest.approx(counted)


# ---------------------------------------------------------------------------
# which rules go to train, val and test
# ---------------------------------------------------------------------------

SPLIT = {"train": 0.7, "val": 0.15, "test": 0.15}

NAMES = [f"rule_{n:03d}" for n in range(20)]


def test_every_rule_is_in_exactly_one_part():
    parts = split_rules(NAMES, SPLIT, seed=1)
    assert [len(parts[part]) for part in ("train", "val", "test")] == [14, 3, 3]
    assert sorted(parts["train"] + parts["val"] + parts["test"]) == NAMES


def test_the_split_does_not_depend_on_the_order_of_the_names():
    assert split_rules(NAMES, SPLIT, seed=1) == split_rules(NAMES[::-1], SPLIT, seed=1)


def test_another_seed_gives_another_split():
    assert split_rules(NAMES, SPLIT, seed=1) != split_rules(NAMES, SPLIT, seed=2)


def test_the_rules_are_mixed_before_the_split():
    assert split_rules(NAMES, SPLIT, seed=1)["test"] != NAMES[-3:]


# ---------------------------------------------------------------------------
# the whole dataset
# ---------------------------------------------------------------------------

TINY = {
    "name": "tiny", "seed": 5,
    "split": SPLIT,
    "world": {"rows": 8, "cols": 8}, "limit": 20, "generations": 3,
    "random_automata": {"folder": "datasets/random_automata_sample", "count": 7, "starts": 2},
    "known": [{"experiment": "experiments/brians_brain_random.json", "starts": 3}],
}


def _check(raw):
    config, issues = check_config(raw)
    assert issues == []
    return config


@pytest.fixture
def tiny():
    return _check(TINY)


def _build(config, folder, **extra):
    return build_dataset(config, fake_encode_rule, fake_label_behaviour, folder, **extra)


def test_build_writes_the_four_parts(tiny, tmp_path):
    target = _build(tiny, tmp_path)
    assert target == tmp_path / "tiny"
    names = sorted(path.name for path in target.iterdir())
    assert names == ["config.json", "info.json", "known.npz", "test.npz", "train.npz", "val.npz"]
    assert json.loads((target / "config.json").read_text(encoding="utf-8")) == TINY


def test_the_parts_have_the_right_number_of_examples(tiny, tmp_path):
    target = _build(tiny, tmp_path)
    # 7 rules -> 5 / 1 / 1, two initial states each; 3 initial states of Brian's Brain
    expected = {"train": 10, "val": 2, "test": 2, "known": 3}
    for part, n in expected.items():
        grids, rules, labels, _ = load_split(target, part)
        assert grids.shape == (n, MAX_STATES, 8, 8)
        assert rules.shape == (n, RULE_DIM)
        assert labels["behaviour"].shape == (n,)
        generations, final_state = load_generations(target, part)
        assert generations.shape == (n, 4, 8, 8)
        assert final_state.shape == (n, 8, 8)


def test_no_rule_is_in_two_parts(tiny, tmp_path):
    target = _build(tiny, tmp_path)
    ids = {part: set(load_split(target, part)[2]["rule_id"].tolist()) for part in SPLITS}
    for first in SPLITS:
        for second in SPLITS:
            if first != second:
                assert not ids[first] & ids[second]


def test_the_known_automata_are_only_in_known(tiny, tmp_path):
    target = _build(tiny, tmp_path)
    info = load_info(target)
    assert info["parts"]["known"]["rules"] == ["brians_brain_random"]
    known_id = next(rule["rule_id"] for rule in info["rules"] if rule["name"] == "brians_brain_random")
    assert set(load_split(target, "known")[2]["rule_id"].tolist()) == {known_id}


def test_the_saved_examples_are_the_examples_of_the_rules(tiny, tmp_path):
    target = _build(tiny, tmp_path)
    info = load_info(target)
    rules = {rule["name"]: rule for rule in tiny["rules"] + tiny["known"]}
    for part in SPLITS:
        grids, _, labels, _ = load_split(target, part)
        generations, final_state = load_generations(target, part)
        names = info["parts"][part]["rules"]
        index = 0
        for name in names:
            for number in range(rules[name]["starts"]):
                example = make_example(rules[name], tiny, number, fake_label_behaviour)
                assert np.array_equal(decode(grids[index]), example["grid"])
                assert np.array_equal(generations[index], example["generations"])
                assert np.array_equal(final_state[index], example["final_state"])
                for key in ("behaviour", "start", "length", "num_states"):
                    assert labels[key][index] == example[key]
                assert np.allclose(labels["proportions"][index], example["proportions"])
                index += 1
        assert index == len(grids)


def test_the_rule_vector_is_made_once_per_rule(tiny, tmp_path):
    calls = []

    def encode_rule(automaton):
        calls.append(automaton["name"])
        return np.full(RULE_DIM, len(calls), dtype=np.float32)

    target = build_dataset(tiny, encode_rule, fake_label_behaviour, tmp_path)
    assert len(calls) == 8                           # 7 random rules + Brian's Brain
    _, rules, labels, _ = load_split(target, "train")
    for rule_id in set(labels["rule_id"].tolist()):
        vectors = rules[labels["rule_id"] == rule_id]
        assert np.all(vectors == vectors[0])     # all examples of a rule share its vector


def test_info_describes_the_dataset(tiny, tmp_path):
    info = load_info(_build(tiny, tmp_path))
    assert info["world"] == {"rows": 8, "cols": 8, "boundary": "toroidal"}
    assert (info["limit"], info["generations"], info["max_states"]) == (20, 3, MAX_STATES)
    assert info["behaviours"] == list(BEHAVIOURS)
    assert info["config_fingerprint"] == config_fingerprint(TINY)
    assert len(info["rules"]) == 8
    for part in SPLITS:
        assert sum(info["parts"][part]["behaviours"].values()) == info["parts"][part]["examples"]


def test_a_rare_behaviour_gives_a_warning(tiny, tmp_path):
    def always_stable(automaton, state, rng, limit):
        label = fake_label_behaviour(automaton, state, rng, limit)
        return {**label, "behaviour": "stable", "start": 0, "length": 1}

    target = build_dataset(tiny, fake_encode_rule, always_stable, tmp_path)
    warnings = load_info(target)["warnings"]
    assert len(warnings) == 2
    assert "'cycle'" in warnings[0]
    assert "'no_repeat'" in warnings[1]


def test_behaviour_counts_and_warnings():
    counts = behaviour_counts(np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2]))
    assert counts == {"stable": 6, "cycle": 3, "no_repeat": 1}
    assert class_warnings(counts) == ["only 10% of the examples are 'no_repeat' (less than 15%)"]


def test_the_same_configuration_gives_the_same_data(tiny, tmp_path):
    first = _build(tiny, tmp_path / "a")
    second = _build(_check(TINY), tmp_path / "b")
    for part in SPLITS:
        with np.load(first / f"{part}.npz") as a, np.load(second / f"{part}.npz") as b:
            for key in a.files:
                assert np.array_equal(a[key], b[key])


def test_another_seed_gives_other_data(tiny, tmp_path):
    first = _build(tiny, tmp_path / "a")
    second = _build(_check({**TINY, "seed": 6}), tmp_path / "b")
    a_grids = load_generations(first, "known")[0]
    b_grids = load_generations(second, "known")[0]
    assert not np.array_equal(a_grids, b_grids)


def test_without_known_automata_the_known_part_is_empty(tmp_path):
    raw = {key: value for key, value in TINY.items() if key != "known"}
    target = _build(_check(raw), tmp_path)
    grids, rules, labels, _ = load_split(target, "known")
    assert grids.shape == (0, MAX_STATES, 8, 8)
    assert labels["behaviour"].shape == (0,)


def test_an_existing_dataset_is_not_replaced_by_mistake(tiny, tmp_path):
    _build(tiny, tmp_path)
    with pytest.raises(FileExistsError):
        _build(tiny, tmp_path)


def test_overwrite_replaces_the_whole_dataset(tiny, tmp_path):
    target = _build(tiny, tmp_path)
    (target / "old_file.txt").write_text("from an older configuration", encoding="utf-8")
    _build(tiny, tmp_path, overwrite=True)
    assert not (target / "old_file.txt").exists()
    assert (target / "train.npz").is_file()


def test_a_name_cannot_leave_the_output_folder(tiny, tmp_path):
    with pytest.raises(ValueError, match="inside"):
        _build({**tiny, "name": "../elsewhere"}, tmp_path / "out")
    assert not (tmp_path / "elsewhere").exists()


def test_report_is_called_for_every_part(tiny, tmp_path):
    seen = []
    _build(tiny, tmp_path, report=lambda part, info: seen.append((part, info["examples"])))
    assert seen == [("train", 10), ("val", 2), ("test", 2), ("known", 3)]


# ---------------------------------------------------------------------------
# the questions and answers of the submission
# ---------------------------------------------------------------------------

def _labels(behaviour, start, length, proportions):
    return {"behaviour": np.array([BEHAVIOURS.index(behaviour)]), "start": np.array([start]),
            "length": np.array([length]), "proportions": np.array([proportions])}


def test_the_answers_of_a_stable_example():
    labels = _labels("stable", 12, 1, [0.75, 0.25, 0.0, 0.0])
    q2, q4, q5 = exact_answers(labels, 0, ["OFF", "ON"], cells=64, limit=300)
    assert [q["question"] for q in (q2, q4, q5)] == [2, 4, 5]
    assert "300 generations" in q2["text"]
    assert q2["exact"] == {"stable": True, "from_generation": 12}
    assert q4["exact"] == {"OFF": 48, "ON": 16}
    assert q5["exact"] == {"cycle": True, "from_generation": 12, "length": 1}


def test_the_answers_of_a_cycle():
    labels = _labels("cycle", 7, 2, [0.5, 0.25, 0.25, 0.0])
    q2, _, q5 = exact_answers(labels, 0, ["A", "B", "C"], cells=16, limit=300)
    assert q2["exact"] == {"stable": False, "from_generation": None}
    assert q5["exact"] == {"cycle": True, "from_generation": 7, "length": 2}


def test_the_answers_without_repetition():
    labels = _labels("no_repeat", -1, -1, [0.5, 0.5, 0.0, 0.0])
    q2, _, q5 = exact_answers(labels, 0, ["A", "B"], cells=16, limit=300)
    assert q2["exact"] == {"stable": False, "from_generation": None}
    assert q5["exact"] == {"cycle": False, "from_generation": None, "length": None}


def test_the_questions_cover_test_and_known(tiny, tmp_path):
    content = questions_and_answers(_build(tiny, tmp_path))
    assert [example["part"] for example in content["examples"]] == ["test"] * 2 + ["known"] * 3
    assert content["fake"] is True
    assert (content["dataset"], content["seed"], content["limit"]) == ("tiny", 5, 20)


def test_every_example_can_be_made_again(tiny, tmp_path):
    content = questions_and_answers(_build(tiny, tmp_path))
    rules = {rule["name"]: rule for rule in tiny["rules"] + tiny["known"]}
    for example in content["examples"]:
        again = make_example(rules[example["rule"]], tiny, example["example"], fake_label_behaviour)
        rows = ["".join(str(code) for code in row) for row in again["grid"]]
        assert example["initial_state"] == rows
    known = [example["example"] for example in content["examples"] if example["part"] == "known"]
    assert known == [0, 1, 2]


def test_the_answers_are_the_saved_labels(tiny, tmp_path):
    def label_behaviour(automaton, state, rng, limit):
        first = next(iter(automaton["state_codes"]))
        return {"behaviour": "stable", "start": 3, "length": 1, "proportions": {first: 1.0},
                "final_state": np.zeros(state["cells"].shape, dtype=np.int64)}

    def encode_rule(automaton):
        return np.ones(RULE_DIM, dtype=np.float32)

    target = build_dataset(tiny, encode_rule, label_behaviour, tmp_path)
    content = questions_and_answers(target, parts=("known",))
    assert content["fake"] is False
    assert len(content["examples"]) == 3
    for example in content["examples"]:
        q2, q4, _ = example["questions"]
        assert q2["exact"] == {"stable": True, "from_generation": 3}
        assert q4["exact"] == {"OFF": 64, "FIRING": 0, "DYING": 0}


def test_write_questions(tiny, tmp_path):
    target = _build(tiny, tmp_path)
    path = write_questions(target)
    assert path == target / "questions.json"
    assert json.loads(path.read_text(encoding="utf-8")) == questions_and_answers(target)


# ---------------------------------------------------------------------------
# the command
# ---------------------------------------------------------------------------

SMALL = "datasets/configs/small.json"


@pytest.fixture
def output(tmp_path, monkeypatch):
    """The command writes into a temporary folder instead of datasets/generated."""
    monkeypatch.setattr(make_dataset, "DEFAULT_OUTPUT", tmp_path)
    return tmp_path


def test_the_command_builds_the_small_dataset_with_fake_pieces(output, capsys):
    assert make_dataset.main([SMALL, "--fake"]) == 0
    printed = capsys.readouterr().out
    assert "fake pieces" in printed
    assert "train      70 examples" in printed
    assert "known      20 examples" in printed
    assert (output / "small" / "known.npz").is_file()
    assert (output / "small" / "questions.json").is_file()


def test_check_writes_nothing(output, capsys):
    assert make_dataset.main([SMALL, "--check"]) == 0
    assert "random rules: 20" in capsys.readouterr().out
    assert not any(output.iterdir())


def test_the_command_asks_before_replacing(output, capsys):
    arguments = [SMALL, "--fake"]
    assert make_dataset.main(arguments) == 0
    assert make_dataset.main(arguments) == 1
    assert "--overwrite" in capsys.readouterr().out
    assert make_dataset.main(arguments + ["--overwrite"]) == 0


def test_without_fake_the_real_pieces_are_needed(output, capsys, monkeypatch):
    # as if cellab/rule_encoding.py were not in the project
    monkeypatch.setitem(sys.modules, "cellab.rule_encoding", None)
    assert make_dataset.main([SMALL]) == 1
    assert "--fake" in capsys.readouterr().out
    assert not any(output.iterdir())


def test_the_command_prints_the_warnings(output, capsys, monkeypatch):
    def always_stable(automaton, state, rng, limit):
        label = fake_label_behaviour(automaton, state, rng, limit)
        return {**label, "behaviour": "stable", "start": 0, "length": 1}

    monkeypatch.setattr(make_dataset, "fake_label_behaviour", always_stable)
    assert make_dataset.main([SMALL, "--fake"]) == 0
    assert "Warning: only 0% of the examples are 'cycle'" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# with the real pieces: encode_rule and label_behaviour
# ---------------------------------------------------------------------------

def test_the_saved_labels_are_those_of_label_behaviour(tiny, tmp_path):
    from cellab.behaviour import label_behaviour
    from cellab.rule_encoding import encode_rule

    target = build_dataset(tiny, encode_rule, label_behaviour, tmp_path)
    assert load_info(target)["fake"] is False
    rules = {rule["name"]: rule for rule in tiny["rules"] + tiny["known"]}
    names = {rule["rule_id"]: rule["name"] for rule in load_info(target)["rules"]}
    for part in SPLITS:
        _, vectors, labels, _ = load_split(target, part)
        generations, final_state = load_generations(target, part)
        for i, rule_id in enumerate(labels["rule_id"].tolist()):
            automaton = rules[names[rule_id]]["automaton"]
            state = {"cells": generations[i, 0].astype(np.int64), "values": {}, "agents": [], "generation": 0}
            label = label_behaviour(automaton, state, np.random.default_rng(0), tiny["limit"])
            assert BEHAVIOURS[labels["behaviour"][i]] == label["behaviour"]
            assert labels["start"][i] == (-1 if label["start"] is None else label["start"])
            assert labels["length"][i] == (-1 if label["length"] is None else label["length"])
            assert np.array_equal(final_state[i], label["final_state"])
            assert np.array_equal(vectors[i], encode_rule(automaton))
