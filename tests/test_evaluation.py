"""Tests for cellab/evaluation.py, with the simple models (no trained network needed)."""

import json

import numpy as np
import pytest

from cellab.behaviour import label_behaviour
from cellab.dataset import BEHAVIOURS, build_dataset, check_config, fake_encode_rule, write_questions
from cellab.evaluation import (
    MostFrequentModel, PerfectModel, add_model_answers, behaviour_metrics, budget_fallback, confusion_matrix,
    dataset_automata, evaluate_part, load_part, per_automaton, predict_part, proportion_errors,
    write_questions_with_answers,
)

LIMIT = 300


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """A small dataset with the real labels: 8 sample rules and Brian's Brain."""
    raw_config = {
        "name": "tiny",
        "seed": 3,
        "split": {"train": 0.5, "val": 0.25, "test": 0.25},
        "world": {"rows": 16, "cols": 16},
        "limit": LIMIT,
        "generations": 2,
        "random_automata": {"folder": "datasets/random_automata_sample", "count": 8, "starts": 3},
        "known": [{"experiment": "experiments/brians_brain_random.json", "starts": 6}],
    }
    config, issues = check_config(raw_config)
    assert config is not None, issues
    return build_dataset(config, fake_encode_rule, label_behaviour, output=tmp_path_factory.mktemp("datasets"))


@pytest.fixture(scope="module")
def automata(dataset):
    return dataset_automata(dataset)


class Wrong:
    """Always says no_repeat and puts every cell in state 0."""

    def predict(self, automaton, cells):
        return {"behaviour": "no_repeat", "probabilities": {name: 0.0 for name in BEHAVIOURS},
                "proportions": {name: float(code == 0) for name, code in automaton["state_codes"].items()}}


# ---------------------------------------------------------------------------
# Reading the dataset
# ---------------------------------------------------------------------------

def test_every_rule_id_has_its_automaton(dataset, automata):
    for part in ("train", "val", "test", "known"):
        for rule_id in load_part(dataset, part)["labels"]["rule_id"]:
            assert int(rule_id) in automata


def test_the_automata_give_back_the_saved_labels(dataset, automata):
    data = load_part(dataset, "test")
    for index in range(data["examples"]):
        automaton = automata[int(data["labels"]["rule_id"][index])]
        state = {"cells": data["cells"][index], "values": {}, "agents": [], "generation": 0}
        label = label_behaviour(automaton, state, np.random.default_rng(0), LIMIT)
        assert BEHAVIOURS.index(label["behaviour"]) == data["labels"]["behaviour"][index]


# ---------------------------------------------------------------------------
# The simple models
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("part", ["test", "known"])
def test_the_perfect_model_is_always_right(dataset, automata, part):
    result = evaluate_part(PerfectModel(LIMIT), automata, load_part(dataset, part))
    assert result["accuracy"] == 1.0
    assert all(value in (1.0, None) for value in result["per_class"].values())
    assert result["mean_abs_error"] == pytest.approx(0.0, abs=1e-6)
    assert np.count_nonzero(result["confusion"] - np.diag(np.diag(result["confusion"]))) == 0


@pytest.mark.parametrize("part", ["test", "known"])
def test_most_frequent_scores_the_share_of_its_behaviour(dataset, automata, part):
    data = load_part(dataset, part)
    train = load_part(dataset, "train")["labels"]["behaviour"]
    model = MostFrequentModel.from_labels(train)
    result = evaluate_part(model, automata, data)
    code = BEHAVIOURS.index(model.behaviour)
    assert result["accuracy"] == pytest.approx(np.mean(data["labels"]["behaviour"] == code))
    assert result["per_class"][model.behaviour] in (1.0, None)


def test_most_frequent_takes_the_largest_class():
    assert MostFrequentModel.from_labels(np.array([0, 2, 2, 1])).behaviour == "no_repeat"
    assert MostFrequentModel.from_labels(np.array([1, 0])).behaviour == "stable"     # tie: the first
    with pytest.raises(ValueError):
        MostFrequentModel("chaotic")


def test_most_frequent_guesses_the_proportions_of_the_initial_grid(automata):
    automaton = automata[0]
    cells = np.zeros((4, 4), dtype=np.int64)
    cells[0] = 1
    answer = MostFrequentModel("stable").predict(automaton, cells)
    assert answer["proportions"][automaton["state_names"][0]] == 0.75
    assert answer["proportions"][automaton["state_names"][1]] == 0.25
    assert sum(answer["probabilities"].values()) == 1.0


def test_predictions_have_the_shapes_of_the_labels(dataset, automata):
    data = load_part(dataset, "known")
    predictions = predict_part(Wrong(), automata, data)
    assert predictions["behaviour"].shape == (data["examples"],)
    assert predictions["proportions"].shape == (data["examples"], 4)
    assert np.all(predictions["proportions"][:, 0] == 1.0)
    assert np.all(predictions["seconds"] >= 0)


# ---------------------------------------------------------------------------
# The measurements, on examples made by hand
# ---------------------------------------------------------------------------

def test_confusion_matrix_by_hand():
    true = np.array([0, 0, 0, 1, 1, 2])
    predicted = np.array([0, 0, 1, 1, 2, 2])
    assert confusion_matrix(true, predicted).tolist() == [[2, 1, 0],
                                                          [0, 1, 1],
                                                          [0, 0, 1]]
    metrics = behaviour_metrics(true, predicted)
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["per_class"] == {"stable": pytest.approx(2 / 3), "cycle": 0.5, "no_repeat": 1.0}


def test_a_behaviour_with_no_example_has_no_accuracy():
    metrics = behaviour_metrics(np.array([0, 0]), np.array([0, 2]))
    assert metrics["per_class"]["cycle"] is None
    assert metrics["per_class"]["no_repeat"] is None


def test_proportion_errors_only_count_the_states_of_the_automaton():
    true = np.array([[0.5, 0.5, 0.0, 0.0],
                     [0.25, 0.25, 0.25, 0.25]])
    predicted = np.array([[0.7, 0.3, 0.0, 0.0],
                          [0.25, 0.25, 0.5, 0.0]])
    errors = proportion_errors(true, predicted, np.array([2, 4]), cells=256)
    # first example: (0.2 + 0.2) / 2; second: (0.25 + 0.25) / 4
    assert errors["mean_abs_error"] == pytest.approx((0.2 + 0.125) / 2)
    assert errors["cells_error"] == pytest.approx(256 * (0.2 + 0.125) / 2)
    assert proportion_errors(np.zeros((0, 4)), np.zeros((0, 4)), np.zeros(0), 256)["mean_abs_error"] is None


def test_budget_fallback_looks_only_at_repetitions_not_seen_in_k_steps():
    labels = {
        "behaviour": np.array([0, 0, 1, 1, 2, 0]),
        "start": np.array([2, 3, 40, 60, -1, 90]),
        "length": np.array([1, 1, 2, 4, -1, 1]),
    }
    # seen at 3, 4, 42, 64, never, 91
    assert budget_fallback(labels, 10) == "cycle"       # unseen: cycle, cycle, no_repeat, stable
    assert budget_fallback(labels, 50) == "stable"      # unseen: cycle, no_repeat, stable (tie: first)
    assert budget_fallback(labels, 100) == "no_repeat"


def test_per_automaton_groups_the_examples(dataset, automata):
    data = load_part(dataset, "known")
    model = Wrong()
    predictions = predict_part(model, automata, data)
    rows = per_automaton(data, predictions, {rule_id: f"rule {rule_id}" for rule_id in automata})
    assert len(rows) == 1
    row = rows[0]
    assert row["examples"] == 6
    assert row["predicted"] == {"stable": 0, "cycle": 0, "no_repeat": 6}
    assert sum(row["true"].values()) == 6
    assert row["accuracy"] == row["true"]["no_repeat"] / 6


# ---------------------------------------------------------------------------
# The questions file with the answers of the models
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def answered(dataset, automata):
    write_questions(dataset)
    results = {part: {"perfect": evaluate_part(PerfectModel(LIMIT), automata, load_part(dataset, part)),
                      "wrong": evaluate_part(Wrong(), automata, load_part(dataset, part))}
               for part in ("test", "known")}
    questions = json.loads((dataset / "questions.json").read_text(encoding="utf-8"))
    return questions, add_model_answers(questions, results)


def test_every_question_gets_the_answer_of_every_model(answered):
    questions, content = answered
    assert content["models"] == ["perfect", "wrong"]
    assert len(content["examples"]) == len(questions["examples"])
    for example in content["examples"]:
        for question in example["questions"]:
            assert set(question["models"]) == {"perfect", "wrong"}


def test_the_perfect_model_answers_like_the_exact_answer(answered):
    _, content = answered
    for example in content["examples"]:
        q2, q4, q5 = example["questions"]
        assert q2["models"]["perfect"] == {"stable": q2["exact"]["stable"]}
        assert q4["models"]["perfect"] == q4["exact"]
        assert q5["models"]["perfect"] == {"cycle": q5["exact"]["cycle"]}


def test_a_wrong_model_keeps_its_wrong_answers(answered):
    _, content = answered
    for example in content["examples"]:
        q2, q4, q5 = example["questions"]
        assert q2["models"]["wrong"] == {"stable": False}
        assert q5["models"]["wrong"] == {"cycle": False}
        first = example["states"][0]
        assert q4["models"]["wrong"] == {name: (256 if name == first else 0) for name in example["states"]}


def test_the_exact_answers_are_not_changed(answered):
    questions, content = answered
    for before, after in zip(questions["examples"], content["examples"]):
        assert [q["exact"] for q in before["questions"]] == [q["exact"] for q in after["questions"]]
        assert before["initial_state"] == after["initial_state"]


def test_more_examples_than_predictions_is_an_error(answered):
    questions, _ = answered
    empty = {"behaviour": np.zeros(0, dtype=np.int64), "proportions": np.zeros((0, 4))}
    with pytest.raises(ValueError, match="more test examples"):
        add_model_answers(questions, {"test": {"m": {"predictions": empty}}})


def test_the_file_is_written_next_to_the_results(dataset, automata, tmp_path):
    results = {"test": {"perfect": evaluate_part(PerfectModel(LIMIT), automata, load_part(dataset, "test"))}}
    path = write_questions_with_answers(dataset, tmp_path, results)
    assert path == tmp_path / "questions.json"
    assert json.loads(path.read_text(encoding="utf-8"))["models"] == ["perfect"]
    assert write_questions_with_answers(tmp_path / "missing", tmp_path, results) is None
