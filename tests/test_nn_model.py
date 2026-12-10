import numpy as np
import pytest
import torch

from cellab.loader import load_files
from cellab.nn_model import (CLASSES, RULE_DIM, S_MAX, BehaviourNet, load_model, read_model_info,
                             save_model, state_mask)
import json

from train import MAX_EPOCHS, compute_loss, fake_split, read_config, save_history, train

SMALL_MODEL = {"hidden_channels": 8, "num_conv_layers": 2, "rule_hidden": 32, "rule_summary": 16}


def small_config(tmp_path, **changes):
    config = {
        "name": "test",
        "seed": 0,
        "dataset": "fake",
        "fake": {"train": 400, "val": 100, "size": 8},
        "model": dict(SMALL_MODEL),
        "training": {"batch_size": 32, "learning_rate": 0.003, "max_epochs": 40, "patience": 5,
                     "proportion_weight": 10.0},
        "output": str(tmp_path / "model.pt"),
    }
    config.update(changes)
    return config


def as_tensors(grids, rules, labels):
    return (torch.from_numpy(grids), torch.from_numpy(rules), torch.from_numpy(labels["num_states"]))


def make_model(**changes):
    torch.manual_seed(0)
    return BehaviourNet(**{**SMALL_MODEL, **changes})


def test_fake_split_shapes():
    grids, rules, labels = fake_split(10, seed=0, size=8)
    assert grids.shape == (10, S_MAX, 8, 8)
    assert rules.shape == (10, RULE_DIM)
    assert labels["behaviour"].shape == (10,)
    assert set(labels["behaviour"]) <= set(range(len(CLASSES)))
    assert labels["proportions"].shape == (10, S_MAX)
    assert np.allclose(labels["proportions"].sum(axis=1), 1)


def test_fake_split_missing_states_are_zero():
    grids, _, labels = fake_split(50, seed=1, size=8)
    for i, n in enumerate(labels["num_states"]):
        assert np.all(labels["proportions"][i, n:] == 0)
        assert np.all(grids[i, n:] == 0)


def test_fake_split_is_reproducible():
    a = fake_split(5, seed=3)
    b = fake_split(5, seed=3)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


def test_state_mask():
    expected = torch.tensor([[True, True, False, False], [True, True, True, True]])
    assert torch.equal(state_mask(torch.tensor([2, 4])), expected)


@pytest.mark.parametrize("size", [8, 16, 20])
@pytest.mark.parametrize("use_grid", [True, False])
def test_output_shapes(size, use_grid):
    model = make_model(use_grid=use_grid)
    class_logits, proportion_logits = model(*as_tensors(*fake_split(4, 0, size)))
    assert class_logits.shape == (4, len(CLASSES))
    assert proportion_logits.shape == (4, S_MAX)


@pytest.mark.parametrize("settings", [
    {"hidden_channels": 0}, {"rule_summary": -1}, {"num_conv_layers": 1}, {"rule_dim": 2.5},
])
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        BehaviourNet(**settings)


def test_missing_states_get_zero_probability():
    grids, rules, labels = fake_split(6, 0, 8)
    labels["num_states"][:] = 2
    _, proportion_logits = make_model()(*as_tensors(grids, rules, labels))
    probabilities = torch.softmax(proportion_logits, dim=1)
    assert torch.all(probabilities[:, 2:] == 0)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(6))


def test_shifted_grid_gives_same_prediction():
    model = make_model()
    grids, rules, labels = fake_split(3, 0, 12)
    shifted = np.ascontiguousarray(np.roll(grids, (3, 5), axis=(2, 3)))
    first = model(*as_tensors(grids, rules, labels))
    second = model(*as_tensors(shifted, rules, labels))
    for a, b in zip(first, second):
        finite = torch.isfinite(a)
        assert torch.allclose(a[finite], b[finite], atol=1e-5)


def test_rule_only_ignores_grid():
    model = make_model(use_grid=False)
    grids, rules, labels = fake_split(3, 0, 8)
    other_grids, _, _ = fake_split(3, 9, 8)
    first = model(*as_tensors(grids, rules, labels))
    second = model(*as_tensors(other_grids, rules, labels))
    for a, b in zip(first, second):
        assert torch.equal(a, b)


def test_loss_ignores_missing_states():
    grids, rules, labels = fake_split(4, 0, 8)
    labels["num_states"][:] = 2
    labels["proportions"][:] = [0.3, 0.7, 0.0, 0.0]
    class_logits, proportion_logits = make_model()(*as_tensors(grids, rules, labels))
    loss, parts = compute_loss(class_logits, proportion_logits, torch.from_numpy(labels["behaviour"]),
                               torch.from_numpy(labels["proportions"]), 1.0)
    assert torch.isfinite(loss)
    assert all(np.isfinite(value) for value in parts.values())


def test_learns_fake_data_quickly(tmp_path):
    result = train(small_config(tmp_path), verbose=False)
    assert result["metrics"]["val_class_accuracy"] > 0.8
    assert result["metrics"]["val_proportion_error"] < 0.1
    assert (tmp_path / "model.pt").is_file()
    assert read_model_info(tmp_path / "model.pt")["metrics"]["best_epoch"] >= 1


def test_training_is_reproducible(tmp_path):
    config = small_config(tmp_path, training={"batch_size": 32, "learning_rate": 0.003, "max_epochs": 3,
                                              "patience": 5, "proportion_weight": 10.0})
    first = train({**config, "output": str(tmp_path / "a.pt")}, verbose=False)["model"].state_dict()
    second = train({**config, "output": str(tmp_path / "b.pt")}, verbose=False)["model"].state_dict()
    assert all(torch.equal(first[key], second[key]) for key in first)


def test_read_config_errors(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"name": "x"}', encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        read_config(path, tmp_path)
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON"):
        read_config(path, tmp_path)
    with pytest.raises(FileNotFoundError):
        read_config(tmp_path / "missing.json", tmp_path)


def write_config(tmp_path, **changes):
    config = small_config(tmp_path, **{"output": "model.pt", **changes})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_read_config_keeps_paths_inside_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    with pytest.raises(ValueError, match="inside the project"):
        read_config(write_config(tmp_path), project)
    path = write_config(project, output="../outside.pt")
    with pytest.raises(ValueError, match="inside the project"):
        read_config(path, project)
    path = write_config(project, dataset="../../data")
    with pytest.raises(ValueError, match="inside the project"):
        read_config(path, project)
    assert read_config(write_config(project), project)["output"] == str((project / "model.pt").resolve())


@pytest.mark.parametrize("name", ["../x", "a/b", "", 7])
def test_read_config_rejects_bad_names(tmp_path, name):
    with pytest.raises(ValueError, match="name"):
        read_config(write_config(tmp_path, name=name), tmp_path)


def test_read_config_limits_epochs(tmp_path):
    training = {"batch_size": 32, "learning_rate": 0.003, "max_epochs": MAX_EPOCHS + 1, "patience": 5,
                "proportion_weight": 10.0}
    with pytest.raises(ValueError, match="max_epochs"):
        read_config(write_config(tmp_path, training=training), tmp_path)


def test_save_history_checks_name_and_folder(tmp_path):
    history = [{"epoch": 1, "train_loss": 1.0, "val_loss": 1.0, "val_class_accuracy": 0.5,
                "val_proportion_error": 0.1}]
    with pytest.raises(ValueError, match="name"):
        save_history(history, "../x", "out", tmp_path)
    with pytest.raises(ValueError, match="inside the project"):
        save_history(history, "x", "../out", tmp_path)
    save_history(history, "x", "out", tmp_path)
    assert (tmp_path / "out" / "x.csv").is_file()
    assert (tmp_path / "out" / "x.png").is_file()


def test_read_config_accepts_project_configs():
    for name in ("behaviour_2d", "behaviour_2d_rule_only", "behaviour_2d_fake", "behaviour_2d_small"):
        assert read_config(f"models/configs/{name}.json")["name"] == name


def test_predict_format():
    automaton = load_files("experiments/brians_brain_random.json")["automaton"]
    cells = np.random.default_rng(0).integers(0, 3, size=(16, 16))
    result = make_model().predict(automaton, cells)
    assert result["behaviour"] in CLASSES
    assert set(result["probabilities"]) == set(CLASSES)
    assert sum(result["probabilities"].values()) == pytest.approx(1, abs=1e-5)
    assert list(result["proportions"]) == ["OFF", "FIRING", "DYING"]
    assert sum(result["proportions"].values()) == pytest.approx(1, abs=1e-5)


def test_rule_encoding_cached_per_automaton():
    automaton = load_files("experiments/brians_brain_random.json")["automaton"]
    model = make_model()
    first = model.encoded_rule(automaton)
    assert model.encoded_rule(automaton) is first
    copy_of_automaton = dict(automaton)
    assert model.encoded_rule(copy_of_automaton) is not first
    assert torch.equal(model.encoded_rule(copy_of_automaton), first)


def test_save_load_same_predictions(tmp_path):
    model = make_model()
    save_model(model, tmp_path / "m.pt", {"val_class_accuracy": 0.5})
    loaded = load_model(tmp_path / "m.pt")
    batch = as_tensors(*fake_split(4, 0, 8))
    model.eval()
    for a, b in zip(model(*batch), loaded(*batch)):
        assert torch.equal(a, b)
    assert loaded.config() == model.config()
    assert read_model_info(tmp_path / "m.pt")["metrics"] == {"val_class_accuracy": 0.5}


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "nu_exista.pt")
