from __future__ import annotations

import argparse
import copy
import csv
import inspect
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from cellab.conventions import PROJECT_ROOT
from cellab.dataset import load_split
from cellab.loader import safe_path
from cellab.nn_model import CLASSES, RULE_DIM, S_MAX, BehaviourNet, save_model

REQUIRED_KEYS = ("name", "seed", "dataset", "model", "training", "output")
TRAINING_KEYS = ("batch_size", "learning_rate", "max_epochs", "patience", "proportion_weight")
MAX_EPOCHS = 10000
NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
MODEL_KEYS = tuple(name for name in inspect.signature(BehaviourNet.__init__).parameters if name != "self")


def _check_positive(section: dict[str, Any], key: str, where: str, allow_zero: bool = False) -> None:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}.{key} must be a number, got {value!r}")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{where}.{key} must be {'at least 0' if allow_zero else 'greater than 0'}, got {value!r}")


def _check_training(training: Any) -> None:
    if not isinstance(training, dict):
        raise ValueError("training must be a JSON object")
    for key in TRAINING_KEYS:
        if key not in training:
            raise ValueError(f"training.{key} is missing")
        _check_positive(training, key, "training", allow_zero=key == "proportion_weight")
    for key in ("batch_size", "max_epochs", "patience"):
        if not isinstance(training[key], int):
            raise ValueError(f"training.{key} must be an integer, got {training[key]!r}")
    if training["max_epochs"] > MAX_EPOCHS:
        raise ValueError(f"training.max_epochs must be at most {MAX_EPOCHS}, got {training['max_epochs']}")


def _check_model(model: Any) -> None:
    if not isinstance(model, dict):
        raise ValueError("model must be a JSON object")
    unknown = [key for key in model if key not in MODEL_KEYS]
    if unknown:
        raise ValueError(f"unknown model settings: {', '.join(unknown)} (allowed: {', '.join(MODEL_KEYS)})")


def _check_fake(fake: Any) -> None:
    if not isinstance(fake, dict):
        raise ValueError("a fake dataset needs a 'fake' section with train, val and size")
    for key in ("train", "val", "size"):
        _check_positive(fake, key, "fake")


def _inside_project(value: Any, key: str, project_root: str | Path) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a path, got {value!r}")
    full_path = safe_path(value, project_root)
    if full_path is None:
        raise ValueError(f"{key} must stay inside the project folder, got {value!r}")
    return str(full_path)


def _load_json_object(path: str | Path, project_root: str | Path) -> dict[str, Any]:
    full_path = safe_path(str(path), project_root)
    if full_path is None:
        raise ValueError(f"the configuration must be inside the project folder, got {path}")
    if not full_path.is_file():
        raise FileNotFoundError(f"configuration not found: {path}")
    try:
        config = json.loads(full_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from None
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return config


def read_config(path: str | Path, project_root: str | Path = PROJECT_ROOT) -> dict[str, Any]:
    config = _load_json_object(path, project_root)
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"{path} is missing: {', '.join(missing)}")
    if not isinstance(config["name"], str) or not NAME_PATTERN.fullmatch(config["name"]):
        raise ValueError(f"name may contain only letters, digits, '_' and '-', got {config['name']!r}")

    _check_training(config["training"])
    _check_model(config["model"])
    if config["dataset"] == "fake":
        _check_fake(config.get("fake"))
    else:
        config["dataset"] = _inside_project(config["dataset"], "dataset", project_root)
    config["output"] = _inside_project(config["output"], "output", project_root)
    return config


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def fake_split(num_examples: int, seed: int, size: int = 16
               ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    num_states = rng.integers(2, S_MAX + 1, size=num_examples)

    rules = np.zeros((num_examples, RULE_DIM), dtype=np.float32)
    rules[:, :len(CLASSES) + S_MAX] = rng.normal(size=(num_examples, len(CLASSES) + S_MAX))
    behaviour = rules[:, :len(CLASSES)].argmax(axis=1).astype(np.int64)

    present = np.arange(S_MAX)[None, :] < num_states[:, None]
    scores = np.where(present, np.exp(rules[:, len(CLASSES):len(CLASSES) + S_MAX]), 0.0)
    proportions = (scores / scores.sum(axis=1, keepdims=True)).astype(np.float32)

    cells = (rng.random((num_examples, size, size)) * num_states[:, None, None]).astype(np.int64)
    grids = np.eye(S_MAX, dtype=np.float32)[cells].transpose(0, 3, 1, 2)

    labels = {
        "behaviour": behaviour,
        "proportions": proportions,
        "num_states": num_states.astype(np.int64),
        "start": np.where(behaviour == 2, -1, rng.integers(0, 50, size=num_examples)),
        "length": np.where(behaviour == 2, -1, np.where(behaviour == 0, 1, 2)),
        "rule_id": np.arange(num_examples, dtype=np.int64),
    }
    return np.ascontiguousarray(grids), rules, labels


def load_data(config: dict[str, Any]) -> dict[str, tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]]:
    if config["dataset"] == "fake":
        fake = config["fake"]
        return {
            "train": fake_split(fake["train"], config["seed"], fake["size"]),
            "val": fake_split(fake["val"], config["seed"] + 1, fake["size"]),
        }

    data = {}
    for split in ("train", "val"):
        grids, rules, labels, _ = load_split(config["dataset"], split)
        data[split] = (grids, rules, labels)
    return data


def make_loader(grids: np.ndarray, rules: np.ndarray, labels: dict[str, np.ndarray],
                batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    dataset = TensorDataset(
        torch.as_tensor(grids, dtype=torch.float32),
        torch.as_tensor(rules, dtype=torch.float32),
        torch.as_tensor(labels["num_states"], dtype=torch.int64),
        torch.as_tensor(labels["behaviour"], dtype=torch.int64),
        torch.as_tensor(labels["proportions"], dtype=torch.float32),
    )
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator, num_workers=0)


def compute_loss(class_logits: torch.Tensor, proportion_logits: torch.Tensor,
                 behaviour: torch.Tensor, proportions: torch.Tensor,
                 proportion_weight: float) -> tuple[torch.Tensor, dict[str, float]]:
    class_loss = F.cross_entropy(class_logits, behaviour)
    proportion_loss = F.mse_loss(torch.softmax(proportion_logits, dim=1), proportions)
    total = class_loss + proportion_weight * proportion_loss
    return total, {"loss": total.item(), "class_loss": class_loss.item(), "proportion_loss": proportion_loss.item()}


def train_one_epoch(model: BehaviourNet, loader: DataLoader, optimizer: torch.optim.Optimizer,
                    proportion_weight: float) -> dict[str, float]:
    model.train()
    sums = {"loss": 0.0, "class_loss": 0.0, "proportion_loss": 0.0}
    count = 0
    for grids, rules, num_states, behaviour, proportions in loader:
        optimizer.zero_grad()
        class_logits, proportion_logits = model(grids, rules, num_states)
        loss, parts = compute_loss(class_logits, proportion_logits, behaviour, proportions, proportion_weight)
        loss.backward()
        optimizer.step()
        size = len(behaviour)
        for key in sums:
            sums[key] += parts[key] * size
        count += size
    return {key: value / count for key, value in sums.items()}


@torch.no_grad()
def evaluate(model: BehaviourNet, loader: DataLoader, proportion_weight: float) -> dict[str, float]:
    model.eval()
    sums = {"loss": 0.0, "class_loss": 0.0, "proportion_loss": 0.0}
    correct = 0
    proportion_error = 0.0
    per_class_correct = np.zeros(len(CLASSES))
    per_class_total = np.zeros(len(CLASSES))
    count = 0
    for grids, rules, num_states, behaviour, proportions in loader:
        class_logits, proportion_logits = model(grids, rules, num_states)
        _, parts = compute_loss(class_logits, proportion_logits, behaviour, proportions, proportion_weight)
        size = len(behaviour)
        for key in sums:
            sums[key] += parts[key] * size

        predicted = class_logits.argmax(dim=1)
        hits = predicted == behaviour
        correct += int(hits.sum())
        for index in range(len(CLASSES)):
            in_class = behaviour == index
            per_class_total[index] += int(in_class.sum())
            per_class_correct[index] += int((hits & in_class).sum())

        difference = (torch.softmax(proportion_logits, dim=1) - proportions).abs().sum(dim=1)
        proportion_error += float((difference / num_states).sum())
        count += size

    result = {key: value / count for key, value in sums.items()}
    result["class_accuracy"] = correct / count
    result["proportion_error"] = proportion_error / count
    for index, name in enumerate(CLASSES):
        total = per_class_total[index]
        result[f"accuracy_{name}"] = float(per_class_correct[index] / total) if total else None
    return result


def train(config: dict[str, Any], verbose: bool = True) -> dict[str, Any]:
    set_seed(config["seed"])
    data = load_data(config)
    training = config["training"]
    weight = training["proportion_weight"]

    train_loader = make_loader(*data["train"], training["batch_size"], True, config["seed"])
    val_loader = make_loader(*data["val"], training["batch_size"], False, config["seed"])

    model = BehaviourNet(**config["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"], weight_decay=0.0)

    history = []
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_val: dict[str, float] = {}
    waiting = 0
    started = time.perf_counter()

    max_epochs = min(int(training["max_epochs"]), MAX_EPOCHS)
    for epoch in range(1, max_epochs + 1):
        train_result = train_one_epoch(model, train_loader, optimizer, weight)
        val_result = evaluate(model, val_loader, weight)
        history.append({
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "val_loss": val_result["loss"],
            "val_class_accuracy": val_result["class_accuracy"],
            "val_proportion_error": val_result["proportion_error"],
        })
        if verbose:
            print(f"epoch {epoch:3d}  train loss {train_result['loss']:.4f}  val loss {val_result['loss']:.4f}  "
                  f"val accuracy {val_result['class_accuracy']:.3f}  "
                  f"val proportion error {val_result['proportion_error']:.4f}")

        if val_result["loss"] < best_loss:
            best_loss = val_result["loss"]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_val = val_result
            waiting = 0
        else:
            waiting += 1
            if waiting >= training["patience"]:
                break

    model.load_state_dict(best_state)
    metrics = {
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "val_class_accuracy": best_val["class_accuracy"],
        "val_proportion_error": best_val["proportion_error"],
        **{key: value for key, value in best_val.items() if key.startswith("accuracy_")},
        "train_seconds": round(time.perf_counter() - started, 2),
        "parameters": model.count_parameters(),
        "use_grid": model.use_grid,
    }
    save_model(model, config["output"], metrics)
    return {"history": history, "metrics": metrics, "model": model}


def save_history(history: list[dict[str, Any]], name: str, folder: str | Path = "reports/d3/training",
                 project_root: str | Path = PROJECT_ROOT) -> None:
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError(f"name may contain only letters, digits, '_' and '-', got {name!r}")
    target = safe_path(str(folder), project_root)
    if target is None:
        raise ValueError(f"the history folder must be inside the project folder, got {folder}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target.mkdir(parents=True, exist_ok=True)
    with (target / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.plot(epochs, [row["train_loss"] for row in history], label="train")
    left.plot(epochs, [row["val_loss"] for row in history], label="validation")
    left.set_xlabel("epoch")
    left.set_ylabel("loss")
    left.legend()
    right.plot(epochs, [row["val_class_accuracy"] for row in history])
    right.set_xlabel("epoch")
    right.set_ylabel("validation class accuracy")
    right.set_ylim(0, 1)
    figure.suptitle(name)
    figure.tight_layout()
    figure.savefig(target / f"{name}.png", dpi=120)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a BehaviourNet.")
    parser.add_argument("config", help="training configuration, e.g. models/configs/behaviour_2d.json")
    args = parser.parse_args(argv)

    config = read_config(args.config)
    result = train(config)
    save_history(result["history"], config["name"])
    print(json.dumps(result["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
