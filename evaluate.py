"""evaluate.py – The results of Deliverable 3: tables (.csv) and plots (.png) in reports/d3/.

Usage:
    python evaluate.py                          the models listed in reports/d3/evaluation.json
    python evaluate.py --perfect                also the perfect model (to check the evaluation)
    python evaluate.py --dataset datasets/generated/small --perfect
    python evaluate.py --config reports/d3/evaluation.json

Every model that exists is measured on the parts of the config (test and known):
    most_frequent  – always the most frequent behaviour of train (always there)
    budget_k       – the budget engine for every k of the config (cellab/budget_baseline.py)
    network, ...   – the trained networks of the config (cellab/nn_model.py, models/*.pt)
    perfect        – only with --perfect: the exact labels, so every score must be perfect
A model that is not in the project yet is skipped, with a message.

Written in the output folder (with --perfect or another dataset than the one
of the config: in its stand_in/ subfolder, so they never mix with the real results):
    comparison.csv          accuracy (overall and per behaviour), proportion error, for every model and part
    confusion.csv           the confusion matrices
    known_automata.csv      every known automaton: what is true and what each model says
    timing.csv              the time of one answer (it changes a little from run to run)
    questions.json          the questions file of the dataset, with the answer of each model under every question
    accuracy_by_behaviour.png, confusion_<model>.png, accuracy_vs_time.png
Everything except timing.csv and accuracy_vs_time.png is the same on every run.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cellab.dataset import BEHAVIOURS, load_info  # noqa: E402
from cellab.evaluation import (  # noqa: E402
    MostFrequentModel, PerfectModel, budget_fallback, dataset_automata, evaluate_part, load_part, per_automaton,
    write_questions_with_answers,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = "reports/d3/evaluation.json"

SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
PNG_METADATA = {"Software": None}   # no version string, so the files do not change between machines
BEHAVIOUR_LABELS = {"stable": "stable", "cycle": "cycle", "no_repeat": "no repeat"}


# ---------------------------------------------------------------------------
# The models
# ---------------------------------------------------------------------------

def _optional(module: str, name: str):
    """A function or class of a module that may not be in the project yet (None then)."""
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError):
        return None


def build_models(config: dict[str, Any], dataset: Path, perfect: bool) -> dict[str, Any]:
    """name -> model, in the order of the tables: baselines, then networks, then perfect."""
    train = load_part(dataset, "train")["labels"]
    models: dict[str, Any] = {"most_frequent": MostFrequentModel.from_labels(train["behaviour"])}

    budget_engine = _optional("cellab.budget_baseline", "BudgetEngine")
    if budget_engine is None:
        print("• budget engine skipped: cellab/budget_baseline.py is not in the project yet")
    else:
        for k in config.get("budgets", []):
            models[f"budget_{k}"] = budget_engine(k, budget_fallback(train, k))

    load_model = _optional("cellab.nn_model", "load_model")
    for name, path in config.get("models", {}).items():
        if load_model is None:
            print(f"• {name} skipped: cellab/nn_model.py is not in the project yet")
        elif not (PROJECT_ROOT / path).exists():
            print(f"• {name} skipped: {path} does not exist (train it with train.py)")
        else:
            models[name] = load_model(PROJECT_ROOT / path)

    if perfect:
        models["perfect"] = PerfectModel(load_info(dataset)["limit"])
    return models


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _number(value) -> str:
    return "" if value is None else f"{value:.6f}"


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _comparison_row(part: str, model: str, result: dict[str, Any]) -> list[Any]:
    return ([part, model, result["examples"], _number(result["accuracy"])]
            + [_number(result["per_class"][name]) for name in BEHAVIOURS]
            + [_number(result["mean_abs_error"]), _number(result["cells_error"])])


def _confusion_rows(part: str, model: str, matrix: np.ndarray) -> list[list[Any]]:
    return [[part, model, BEHAVIOURS[true_code], BEHAVIOURS[guess_code], int(count)]
            for (true_code, guess_code), count in np.ndenumerate(matrix)]


def _timing_row(part: str, model: str, result: dict[str, Any]) -> list[Any]:
    seconds = result["seconds_per_example"]
    return [part, model, _number(None if seconds is None else 1000 * seconds)]


def _known_row(model: str, row: dict[str, Any]) -> list[Any]:
    return ([row["automaton"], model, row["examples"], _number(row["accuracy"])]
            + [row["true"][name] for name in BEHAVIOURS]
            + [row["predicted"][name] for name in BEHAVIOURS]
            + [_number(row["mean_abs_error"])])


def write_tables(out: Path, results: dict[str, dict[str, dict]], known_rows: dict[str, list]) -> None:
    comparison, confusion, timing = [], [], []
    for part, by_model in results.items():
        for model, result in by_model.items():
            comparison.append(_comparison_row(part, model, result))
            confusion.extend(_confusion_rows(part, model, result["confusion"]))
            timing.append(_timing_row(part, model, result))
    known = [_known_row(model, row) for model, rows in known_rows.items() for row in rows]

    _write_csv(out / "comparison.csv",
               ["part", "model", "examples", "accuracy"] + [f"accuracy_{name}" for name in BEHAVIOURS]
               + ["proportion_error", "cells_error"], comparison)
    _write_csv(out / "confusion.csv", ["part", "model", "true", "predicted", "count"], confusion)
    _write_csv(out / "timing.csv", ["part", "model", "ms_per_example"], timing)
    _write_csv(out / "known_automata.csv",
               ["automaton", "model", "examples", "accuracy"] + [f"true_{name}" for name in BEHAVIOURS]
               + [f"predicted_{name}" for name in BEHAVIOURS] + ["proportion_error"], known)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _style(ax, title: str) -> None:
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path: Path, rect=(0, 0, 1, 1)) -> None:
    fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=150, metadata=PNG_METADATA)
    plt.close(fig)


def plot_accuracy_by_behaviour(out: Path, results: dict[str, dict[str, dict]]) -> None:
    """One panel per part: for each model, the accuracy overall and on each behaviour."""
    parts = list(results)
    models = list(next(iter(results.values())))
    groups = ["all"] + list(BEHAVIOURS)
    width = 0.8 / len(models)
    fig, axes = plt.subplots(1, len(parts), figsize=(6 * len(parts), 4), sharey=True, squeeze=False)
    for ax, part in zip(axes[0], parts):
        for index, model in enumerate(models):
            result = results[part][model]
            values = [result["accuracy"]] + [result["per_class"][name] for name in BEHAVIOURS]
            x = np.arange(len(groups)) + (index - (len(models) - 1) / 2) * width
            ax.bar(x, [100 * (v or 0) for v in values], width * 0.92,
                   color=SERIES_COLORS[index % len(SERIES_COLORS)], label=model)
        ax.set_xticks(np.arange(len(groups)), ["all"] + [BEHAVIOUR_LABELS[n] for n in BEHAVIOURS])
        ax.set_ylim(0, 100)
        _style(ax, f"{part}: {results[part][models[0]]['examples']} examples")
    axes[0][0].set_ylabel("correct behaviour (%)", color=MUTED)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncols=min(len(models), 6), loc="lower center")
    _save(fig, out / "accuracy_by_behaviour.png", rect=(0, 0.08, 1, 1))


def plot_confusion(out: Path, model: str, results: dict[str, dict[str, dict]]) -> None:
    parts = list(results)
    labels = [BEHAVIOUR_LABELS[name] for name in BEHAVIOURS]
    fig, axes = plt.subplots(1, len(parts), figsize=(4.2 * len(parts), 3.8), squeeze=False)
    for ax, part in zip(axes[0], parts):
        matrix = results[part][model]["confusion"]
        rows = matrix.sum(axis=1, keepdims=True)
        shares = np.divide(matrix, rows, out=np.zeros(matrix.shape), where=rows > 0)
        ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        for (row, column), count in np.ndenumerate(matrix):
            ax.text(column, row, str(count), ha="center", va="center", fontsize=10,
                    color="white" if shares[row, column] > 0.6 else TEXT)
        ax.set_xticks(range(len(labels)), labels, fontsize=9)
        ax.set_yticks(range(len(labels)), labels, fontsize=9)
        ax.set_xlabel("predicted", color=MUTED)
        ax.set_ylabel("true", color=MUTED)
        ax.set_title(f"{model}, {part}", fontsize=11, color=TEXT, loc="left")
    _save(fig, out / f"confusion_{model}.png")


def plot_accuracy_vs_time(out: Path, part: str, results: dict[str, dict]) -> None:
    """Accuracy against the time of one answer; the budget engines are joined by a line."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    budgets = sorted((name for name in results if name.startswith("budget_")), key=lambda n: int(n.split("_")[1]))
    if budgets:
        x = [1000 * results[name]["seconds_per_example"] for name in budgets]
        y = [100 * results[name]["accuracy"] for name in budgets]
        ax.plot(x, y, color=SERIES_COLORS[0], linewidth=2, marker="o", markersize=7, label="budget engine")
        for name, xi, yi in zip(budgets, x, y):
            ax.annotate(f"k = {name.split('_')[1]}", (xi, yi), textcoords="offset points", xytext=(6, -12),
                        fontsize=8, color=MUTED)
    others = [name for name in results if name not in budgets]
    for index, name in enumerate(others, start=1):
        ax.plot(1000 * results[name]["seconds_per_example"], 100 * results[name]["accuracy"], linestyle="none",
                marker="o", markersize=8, color=SERIES_COLORS[index % len(SERIES_COLORS)], label=name)
    ax.set_xscale("log")
    ax.set_xlabel("time of one answer (ms, log scale)", color=MUTED)
    ax.set_ylabel("correct behaviour (%)", color=MUTED)
    ax.set_ylim(0, 100)
    _style(ax, f"Accuracy against time, {part}")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _save(fig, out / "accuracy_vs_time.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="The results of Deliverable 3.")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", help="another dataset folder than the one of the config")
    parser.add_argument("--perfect", action="store_true", help="also measure the perfect model")
    args = parser.parse_args(argv)

    config = json.loads((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    dataset = PROJECT_ROOT / (args.dataset or config["dataset"])
    out = PROJECT_ROOT / config["output"]
    if args.perfect or args.dataset:
        out = out / "stand_in"
    out.mkdir(parents=True, exist_ok=True)

    automata = dataset_automata(dataset)
    names = {rule["rule_id"]: rule["name"] for rule in load_info(dataset)["rules"]}
    models = build_models(config, dataset, args.perfect)
    print(f"• dataset {dataset}, models: {', '.join(models)}")

    results: dict[str, dict[str, dict]] = {}
    known_rows: dict[str, list] = {}
    for part in config.get("parts", ["test", "known"]):
        data = load_part(dataset, part)
        if not data["examples"]:
            print(f"• {part}: no examples, skipped")
            continue
        results[part] = {}
        for name, model in models.items():
            results[part][name] = evaluate_part(model, automata, data)
            if part == "known":
                known_rows[name] = per_automaton(data, results[part][name]["predictions"], names)
        summary = ", ".join(f"{name} {100 * r['accuracy']:.1f}%" for name, r in results[part].items())
        print(f"• {part} ({data['examples']} examples): {summary}")

    write_tables(out, results, known_rows)
    plot_accuracy_by_behaviour(out, results)
    for name in models:
        if name != "most_frequent":
            plot_confusion(out, name, results)
    if "test" in results:
        plot_accuracy_vs_time(out, "test", results["test"])
    if write_questions_with_answers(dataset, out, results) is None:
        print(f"• questions.json skipped: {dataset} has no questions file (make_dataset.py writes it)")
    print(f"• results written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
