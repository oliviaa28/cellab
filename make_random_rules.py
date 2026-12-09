"""Make the random rules of the D3 dataset (datasets/random_automata/).

Usage (from the project folder):
    python make_random_rules.py                 # 1000 rules, seed 2026
    python make_random_rules.py --count 50 --seed 7 --output datasets/some_folder

Every rule is a random automaton from cellab/random_automata.py, kept only if it
is in the D3 family: Moore neighbourhood, 2-4 states, no probabilities, and
encode_rule accepts it. Two files that describe the same rule (the same
encode_rule vector) would let a rule be in train and in test at once, so a rule
equal to one already kept is thrown away.

Most random rules become stable after a generation or two, so the classes are
balanced here: every rule is run once from a random initial state, and a third
of the rules are kept from each class (stable, cycle, no_repeat). The class of
a rule is the same for most of its initial states, so the dataset gets close to
a third of each class too.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from cellab.conventions import PROJECT_ROOT
from cellab.behaviour import label_behaviour
from cellab.dataset import BEHAVIOURS, MAX_STATES, common_experiment, make_example
from cellab.loader import load_automaton, load_experiment, safe_path
from cellab.random_automata import generate_random_automaton
from cellab.rule_encoding import encode_rule
from cellab.validator import has_errors, validate_automaton

DEFAULT_FOLDER = "datasets/random_automata"
WORLD = {"rows": 16, "cols": 16}
LIMIT = 300
RULE_PATH = "datasets/random_automata/rule.json"    # only used inside the experiment, never read


def random_rule(rng: np.random.Generator) -> dict:
    """A random Moore automaton with 2-4 states and no probabilities (raw JSON)."""
    num_states = int(rng.integers(2, MAX_STATES + 1))
    raw = generate_random_automaton(rng, "moore", num_states=num_states)
    for rule in raw["rules"]:
        rule.pop("probability", None)
    return raw


def load_rule(raw: dict) -> dict | None:
    """The rule as make_example wants it, or None if the file is not valid."""
    if has_errors(validate_automaton(raw)):
        return None
    raw_exp = common_experiment(RULE_PATH, raw, WORLD, LIMIT)
    automaton = load_automaton(raw, raw_exp)
    states = [state["name"] for state in raw["states"]]
    return {"name": raw["name"], "states": states, "automaton": automaton,
            "experiment": load_experiment(raw_exp, automaton)}


def rule_vector(raw: dict) -> np.ndarray | None:
    """The encode_rule vector of a raw automaton, or None if it is not in the D3 family."""
    rule = load_rule(raw)
    if rule is None:
        return None
    try:
        return encode_rule(rule["automaton"])
    except ValueError:
        return None


def rule_behaviour(raw: dict, seed: int, number: int) -> str | None:
    """What the rule does from one random initial state: stable, cycle or no_repeat."""
    rule = load_rule(raw)
    if rule is None:
        return None
    config = {"seed": seed, "generations": 0, "limit": LIMIT}
    return BEHAVIOURS[make_example(rule, config, number, label_behaviour)["behaviour"]]


def class_targets(count: int) -> dict[str, int]:
    """How many rules of each class: a third each, the rest to the first classes."""
    return {name: count // 3 + (1 if i < count % 3 else 0) for i, name in enumerate(BEHAVIOURS)}


def make_rules(count: int, seed: int) -> list[dict]:
    """count different random rules in the D3 family, a third of each class,
    always the same for the same seed."""
    rng = np.random.default_rng(seed)
    wanted = class_targets(count)
    rules = []
    seen = set()
    tries = 0
    while len(rules) < count:
        tries += 1
        if tries > 100 * count:
            raise RuntimeError(f"only {len(rules)} rules found in {tries - 1} tries")
        raw = random_rule(rng)
        raw["name"] = f"Candidate {tries}"
        behaviour = rule_behaviour(raw, seed, tries)
        if behaviour is None or wanted[behaviour] == 0:
            continue
        vector = rule_vector(raw)
        if vector is None or vector.tobytes() in seen:
            continue
        seen.add(vector.tobytes())
        wanted[behaviour] -= 1
        number = len(rules)
        raw["name"] = f"Random rule {number:04d}"
        raw["description"] = f"Random rule of the D3 dataset (make_random_rules.py, seed {seed}, number {number})."
        rules.append(raw)
    return rules


def write_rules(rules: list[dict], folder: Path) -> None:
    folder.mkdir(parents=True)
    for number, raw in enumerate(rules):
        text = json.dumps(raw, indent=2, ensure_ascii=False) + "\n"
        (folder / f"rule_{number:04d}.json").write_text(text, encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Make the random rules of the D3 dataset.")
    parser.add_argument("--count", type=int, default=1000, help="how many rules (default 1000)")
    parser.add_argument("--seed", type=int, default=2026, help="seed (default 2026)")
    parser.add_argument("--output", default=DEFAULT_FOLDER, help=f"folder in the project (default {DEFAULT_FOLDER})")
    args = parser.parse_args(argv)

    folder = safe_path(args.output, PROJECT_ROOT)
    if folder is None:
        print(f"The folder {args.output} must be inside the project.")
        return 1
    if folder.exists():
        print(f"{args.output} already exists. Delete it first if you want to make the rules again.")
        return 1
    if args.count < 1:
        print("--count must be at least 1.")
        return 1

    rules = make_rules(args.count, args.seed)
    write_rules(rules, folder)
    states = {n: sum(len(raw["states"]) == n for raw in rules) for n in range(2, MAX_STATES + 1)}
    print(f"{len(rules)} rules in {args.output}: " + ", ".join(f"{k} with {n} states" for n, k in states.items()))
    print("  a third of them stable, a third cycle, a third no_repeat (from one initial state each)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
