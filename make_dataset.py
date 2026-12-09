"""Generate a dataset of generations for the neural network experiment (Deliverable 3).

Usage (from the project folder):
    python make_dataset.py datasets/configs/small.json --fake
    python make_dataset.py datasets/configs/main.json
    python make_dataset.py datasets/configs/small.json --check
    python make_dataset.py datasets/configs/small.json --fake --overwrite

The configuration is checked first; every problem is printed and nothing is
written if there is an error. The data goes to datasets/generated/<name>/,
where <name> is the name written in the configuration, together with
questions.json: questions 2, 4 and 5 for every example of test and known,
with the exact answers.

--fake   uses fake_encode_rule and fake_label_behaviour (random labels, rule
         vectors of zeros), to have data with the right form before the real
         encode_rule and label_behaviour are in the project
--check  only checks the configuration and shows what the dataset will hold
"""

from __future__ import annotations

import argparse
import sys
import time

from cellab.dataset import (
    DEFAULT_OUTPUT, build_dataset, describe, fake_encode_rule, fake_label_behaviour, load_info, read_config,
    write_questions,
)
from cellab.validator import has_errors


def _print_issues(issues: list) -> None:
    for issue in issues:
        print(f"  [{issue['level']}] [{issue['code']}] {issue['where']}: {issue['message']}")


def _report(part: str, info: dict) -> None:
    behaviours = " / ".join(f"{name} {count}" for name, count in info["behaviours"].items())
    print(f"  {part:<6} {info['examples']:>6} examples   {behaviours}")


def _pieces(fake: bool):
    """(encode_rule, label_behaviour), or None if the real ones are not in the project yet."""
    if fake:
        return fake_encode_rule, fake_label_behaviour
    try:
        from cellab.behaviour import label_behaviour
        from cellab.rule_encoding import encode_rule
    except ImportError:
        return None
    return encode_rule, label_behaviour


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a dataset of generations from a configuration file.")
    parser.add_argument("config", help="configuration file, e.g. datasets/configs/small.json")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace a dataset with the same name if it already exists")
    parser.add_argument("--fake", action="store_true",
                        help="use the fake encode_rule and label_behaviour (random labels)")
    parser.add_argument("--check", action="store_true",
                        help="only check the configuration and show what it holds")
    args = parser.parse_args(argv)

    config, issues = read_config(args.config)
    if issues:
        print(f"Problems in {args.config}:")
        _print_issues(issues)
    if config is None or has_errors(issues):
        print("Nothing was generated.")
        return 1

    print(f"Dataset '{config['name']}' from {args.config} (seed {config['seed']})")
    for line in describe(config):
        print(f"  {line}")
    if args.check:
        return 0

    pieces = _pieces(args.fake)
    if pieces is None:
        print("encode_rule (cellab/rule_encoding.py) or label_behaviour (cellab/behaviour.py) "
              "is not in the project yet. Run again with --fake to use the fake ones.")
        return 1
    if args.fake:
        print("  fake pieces: the labels are random and the rule vectors are zeros")

    started = time.perf_counter()
    try:
        target = build_dataset(config, *pieces, output=DEFAULT_OUTPUT, overwrite=args.overwrite, report=_report)
    except FileExistsError as error:
        print(f"  {error}")
        print("  Run again with --overwrite to replace it.")
        return 1

    for warning in load_info(target)["warnings"]:
        print(f"  Warning: {warning}")
    questions = write_questions(target)
    print(f"  questions and exact answers (test and known): {questions.name}")
    print(f"Done in {time.perf_counter() - started:.1f} s: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
