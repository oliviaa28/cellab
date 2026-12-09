"""Generate a dataset of generations for the neural network experiment (Deliverable 3).

Usage (from the project folder):
    python make_dataset.py datasets/configs/small.json

The configuration is checked first; every problem is printed. If it is valid,
the command shows what the dataset will hold: the world, the random rules and
how they are split, the known automata and the number of examples.
"""

from __future__ import annotations

import argparse
import sys

from cellab.dataset import describe, read_config
from cellab.validator import has_errors


def _print_issues(issues: list) -> None:
    for issue in issues:
        print(f"  [{issue['level']}] [{issue['code']}] {issue['where']}: {issue['message']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a dataset of generations from a configuration file.")
    parser.add_argument("config", help="configuration file, e.g. datasets/configs/small.json")
    args = parser.parse_args(argv)

    config, issues = read_config(args.config)
    if issues:
        print(f"Problems in {args.config}:")
        _print_issues(issues)
    if config is None or has_errors(issues):
        print("The configuration has errors.")
        return 1

    print(f"Dataset '{config['name']}' from {args.config} (seed {config['seed']})")
    for line in describe(config):
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
