"""Generate a dataset of generations for the neural network experiments (Deliverable 3).

Usage (from the project folder):
    python make_dataset.py datasets/configs/small.json
    python make_dataset.py datasets/configs/main.json --overwrite
    python make_dataset.py datasets/configs/small.json --output some/other/folder

The configuration is checked first; every problem is printed and nothing is
written if there is an error. The data goes to datasets/generated/<name>/.
"""

from __future__ import annotations

import argparse
import sys
import time

from cellab.dataset import DEFAULT_OUTPUT, build_dataset, read_config
from cellab.validator import has_errors


def _print_issues(issues: list) -> None:
    for issue in issues:
        print(f"  [{issue['level']}] [{issue['code']}] {issue['where']}: {issue['message']}")


def _report(folder: str, info: dict) -> None:
    counts = info["counts"]
    pairs = " / ".join(f"{counts[part]['pairs']}" for part in ("train", "val", "test"))
    left_out = sum(counts[part]["still_pairs_left_out"] for part in counts)
    size = f"{info['rows']} x {info['cols']}"
    line = f"  {folder:<32} {size:>10}   pairs train/val/test: {pairs}"
    if left_out:
        line += f"   (still pairs left out: {left_out})"
    print(f"{line}   {info['seconds']:.1f} s")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a dataset of generations from a configuration file.")
    parser.add_argument("config", help="configuration file, e.g. datasets/configs/small.json")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT),
                        help="folder that receives the dataset (default: datasets/generated)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace a dataset with the same name if it already exists")
    args = parser.parse_args(argv)

    config, issues = read_config(args.config)
    if issues:
        print(f"Problems in {args.config}:")
        _print_issues(issues)
    if config is None or has_errors(issues):
        print("Nothing was generated.")
        return 1

    print(f"Dataset '{config['name']}' from {args.config} (seed {config['seed']})")
    started = time.perf_counter()
    try:
        target = build_dataset(config, args.output, overwrite=args.overwrite, report=_report)
    except FileExistsError as error:
        print(f"  {error}")
        print("  Run again with --overwrite to replace it.")
        return 1
    print(f"Done in {time.perf_counter() - started:.1f} s: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
