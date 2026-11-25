#!/usr/bin/env python3
"""Score the five GeLLMO IND tasks (BDP, BDQ, BPQ, DPQ, BDPQ) under best-of-N evaluation.

A row counts as a success when at least one valid, non-copy candidate strictly improves
every requested property direction under raw oracle float values.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mumo_property_oracles import canonical_smiles, extract_smiles

IND_TASKS = [
    "bbbp+drd2+plogp",
    "bbbp+drd2+qed",
    "bbbp+plogp+qed",
    "drd2+plogp+qed",
    "bbbp+drd2+plogp+qed",
]
ABBREVIATION = dict(zip(IND_TASKS, ["BDP", "BDQ", "BPQ", "DPQ", "BDPQ"]))
GELLMO_SR = {"BDP": 81.40, "BDQ": 82.60, "BPQ": 96.20, "DPQ": 66.60, "BDPQ": 57.40}


def improves(row: dict, candidate: str | None, source: str | None, values: dict[str, dict[str, float]]) -> bool:
    """Return True iff every requested property direction strictly improves on raw oracle floats."""
    if not candidate or candidate == source:
        return False
    if candidate not in values or source not in values:
        return False
    for objective in row["objectives"]:
        prop = objective["property"]
        sign = 1 if objective["direction"] == "increase" else -1
        a, b = values[candidate][prop], values[source][prop]
        if sign * (a - b) <= 1e-12:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared test.jsonl path")
    parser.add_argument("--predictions", type=Path, required=True, help="Directory with predictions_*.jsonl")
    parser.add_argument("--oracles", type=Path, required=True, help="Oracle JSON cache from parallel_oracles.py")
    parser.add_argument("--output", type=Path, default=None, help="Optional output metrics JSON path")
    parser.add_argument("--setting", default="seen", choices=["seen", "unseen", "both"])
    parser.add_argument("--label", default="")
    parser.add_argument("--raw", action="store_true", default=True, help="Compare raw oracle float values (default)")
    args = parser.parse_args()

    values = json.loads(args.oracles.read_text())["values"]
    predicted: dict[str, list[dict]] = {}
    for path in sorted(args.predictions.glob("predictions_*.jsonl")):
        for line in path.open():
            item = json.loads(line)
            predicted.setdefault(item["id"], []).append(item)

    stats = defaultdict(lambda: {"n": 0, "success": 0, "covered": 0, "candidates": 0, "unscored": 0})
    for line in args.data.open():
        row = json.loads(line)
        if row["task"] not in IND_TASKS:
            continue
        if args.setting != "both" and row["instr_setting"] != args.setting:
            continue
        bucket = stats[row["task"]]
        bucket["n"] += 1
        items = predicted.get(row["id"])
        if not items:
            continue
        bucket["covered"] += 1
        source = canonical_smiles(row["source_smiles"])
        candidates = []
        for item in items:
            texts = item.get("predictions") or [item["prediction"]]
            candidates.extend(extract_smiles(t) for t in texts)
        bucket["candidates"] += len(candidates)
        bucket["unscored"] += sum(1 for c in candidates if c and c not in values)
        if any(improves(row, c, source, values) for c in candidates):
            bucket["success"] += 1

    print(f"{args.label or args.predictions}   setting={args.setting}")
    header = ("task", "abbr", "n", "cand/row", "ours", "GeLLMO")
    print("{:22s} {:5s} {:>5s} {:>9s} {:>7s} {:>7s}".format(*header))
    rates = []
    for task in IND_TASKS:
        bucket = stats.get(task)
        if not bucket or not bucket["n"]:
            print("{:22s} {:5s}  MISSING".format(task, ABBREVIATION[task]))
            continue
        covered, total = bucket["covered"], bucket["n"]
        if covered != total:
            print("{:22s} {:5s}  INCOMPLETE {}/{} rows have predictions".format(task, ABBREVIATION[task], covered, total))
        if not covered:
            continue
        if bucket["unscored"]:
            print(
                "{:22s} {:5s}  {} of {} candidates have no oracle value; this number is a floor, not a result".format(
                    task, ABBREVIATION[task], bucket["unscored"], bucket["candidates"]
                )
            )
        rate = bucket["success"] / covered * 100
        rates.append(rate)
        print(
            "{:22s} {:5s} {:5d} {:9.1f} {:7.1f} {:7.1f}".format(
                task, ABBREVIATION[task], covered, bucket["candidates"] / covered, rate, GELLMO_SR[ABBREVIATION[task]]
            )
        )
    if rates:
        print("{:22s} {:5s} {:5s} {:9s} {:7.1f} {:7.1f}".format("MEAN over 5 IND", "", "", "", sum(rates) / len(rates), 76.8))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "setting": args.setting,
                    "label": args.label,
                    "tasks": {t: dict(stats[t]) for t in IND_TASKS if t in stats},
                    "gellmo_reference": GELLMO_SR,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
