#!/usr/bin/env python3
"""Why do DPQ and BDPQ score low? Per-objective failure attribution (Task 4e).

A molecule "succeeds" when SOME candidate in the beam improves EVERY objective. That single
boolean hides which objective did the blocking, and under best-of-20 the question is ambiguous:
different candidates fail on different objectives. Three readings are reported so the answer
does not depend on the framing.

  marginal   was objective k improved by ANY candidate, ignoring the others?
             A low marginal means the property is hard on its own.
  hard block among FAILED molecules, objectives no candidate improved at all.
  conflict   among FAILED molecules, objective PAIRS where each is met by SOME candidate but
             NO SINGLE candidate meets both. This is the trade-off signature: easy separately,
             impossible together. (Requiring the pair to be unmet by every candidate is what
             makes this different from "both objectives are easy".)

Success is recomputed here from raw predictions with the same rule as score_ind_tasks.py
(strictly positive change in every objective, tolerance 1e-12), not read from metrics.json.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

IND_TASKS = [
    "bbbp+drd2+plogp", "bbbp+drd2+qed", "bbbp+plogp+qed",
    "drd2+plogp+qed", "bbbp+drd2+plogp+qed",
]
ABBREV = dict(zip(IND_TASKS, ["BDP", "BDQ", "BPQ", "DPQ", "BDPQ"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", type=Path, required=True, help="dir of predictions_*.jsonl")
    ap.add_argument("--oracles", type=Path, required=True)
    ap.add_argument("--data", type=Path,
                    default=Path("/data/jarret/molecular_optimization/test.jsonl"))
    ap.add_argument("--setting", default="seen")
    ap.add_argument("--out", type=Path, default=Path("docs/artifacts/failure_modes.json"))
    ap.add_argument("--scripts", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()

    sys.path.insert(0, str(args.scripts))
    from mumo_property_oracles import canonical_smiles, extract_smiles  # noqa: E402

    values = json.loads(args.oracles.read_text())["values"]

    rows = {}
    for line in args.data.open():
        r = json.loads(line)
        if r["task"] in IND_TASKS and r["instr_setting"] == args.setting:
            rows[r["id"]] = r
    if not rows:
        raise SystemExit("no matching rows -- check --data and --setting")

    preds: dict[str, list[str]] = {}
    shards = sorted(args.preds.glob("predictions_*.jsonl"))
    if not shards:
        raise SystemExit(f"no prediction shards in {args.preds}")
    for shard in shards:
        for line in shard.open():
            item = json.loads(line)
            preds.setdefault(item["id"], []).append(item["prediction"])

    report: dict[str, dict] = {}
    for task in IND_TASKS:
        ids = sorted(i for i in rows if rows[i]["task"] == task)
        props = [o["property"] for o in rows[ids[0]]["objectives"]]
        n = len(ids)
        marginal = {p: 0 for p in props}
        hard_block = {p: 0 for p in props}
        conflict = {f"{a}|{b}": 0 for a, b in combinations(props, 2)}
        joint = 0
        shortfall: dict[int, int] = {}
        unreachable = 0   # a failure where some objective no candidate could meet
        combo_only = 0    # a failure where each objective was reachable, never together

        for i in ids:
            row = rows[i]
            src = canonical_smiles(row["source_smiles"])
            sat_any = {p: False for p in props}      # objective p met by some candidate
            pair_ok = {q: False for q in conflict}   # BOTH met by one and the same candidate
            best = 0                                  # most objectives met by ONE candidate
            ok = False
            for text in preds.get(i, []):
                cand = extract_smiles(text)
                if not cand or cand == src or cand not in values or src not in values:
                    continue
                met = []
                for o in row["objectives"]:
                    sign = 1 if o["direction"] == "increase" else -1
                    d = sign * (values[cand][o["property"]] - values[src][o["property"]])
                    met.append(d > 1e-12)
                d_met = dict(zip(props, met))
                for p, m in d_met.items():
                    sat_any[p] |= m
                for a, b in combinations(props, 2):
                    pair_ok[f"{a}|{b}"] |= (d_met[a] and d_met[b])
                best = max(best, sum(met))
                ok |= all(met)
            joint += ok
            for p in props:
                marginal[p] += sat_any[p]
            if not ok:
                shortfall[len(props) - best] = shortfall.get(len(props) - best, 0) + 1
                if all(sat_any.values()):
                    combo_only += 1
                else:
                    unreachable += 1
                for p in props:
                    if not sat_any[p]:
                        hard_block[p] += 1
                for a, b in combinations(props, 2):
                    k = f"{a}|{b}"
                    if sat_any[a] and sat_any[b] and not pair_ok[k]:
                        conflict[k] += 1

        nf = n - joint
        report[task] = {
            "abbr": ABBREV[task], "n": n, "joint_sr": round(100 * joint / n, 2),
            "failures": nf,
            "failures_unreachable": unreachable,
            "failures_combination_only": combo_only,
            "marginal_sr": {p: round(100 * marginal[p] / n, 2) for p in props},
            "hard_block_pct_of_failures": {p: round(100 * hard_block[p] / nf, 2) if nf else 0.0
                                           for p in props},
            "conflict_pct_of_failures": {k: round(100 * v / nf, 2) if nf else 0.0
                                         for k, v in conflict.items()},
            "shortfall_hist": dict(sorted(shortfall.items())),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"preds": str(args.preds), "oracles": str(args.oracles),
                                    "setting": args.setting, "tasks": report}, indent=1))

    for task in IND_TASKS:
        r = report[task]
        print(f"\n{r['abbr']:5s} n={r['n']}  joint SR {r['joint_sr']:.1f}%  "
              f"failures {r['failures']}")
        print(f"      {'objective':14s}{'marginal best-of-20':>22}{'never met, % of fails':>24}")
        for p, m in r["marginal_sr"].items():
            print(f"      {p:14s}{m:21.1f}%{r['hard_block_pct_of_failures'][p]:23.1f}%")
        if r["failures"]:
            top = sorted(r["conflict_pct_of_failures"].items(), key=lambda x: -x[1])[:3]
            print("      each met alone, never by one candidate: "
                  + ", ".join(f"{k} {v:.1f}%" for k, v in top))
            print("      objectives short: "
                  + ", ".join(f"{k}:{v}" for k, v in r["shortfall_hist"].items()))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
