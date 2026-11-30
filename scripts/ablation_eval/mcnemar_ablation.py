#!/usr/bin/env python3
"""Paired significance test for the image-modality ablation (real / blank / mismatch).

The modes score the SAME 2,496 evaluation instances (molecule x task; only 1,937 sources are
unique), so the per-instance outcomes are paired and
independent-proportion tests do not apply. McNemar's exact test conditions on the discordant
pairs -- molecules one mode solved and the other did not -- which is the only information a
paired comparison carries.

Success is recomputed here from the raw predictions rather than read from metrics.json,
because the test needs the per-molecule boolean, not the per-task count. The definition is
identical to score_ind_tasks.py: best-of-20, strictly positive change in EVERY objective.

Writes a JSON record and prints a table.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from math import comb
from pathlib import Path
import sys

IND_TASKS = [
    "bbbp+drd2+plogp", "bbbp+drd2+qed", "bbbp+plogp+qed",
    "drd2+plogp+qed", "bbbp+drd2+plogp+qed",
]
# Pairs are derived from --modes (combinations preserves the original
# real/blank/mismatch order for the default three-arm ablation).


def mcnemar_exact(succ_a: dict, succ_b: dict, ids: list) -> tuple[int, int, float]:
    """Return (only_a, only_b, two-sided exact p). Binomial(n, 0.5) on the discordant pairs."""
    only_a = sum(1 for i in ids if succ_a[i] and not succ_b[i])
    only_b = sum(1 for i in ids if succ_b[i] and not succ_a[i])
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return only_a, only_b, p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/data/jarret/molecular_optimization/ablation"),
                    help="Directory holding one subdirectory per mode plus oracles.json")
    ap.add_argument("--data", type=Path, default=Path("/data/jarret/molecular_optimization/test.jsonl"))
    ap.add_argument("--oracles", type=Path, default=None, help="Default: <root>/oracles.json")
    ap.add_argument("--modes", nargs="+", default=["real", "blank", "mismatch"])
    ap.add_argument("--setting", default="seen")
    ap.add_argument("--out", type=Path, default=Path("docs/artifacts/ablation_mcnemar.json"))
    ap.add_argument("--scripts", type=Path, default=Path(__file__).resolve().parent.parent,
                    help="Where to import the shared oracle helpers from (the scripts/ dir)")
    args = ap.parse_args()

    sys.path.insert(0, str(args.scripts))
    from mumo_property_oracles import canonical_smiles, extract_smiles  # noqa: E402

    oracles_path = args.oracles or (args.root / "oracles.json")
    values = json.loads(oracles_path.read_text())["values"]

    rows = {}
    for line in args.data.open():
        r = json.loads(line)
        if r["task"] in IND_TASKS and r["instr_setting"] == args.setting:
            rows[r["id"]] = r
    ids = sorted(rows)
    if not ids:
        raise SystemExit("no matching rows -- check --data and --setting")

    def improves(row: dict, cand: str | None, src: str) -> bool:
        if not cand or cand == src or cand not in values or src not in values:
            return False
        for obj in row["objectives"]:
            sign = 1 if obj["direction"] == "increase" else -1
            if sign * (values[cand][obj["property"]] - values[src][obj["property"]]) <= 1e-12:
                return False
        return True

    succ: dict[str, dict] = {}
    for mode in args.modes:
        preds: dict[str, list[str]] = {}
        shards = sorted((args.root / mode).glob("predictions_*.jsonl"))
        if not shards:
            raise SystemExit(f"no prediction shards in {args.root / mode}")
        for shard in shards:
            for line in shard.open():
                item = json.loads(line)
                preds.setdefault(item["id"], []).append(item["prediction"])
        succ[mode] = {
            i: any(improves(rows[i], extract_smiles(t), canonical_smiles(rows[i]["source_smiles"]))
                   for t in preds.get(i, []))
            for i in ids
        }

    record = {
        "n": len(ids),
        "setting": args.setting,
        "root": str(args.root),
        "oracles": str(oracles_path),
        "success_rate": {m: round(100 * sum(succ[m].values()) / len(ids), 4) for m in args.modes},
        "comparisons": [],
    }
    for a, b in combinations(args.modes, 2):
        if a not in succ or b not in succ:
            continue
        only_a, only_b, p = mcnemar_exact(succ[a], succ[b], ids)
        record["comparisons"].append({
            "a": a, "b": b, "only_a": only_a, "only_b": only_b,
            "delta_points": round(100 * (sum(succ[a].values()) - sum(succ[b].values())) / len(ids), 4),
            "p_exact_mcnemar": p,
        })

    for mode in args.modes:
        print(f"{mode:9s} SR = {record['success_rate'][mode]:.2f}%  (n={len(ids)})")
    print(f"\n{'comparison':24s}{'only A':>9}{'only B':>9}{'delta':>9}{'p (exact McNemar)':>20}")
    for c in record["comparisons"]:
        print(f"{c['a'] + ' vs ' + c['b']:24s}{c['only_a']:9d}{c['only_b']:9d}"
              f"{c['delta_points']:+9.2f}{c['p_exact_mcnemar']:20.3g}")
    print("\n'only A' = molecules A solved and B did not, and vice versa. McNemar uses only those.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
