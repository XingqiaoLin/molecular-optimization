#!/usr/bin/env python3
"""Success Rate under progressively stricter candidate-selection rules.

The headline SR is best-of-20 with ORACLE selection: a molecule counts as solved if any of the
20 beams improves every target property, where "which one" is revealed by the oracle. No user
has that oracle at deployment. This script reports the same metric under selection rules that a
user could actually apply, so the gap between them is visible:

    SR@1       only the model's top-ranked beam counts      (no oracle -- deployment realistic)
    SR@k       any of the top-k beams by model rank         (oracle-selected within the budget)
    SR@20      the published protocol                        (= the headline)
    SR@1-rand  expected success of a uniformly random beam   (reference floor)

`beam` is the model's own ordering: HF beam search returns sequences sorted by mean per-token
log-probability (length_penalty defaults to 1.0), best first. That is TYPICALITY, not quality --
the model never sees the oracles. SR@20 - SR@1 is therefore how much of the headline depends on
hindsight selection rather than on the model's own judgement.

Success is recomputed from raw predictions with the definition in score_ind_tasks.py: strictly
positive change in EVERY objective, tolerance 1e-12. No magnitude threshold, no similarity gate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

IND_TASKS = [
    "bbbp+drd2+plogp", "bbbp+drd2+qed", "bbbp+plogp+qed",
    "drd2+plogp+qed", "bbbp+drd2+plogp+qed",
]
ABBR = {"bbbp+drd2+plogp": "BDP", "bbbp+drd2+qed": "BDQ", "bbbp+plogp+qed": "BPQ",
        "drd2+plogp+qed": "DPQ", "bbbp+drd2+plogp+qed": "BDPQ"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/data/jarret/molecular_optimization/ablation"))
    ap.add_argument("--data", type=Path, default=Path("/data/jarret/molecular_optimization/test.jsonl"))
    ap.add_argument("--oracles", type=Path,
                    default=Path("/data/jarret/molecular_optimization/merged_oracles.json"))
    ap.add_argument("--modes", nargs="+", default=["real", "aimnet2", "noimage"])
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    ap.add_argument("--setting", default="seen")
    ap.add_argument("--out", type=Path, default=Path("docs/artifacts/sr_ladder.json"))
    ap.add_argument("--scripts", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()

    sys.path.insert(0, str(args.scripts))
    from mumo_property_oracles import canonical_smiles, extract_smiles  # noqa: E402
    from rdkit import RDLogger  # noqa: E402
    RDLogger.DisableLog("rdApp.*")

    values = json.loads(args.oracles.read_text())["values"]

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

    record = {"setting": args.setting, "n_instances": len(ids),
              "oracles": str(args.oracles), "ks": args.ks, "arms": {}}

    for mode in args.modes:
        shards = sorted((args.root / mode).glob("predictions_*.jsonl"))
        if not shards:
            raise SystemExit(f"no prediction shards in {args.root / mode}")
        # per id: list of (beam_rank, prediction)
        preds: dict[str, list[tuple[int, str]]] = {}
        for shard in shards:
            for line in shard.open():
                it = json.loads(line)
                preds.setdefault(it["id"], []).append((it["beam"], it["prediction"]))

        # per-beam success vector, ordered by the model's own rank
        succ_by_beam: dict[str, list[bool]] = {}
        for i in ids:
            src = canonical_smiles(rows[i]["source_smiles"])
            ordered = [t for _, t in sorted(preds.get(i, []), key=lambda x: x[0])]
            succ_by_beam[i] = [improves(rows[i], extract_smiles(t), src) for t in ordered]

        arm = {"per_task": {}, "overall": {}}
        for k in args.ks:
            arm["overall"][f"SR@{k}"] = round(
                100 * sum(any(succ_by_beam[i][:k]) for i in ids) / len(ids), 2)
        # expected success of one uniformly random beam
        arm["overall"]["SR@1_random"] = round(
            100 * sum(sum(v) / len(v) for v in (succ_by_beam[i] for i in ids) if v) / len(ids), 2)

        for t in IND_TASKS:
            tids = [i for i in ids if rows[i]["task"] == t]
            d = {f"SR@{k}": round(100 * sum(any(succ_by_beam[i][:k]) for i in tids) / len(tids), 2)
                 for k in args.ks}
            d["n"] = len(tids)
            arm["per_task"][ABBR[t]] = d
        record["arms"][mode] = arm

    # ---- print ----
    ks = args.ks
    print(f"\nSuccess Rate by selection rule  (IND/{args.setting}, n = {len(ids)} instances)")
    print("beam rank = model's mean per-token log-prob ordering; SR@1 uses no oracle.\n")
    head = f"{'arm':10s}" + "".join(f"{'SR@'+str(k):>9}" for k in ks) + f"{'SR@1_rand':>11}" + f"{'@20-@1':>9}"
    print(head); print("-" * len(head))
    for mode in args.modes:
        o = record["arms"][mode]["overall"]
        line = f"{mode:10s}" + "".join(f"{o['SR@'+str(k)]:>9.2f}" for k in ks)
        line += f"{o['SR@1_random']:>11.2f}"
        line += f"{o[f'SR@{max(ks)}'] - o['SR@1']:>9.2f}"
        print(line)

    print(f"\nPer-task SR@1 vs SR@20")
    head2 = f"{'arm':10s}" + "".join(f"{a:>16}" for a in ABBR.values())
    print(head2); print("-" * len(head2))
    for mode in args.modes:
        pt = record["arms"][mode]["per_task"]
        print(f"{mode:10s}" + "".join(f"{pt[a]['SR@1']:>7.1f}/{pt[a][f'SR@{max(ks)}']:<8.1f}" for a in ABBR.values()))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
