#!/usr/bin/env python3
"""Cluster-robust paired test between arms, resampling over unique SOURCE MOLECULES.

Exact McNemar (`mcnemar_ablation.py`) treats the 2,496 evaluation instances as independent.
They are not: an instance is a (molecule, task) pair, and only 1,937 source molecules are
unique -- 371 appear in more than one task. A molecule that is intrinsically hard is hard in
every task it appears in, so the discordant pairs are clustered and the exact test is
ANTI-CONSERVATIVE (its p is too small).

That is harmless for a null but not for a significant result, so this script re-tests by
resampling the 1,937 sources with replacement, carrying all instances of a drawn source
together. The bootstrap distribution of the paired SR difference then absorbs the clustering.

Reported p is the two-sided proportion of resamples on the far side of zero, which is the
bootstrap analogue of McNemar's and directly comparable to it.

`--k` selects the candidate budget: 1 = the model's top beam only (no oracle), 20 = the
published best-of-20 protocol. See ../eval_protocol/sr_ladder.py.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

IND_TASKS = ["bbbp+drd2+plogp", "bbbp+drd2+qed", "bbbp+plogp+qed",
             "drd2+plogp+qed", "bbbp+drd2+plogp+qed"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/data/jarret/molecular_optimization/ablation"))
    ap.add_argument("--data", type=Path, default=Path("/data/jarret/molecular_optimization/test.jsonl"))
    ap.add_argument("--oracles", type=Path,
                    default=Path("/data/jarret/molecular_optimization/merged_oracles.json"))
    ap.add_argument("--modes", nargs="+", default=["real", "aimnet2", "noimage"])
    ap.add_argument("--k", type=int, nargs="+", default=[1, 20])
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--setting", default="seen")
    ap.add_argument("--out", type=Path, default=Path("docs/artifacts/cluster_bootstrap.json"))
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

    def improves(row, cand, src) -> bool:
        if not cand or cand == src or cand not in values or src not in values:
            return False
        for obj in row["objectives"]:
            sign = 1 if obj["direction"] == "increase" else -1
            if sign * (values[cand][obj["property"]] - values[src][obj["property"]]) <= 1e-12:
                return False
        return True

    # success matrix per arm: ids x max(k), ordered by the model's beam rank
    kmax = max(args.k)
    succ_beam = {}
    for mode in args.modes:
        P = {}
        for sh in sorted((args.root / mode).glob("predictions_*.jsonl")):
            for line in sh.open():
                it = json.loads(line)
                P.setdefault(it["id"], []).append((it["beam"], it["prediction"]))
        M = np.zeros((len(ids), kmax), dtype=bool)
        for r, i in enumerate(ids):
            src = canonical_smiles(rows[i]["source_smiles"])
            ordered = [t for _, t in sorted(P.get(i, []), key=lambda x: x[0])][:kmax]
            for c, txt in enumerate(ordered):
                M[r, c] = improves(rows[i], extract_smiles(txt), src)
        succ_beam[mode] = M

    # cluster index: one id -> its source molecule
    srcs = [canonical_smiles(rows[i]["source_smiles"]) for i in ids]
    uniq = sorted(set(srcs))
    sid = {s: j for j, s in enumerate(uniq)}
    members: list[list[int]] = [[] for _ in uniq]
    for r, s in enumerate(srcs):
        members[sid[s]].append(r)
    members_arr = [np.array(m) for m in members]

    rng = np.random.default_rng(args.seed)
    record = {"n_instances": len(ids), "n_source_clusters": len(uniq),
              "resamples": args.resamples, "seed": args.seed, "results": []}

    print(f"\nCluster bootstrap: {len(ids)} instances in {len(uniq)} source clusters, "
          f"{args.resamples} resamples (seed {args.seed})\n")
    print(f"{'k':>3}  {'comparison':22s}{'delta':>8}{'p_boot':>10}{'95% CI':>20}")
    print("-" * 65)

    for k in args.k:
        solved = {m: succ_beam[m][:, :k].any(axis=1) for m in args.modes}
        for a, b in combinations(args.modes, 2):
            da = solved[a].astype(np.int8) - solved[b].astype(np.int8)   # per-instance paired diff
            obs = 100 * da.mean()
            # per-cluster sum and size, so a resample is a sum over drawn clusters
            csum = np.array([da[m].sum() for m in members_arr], dtype=np.float64)
            csize = np.array([len(m) for m in members_arr], dtype=np.float64)
            draw = rng.integers(0, len(uniq), size=(args.resamples, len(uniq)))
            boot = 100 * csum[draw].sum(axis=1) / csize[draw].sum(axis=1)
            p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
            p = min(1.0, p)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(f"{k:>3}  {a+' vs '+b:22s}{obs:>+8.2f}{p:>10.4f}   [{lo:+.2f}, {hi:+.2f}]")
            record["results"].append({"k": k, "a": a, "b": b, "delta_points": round(obs, 4),
                                      "p_bootstrap": round(float(p), 5),
                                      "ci95": [round(float(lo), 4), round(float(hi), 4)]})
        print()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
