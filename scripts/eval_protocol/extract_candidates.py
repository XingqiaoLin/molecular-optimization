#!/usr/bin/env python3
"""Collect unique generated candidates into a SMILES file for the AIMNet2 pipeline.

Feeds `../aimnet2/gen_conformers.py` -> `../aimnet2/aimnet2_features.py`, whose output
`plausibility.py` then scores. Candidates already present in the source feature store are
skipped by default: their features exist and recomputing them would both waste GPU and risk
a second set of values for the same molecule.

Also writes a seeded random subsample for `ensemble_sensitivity.py`, which re-runs conformer
generation at several seeds to measure how much the single-conformer protocol moves the answer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/data/jarret/molecular_optimization/ablation"))
    ap.add_argument("--modes", nargs="+", default=["real"])
    ap.add_argument("--out", type=Path, required=True, help="SMILES file, one per line")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="JSON side-car: counts and the arms covered. Default: <out>.manifest.json")
    ap.add_argument("--ref-feat-dir", type=Path, nargs="+",
                    default=[Path("/data/jarret/molecular_optimization/aimnet2_feats_fixed")],
                    help="Source features; candidates already here are skipped")
    ap.add_argument("--no-skip-known", action="store_true",
                    help="Emit every candidate even if the source store already has it")
    ap.add_argument("--subsample", type=int, default=2000,
                    help="Rows for the conformer-ensemble sensitivity check (0 disables)")
    ap.add_argument("--subsample-out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scripts", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()

    sys.path.insert(0, str(args.scripts))
    from mumo_property_oracles import extract_smiles  # noqa: E402
    from rdkit import Chem, RDLogger  # noqa: E402
    RDLogger.DisableLog("rdApp.*")
    import numpy as np  # noqa: E402

    known: set[str] = set()
    if not args.no_skip_known:
        for d in args.ref_feat_dir:
            for shard in sorted(d.glob("feat_*.npz")):
                z = np.load(shard, allow_pickle=True)
                known.update(str(s) for s in z["smiles"])
        print(f"[ref] {len(known)} molecules already have features in "
              + ", ".join(str(d) for d in args.ref_feat_dir))

    seen: set[str] = set()
    n_rows = unparse = 0
    for mode in args.modes:
        shards = sorted((args.root / mode).glob("predictions_*.jsonl"))
        if not shards:
            raise SystemExit(f"no prediction shards in {args.root / mode}")
        for shard in shards:
            for line in shard.open():
                n_rows += 1
                raw = extract_smiles(json.loads(line)["prediction"])
                mol = Chem.MolFromSmiles(raw) if raw else None
                if mol is None:
                    unparse += 1
                    continue
                seen.add(Chem.MolToSmiles(mol))

    todo = sorted(seen - known) if not args.no_skip_known else sorted(seen)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(todo) + "\n")

    sub_path = args.subsample_out or args.out.with_name(args.out.stem + "_subsample.smi")
    n_sub = 0
    if args.subsample and todo:
        rng = np.random.default_rng(args.seed)
        pick = rng.choice(len(todo), size=min(args.subsample, len(todo)), replace=False)
        sub = [todo[int(i)] for i in sorted(pick)]
        sub_path.write_text("\n".join(sub) + "\n")
        n_sub = len(sub)

    manifest = {"modes": args.modes, "prediction_rows": n_rows, "unparseable": unparse,
                "unique_valid": len(seen), "already_known": len(seen & known),
                "to_compute": len(todo), "subsample": n_sub, "seed": args.seed,
                "out": str(args.out), "subsample_out": str(sub_path) if n_sub else None}
    (args.manifest or args.out.with_suffix(".manifest.json")).write_text(json.dumps(manifest, indent=1))

    print(f"[candidates] {n_rows} rows -> {len(seen)} unique valid "
          f"({100*unparse/max(n_rows,1):.1f}% unparseable)")
    print(f"[candidates] {len(seen & known)} already have features, {len(todo)} to compute")
    print(f"[candidates] wrote {args.out}")
    if n_sub:
        print(f"[candidates] wrote {sub_path} ({n_sub} molecules for the ensemble check)")


if __name__ == "__main__":
    main()
