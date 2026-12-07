#!/usr/bin/env python3
"""How much does the single-conformer protocol move the plausibility verdict?

`plausibility.py` relaxes ONE ETKDG conformer per molecule, so its energy residual is a local
minimum -- an upper bound on the true one, loosest for flexible molecules. This script bounds
the error by re-running the same pipeline at several ETKDG seeds on a subsample, taking the
minimum residual per molecule (the best basin found), and asking two questions:

  1. How far does the residual fall when the molecule gets N tries instead of 1?
  2. Does any molecule's PLAUSIBILITY VERDICT flip from implausible to plausible?

Only (2) can change a reported number. A large shift in (1) with no flips in (2) means the
single-conformer protocol is noisy in a region that does not affect the threshold.

No new conformer code: each seed is an ordinary `gen_conformers.py --seed S` run over the
subsample, relaxed by `aimnet2_features.py` as usual. Point `--seed-dirs` at the feature
directories, one per seed; the first is treated as the production run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plausibility import load_feats, residuals  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-feat-dir", type=Path,
                    default=Path("/data/jarret/molecular_optimization/aimnet2_feats_fixed"))
    ap.add_argument("--seed-dirs", type=Path, nargs="+", required=True,
                    help="Feature dirs, one per ETKDG seed. The FIRST is the production run.")
    ap.add_argument("--percentiles", type=float, nargs="+", default=[95, 99, 99.9])
    ap.add_argument("--out", type=Path, default=Path("docs/artifacts/ensemble_sensitivity.json"))
    args = ap.parse_args()

    ref = load_feats([args.ref_feat_dir])
    acc: dict[int, list] = {}
    for r in ref.values():
        for z_, e_ in zip(r["z"], r["e"]):
            acc.setdefault(int(z_), []).append(float(e_))
    means = {z: float(np.mean(v)) for z, v in acc.items()}
    ref_arr = np.array(list(residuals(ref, means).values()))
    cuts = {p: float(np.percentile(ref_arr, p)) for p in args.percentiles}

    per_seed = []
    for d in args.seed_dirs:
        per_seed.append(residuals(load_feats([d]), means))
        print(f"[seed] {d.name}: {len(per_seed[-1])} molecules")

    common = set(per_seed[0])
    for s in per_seed[1:]:
        common &= set(s)
    common = sorted(common)
    if not common:
        raise SystemExit("no molecules common to every seed directory")

    prod = np.array([per_seed[0][s] for s in common])
    allr = np.vstack([[s[m] for m in common] for s in per_seed])
    best = allr.min(axis=0)
    drop = prod - best                                  # >= 0 by construction

    record = {"n_molecules": len(common), "n_seeds": len(per_seed),
              "cuts": cuts,
              "residual_drop_eV_per_atom": {
                  "mean": float(drop.mean()), "median": float(np.median(drop)),
                  "p90": float(np.percentile(drop, 90)), "max": float(drop.max())},
              "reference_spread": {
                  # cuts[max(cuts)] is the LOOSEST cut requested, not necessarily p99
                  f"p{max(cuts)}_minus_median": float(cuts[max(cuts)] - np.median(ref_arr))},
              "verdict_flips": {}}

    print(f"\nConformer-ensemble sensitivity: {len(common)} molecules x {len(per_seed)} ETKDG seeds")
    print(f"residual drop (1 conformer -> best of {len(per_seed)}), eV/atom:")
    print(f"  mean {drop.mean():+.5f}   median {np.median(drop):+.5f}   "
          f"p90 {np.percentile(drop,90):+.5f}   max {drop.max():+.5f}")
    print(f"\n{'cut':>8}{'flagged (1 conf)':>19}{'flagged (best)':>17}{'FLIPS':>8}{'flip rate':>12}")
    print("-" * 64)
    for p, cut in cuts.items():
        f1 = prod > cut
        fb = best > cut
        flips = int((f1 & ~fb).sum())
        record["verdict_flips"][f"p{p}"] = {
            "flagged_single": int(f1.sum()), "flagged_best": int(fb.sum()),
            "flips_to_plausible": flips,
            "flip_rate_pct": round(100 * flips / max(len(common), 1), 3),
            "flip_rate_among_flagged_pct": round(100 * flips / max(int(f1.sum()), 1), 2)}
        print(f"{'p'+str(p):>8}{int(f1.sum()):>19}{int(fb.sum()):>17}{flips:>8}"
              f"{100*flips/max(len(common),1):>11.3f}%")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1))
    print(f"\nwrote {args.out}")
    print("\nRead: a low flip rate means the single-conformer protocol is safe for the filter.")
    print("A high one means the ensemble is needed, and the reference must be rebuilt the same way.")


if __name__ == "__main__":
    main()
