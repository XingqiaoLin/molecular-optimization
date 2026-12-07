#!/usr/bin/env python3
"""Chemical plausibility filter for generated candidates, calibrated against real molecules.

MuMOInstruct's Success Rate applies no plausibility gate: a candidate counts as solved if the
six oracle functions score it higher, and all six are 2D graph functions. Nothing checks that
the molecule is physically sensible, and `plogp` in particular is gameable. This script asks
how much of the reported SR is made of molecules that survive a physical check.

THE SIGNAL. AIMNet2 gives a per-atom energy decomposition on the relaxed geometry. Summing the
per-element corpus means over a molecule's heavy atoms predicts its energy from composition
alone; the leftover is the ELEMENT-NORMALIZED RESIDUAL,

    residual = sum_heavy ( atomic_energy[i] - element_mean[Z_i] )   / n_heavy   [eV/atom]

which is comparable across molecules of different composition. Hydrogens are excluded on both
sides, exactly as in `../aimnet2/make_aimnet2_dataset.py`, so H count cannot leak in.

THE CALIBRATION. A threshold picked by hand would make the headline number arbitrary. Instead
the reference distribution is the 184,479 real source molecules, already computed for §4.3:
a candidate is implausible if its residual exceeds the reference's p-th percentile. Results are
reported at several p so the reader can see the sensitivity rather than trust one cut.

Three further flags need no threshold at all: conformer embedding failure, relaxation
non-convergence, and an interatomic clash in the relaxed geometry.

CAVEAT, measured not assumed (2026-12-06). One conformer per molecule gives a LOCAL minimum, so
the residual is an upper bound that is loosest for flexible molecules. That would matter if
candidates were floppier than the reference -- they are not (mean rotatable bonds 6.30 vs 6.69),
and successful candidates on plogp tasks are the least flexible group of all (5.77, mean change
vs source -0.46, corr with plogp gain -0.005). So the bias runs AGAINST flagging the molecules
we care about, making any result here conservative. `ensemble_sensitivity.py` bounds what is
left.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

IND_TASKS = ["bbbp+drd2+plogp", "bbbp+drd2+qed", "bbbp+plogp+qed",
             "drd2+plogp+qed", "bbbp+drd2+plogp+qed"]
CLASH_ANGSTROM = 0.8


def load_feats(dirs: list[Path]) -> dict:
    """smiles -> dict(residual_raw_sum, n_heavy, converged, clash, status)."""
    out = {}
    for d in dirs:
        shards = sorted(d.glob("feat_*.npz"))
        if not shards:
            print(f"[warn] no feat_*.npz in {d}", file=sys.stderr)
        for shard in shards:
            z = np.load(shard, allow_pickle=True)
            smiles, natoms, offset = z["smiles"], z["natoms"], z["offset"]
            nums, ae = z["numbers"], z["atomic_energy"]
            conv = z["relax_converged"] if "relax_converged" in z.files else np.ones(len(smiles), bool)
            coords = z["relaxed_coords"] if "relaxed_coords" in z.files else None
            status = z["status"]
            for i, smi in enumerate(smiles):
                lo, hi = int(offset[i]), int(offset[i + 1])
                zi, ei = nums[lo:hi], ae[lo:hi]
                heavy = zi > 1
                if not heavy.any() or not np.isfinite(ei[heavy]).all():
                    continue
                clash = False
                if coords is not None:
                    c = coords[lo:hi][heavy]
                    if len(c) > 1:
                        d2 = ((c[:, None, :] - c[None, :, :]) ** 2).sum(-1)
                        np.fill_diagonal(d2, np.inf)
                        clash = bool(d2.min() < CLASH_ANGSTROM ** 2)
                out[str(smi)] = {"z": zi[heavy].astype(np.int16),
                                 "e": ei[heavy].astype(np.float64),
                                 "n_heavy": int(heavy.sum()),
                                 "converged": bool(conv[i]),
                                 "clash": clash,
                                 "status": str(status[i])}
    return out


def residuals(store: dict, means: dict[int, float]) -> dict[str, float]:
    out = {}
    for smi, r in store.items():
        mu = np.array([means.get(int(z), np.nan) for z in r["z"]])
        if not np.isfinite(mu).all():
            continue                      # element absent from the reference corpus
        out[smi] = float((r["e"] - mu).sum() / r["n_heavy"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-feat-dir", type=Path,
                    default=Path("/data/jarret/molecular_optimization/aimnet2_feats_fixed"))
    ap.add_argument("--cand-feat-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--root", type=Path, default=Path("/data/jarret/molecular_optimization/ablation"))
    ap.add_argument("--data", type=Path, default=Path("/data/jarret/molecular_optimization/test.jsonl"))
    ap.add_argument("--oracles", type=Path,
                    default=Path("/data/jarret/molecular_optimization/merged_oracles.json"))
    ap.add_argument("--modes", nargs="+", default=["real"])
    ap.add_argument("--percentiles", type=float, nargs="+", default=[95, 99, 99.9])
    ap.add_argument("--setting", default="seen")
    ap.add_argument("--out", type=Path, default=Path("docs/artifacts/plausibility.json"))
    ap.add_argument("--scripts", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()

    sys.path.insert(0, str(args.scripts))
    from mumo_property_oracles import canonical_smiles, extract_smiles  # noqa: E402
    from rdkit import Chem, RDLogger  # noqa: E402
    RDLogger.DisableLog("rdApp.*")

    # ---------- reference ----------
    print(f"[ref] loading {args.ref_feat_dir}")
    ref = load_feats([args.ref_feat_dir])
    means: dict[int, float] = {}
    acc: dict[int, list] = {}
    for r in ref.values():
        for z_, e_ in zip(r["z"], r["e"]):
            acc.setdefault(int(z_), []).append(float(e_))
    means = {z: float(np.mean(v)) for z, v in acc.items()}
    ref_res = residuals(ref, means)
    ref_arr = np.array(list(ref_res.values()))
    cuts = {p: float(np.percentile(ref_arr, p)) for p in args.percentiles}
    print(f"[ref] {len(ref_res)} molecules; residual eV/atom "
          f"median={np.median(ref_arr):+.4f} " + " ".join(f"p{p}={cuts[p]:+.4f}" for p in args.percentiles))

    # ---------- candidates ----------
    cand = load_feats(list(args.cand_feat_dir))
    # Molecules aimnet2_features.py refused: they contain elements outside AIMNet2's trained
    # set. They have no features, but "cannot be described by the potential" is a verdict of
    # implausible, not an absence of evidence -- without this they would fall through as
    # no_features and silently pass the filter.
    unsupported: dict[str, list[int]] = {}
    for d in args.cand_feat_dir:
        up = d / "unsupported_elements.json"
        if up.exists():
            for r in json.loads(up.read_text()):
                unsupported[r["smiles"]] = r["elements"]
    if unsupported:
        print(f"[plausibility] {len(unsupported)} candidates carry out-of-set elements "
              f"and are flagged unsupported_element")
    cand.update({k: v for k, v in ref.items() if k not in cand})   # reuse source features
    cand_res = residuals(cand, means)
    print(f"[cand] features for {len(cand)} molecules, residual computable for {len(cand_res)}")

    # ---------- scoring ----------
    values = json.loads(args.oracles.read_text())["values"]
    rows = {}
    for line in args.data.open():
        r = json.loads(line)
        if r["task"] in IND_TASKS and r["instr_setting"] == args.setting:
            rows[r["id"]] = r
    ids = sorted(rows)

    def improves(row, c, src):
        if not c or c == src or c not in values or src not in values:
            return False
        for obj in row["objectives"]:
            sign = 1 if obj["direction"] == "increase" else -1
            if sign * (values[c][obj["property"]] - values[src][obj["property"]]) <= 1e-12:
                return False
        return True

    def verdict(smi, cut):
        """None = no features (not judged); else dict of flags."""
        if smi in unsupported:
            return {"embed": False, "unconverged": False, "clash": False,
                    "high_residual": False, "no_residual": True,
                    "unsupported_element": True}
        r = cand.get(smi)
        if r is None:
            return None
        res = cand_res.get(smi)
        return {"unsupported_element": False,
                "embed": r["status"] != "ok",
                "unconverged": not r["converged"],
                "clash": r["clash"],
                "high_residual": (res is not None and res > cut),
                "no_residual": res is None}

    record = {"setting": args.setting, "n_instances": len(ids), "modes": args.modes,
              "reference": {"n": len(ref_res), "median": float(np.median(ref_arr)),
                            "cuts": cuts},
              "results": {}}

    for mode in args.modes:
        preds = {}
        for sh in sorted((args.root / mode).glob("predictions_*.jsonl")):
            for line in sh.open():
                it = json.loads(line)
                preds.setdefault(it["id"], []).append((it["beam"], it["prediction"]))

        # canonical candidate + success, once per (id, beam)
        per_id = {}
        for i in ids:
            src = canonical_smiles(rows[i]["source_smiles"])
            lst = []
            for b, txt in sorted(preds.get(i, []), key=lambda x: x[0]):
                raw = extract_smiles(txt)
                m = Chem.MolFromSmiles(raw) if raw else None
                smi = Chem.MolToSmiles(m) if m is not None else None
                lst.append((smi, improves(rows[i], smi, src) if smi else False))
            per_id[i] = lst

        res_mode = {}
        base_solved = {i: any(ok for _, ok in per_id[i]) for i in ids}
        sr_base = 100 * sum(base_solved.values()) / len(ids)

        # coverage: how many candidates could be judged at all
        judged = sum(1 for i in ids for s, _ in per_id[i] if s and verdict(s, 0) is not None)
        total = sum(1 for i in ids for s, _ in per_id[i] if s)
        res_mode["candidate_coverage"] = round(100 * judged / max(total, 1), 2)
        res_mode["SR_unfiltered"] = round(sr_base, 2)

        for p, cut in cuts.items():
            flagged = {}
            kept_solved = {}
            lost_ids = []
            for i in ids:
                ok_any = False
                for smi, ok in per_id[i]:
                    if not ok:
                        continue
                    v = verdict(smi, cut)
                    bad = v is not None and (v["embed"] or v["unconverged"] or v["clash"]
                                             or v["high_residual"]
                                             or v["unsupported_element"])
                    if not bad:
                        ok_any = True
                kept_solved[i] = ok_any
                if base_solved[i] and not ok_any:
                    lost_ids.append(i)
            # per-flag incidence over all winning candidates
            counts = {k: 0 for k in ["embed", "unconverged", "clash", "high_residual",
                                     "unsupported_element", "no_features"]}
            nwin = 0
            for i in ids:
                for smi, ok in per_id[i]:
                    if not ok:
                        continue
                    nwin += 1
                    v = verdict(smi, cut)
                    if v is None:
                        counts["no_features"] += 1
                        continue
                    for k in ["embed", "unconverged", "clash", "high_residual",
                              "unsupported_element"]:
                        counts[k] += int(v[k])
            sr_f = 100 * sum(kept_solved.values()) / len(ids)
            flagged = {"SR_filtered": round(sr_f, 2),
                       "delta": round(sr_f - sr_base, 2),
                       "instances_lost": len(lost_ids),
                       "winning_candidates": nwin,
                       "flag_counts": counts,
                       "flag_pct": {k: round(100 * v / max(nwin, 1), 2) for k, v in counts.items()}}
            res_mode[f"p{p}"] = flagged
        record["results"][mode] = res_mode

    # ---------- print ----------
    print(f"\nPlausibility-filtered Success Rate  (IND/{args.setting}, n = {len(ids)})")
    print(f"reference = {len(ref_res)} real source molecules; a candidate is implausible if its")
    print("element-normalized residual exceeds the reference percentile, or it failed to embed,")
    print("failed to converge, or has an atomic clash.\n")
    hdr = f"{'arm':8s}{'cut':>8}{'SR_unfilt':>11}{'SR_filt':>10}{'delta':>8}{'lost':>7}   flagged winners (%)"
    print(hdr); print("-" * (len(hdr) + 10))
    for mode in args.modes:
        rm = record["results"][mode]
        for p in args.percentiles:
            f = rm[f"p{p}"]
            fp = f["flag_pct"]
            print(f"{mode:8s}{'p'+str(p):>8}{rm['SR_unfiltered']:>11.2f}{f['SR_filtered']:>10.2f}"
                  f"{f['delta']:>+8.2f}{f['instances_lost']:>7}   "
                  f"resid {fp['high_residual']:.1f} | embed {fp['embed']:.1f} | "
                  f"unconv {fp['unconverged']:.1f} | clash {fp['clash']:.1f} | "
                  f"unsupp {fp['unsupported_element']:.1f} | "
                  f"nofeat {fp['no_features']:.1f}")
        print(f"{'':8s}candidate feature coverage: {rm['candidate_coverage']:.1f}%")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
