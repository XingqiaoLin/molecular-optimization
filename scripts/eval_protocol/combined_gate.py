#!/usr/bin/env python3
"""Success Rate under every gate a chemist would actually apply, together.

The published metric counts a candidate as a success if ANY of 20 beams improves every target
property by ANY positive amount, with no similarity constraint and no plausibility check. Three
separate sections of the writeup each remove one of those allowances:

  magnitude      improvements must survive rounding to 2 decimals (GeLLM3O report this variant
                 themselves; a plogP gain of 1e-6 otherwise counts)
  similarity     the prompt asks to keep structural changes minimal, but nothing enforces it --
                 require Morgan/Tanimoto to the source above a floor
  plausibility   the AIMNet2 filter of 4c part 2 (energy residual + embed/converge/clash)

This script applies them one at a time and all at once, so the headline can be quoted against a
single honest number instead of three scattered caveats.

Oracle selection (best-of-20) is left INTACT here on purpose: that is the published protocol, and
the hindsight question is answered separately by sr_ladder.py. Gating and selection are different
criticisms and mixing them makes both harder to read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plausibility import IND_TASKS, load_feats, residuals  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-feat-dir", type=Path,
                    default=Path("/data/jarret/molecular_optimization/aimnet2_feats_fixed"))
    ap.add_argument("--cand-feat-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--root", type=Path, default=Path("/data/jarret/molecular_optimization/ablation"))
    ap.add_argument("--data", type=Path, default=Path("/data/jarret/molecular_optimization/test.jsonl"))
    ap.add_argument("--oracles", type=Path,
                    default=Path("/data/jarret/molecular_optimization/merged_oracles.json"))
    ap.add_argument("--modes", nargs="+", default=["real", "aimnet2", "noimage"])
    ap.add_argument("--percentile", type=float, default=99.0,
                    help="Reference percentile for the plausibility cut")
    ap.add_argument("--decimals", type=int, default=2,
                    help="Improvements must survive rounding to this many decimals")
    ap.add_argument("--tanimoto", type=float, nargs="+", default=[0.4],
                    help="Similarity floors to report; the first is used in the combined gate")
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 1],
                    help="Beam budgets to report; 20 = published protocol, 1 = no oracle")
    ap.add_argument("--setting", default="seen")
    ap.add_argument("--out", type=Path, default=Path("docs/artifacts/combined_gate.json"))
    ap.add_argument("--scripts", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()

    sys.path.insert(0, str(args.scripts))
    from mumo_property_oracles import canonical_smiles, extract_smiles  # noqa: E402
    from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
    from rdkit.Chem import rdFingerprintGenerator  # noqa: E402
    RDLogger.DisableLog("rdApp.*")
    mfp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # ---------- plausibility machinery (same calibration as 4c part 2) ----------
    ref = load_feats([args.ref_feat_dir])
    acc: dict[int, list] = {}
    for r in ref.values():
        for z_, e_ in zip(r["z"], r["e"]):
            acc.setdefault(int(z_), []).append(float(e_))
    means = {z: float(np.mean(v)) for z, v in acc.items()}
    ref_arr = np.array(list(residuals(ref, means).values()))
    cut = float(np.percentile(ref_arr, args.percentile))
    print(f"[ref] {len(ref_arr)} source molecules; p{args.percentile} residual cut = {cut:+.4f} eV/atom")

    cand = load_feats(list(args.cand_feat_dir))
    unsupported: set[str] = set()
    for d in args.cand_feat_dir:
        up = d / "unsupported_elements.json"
        if up.exists():
            unsupported |= {r["smiles"] for r in json.loads(up.read_text())}
    cand.update({k: v for k, v in ref.items() if k not in cand})
    cand_res = residuals(cand, means)
    print(f"[cand] features for {len(cand)} molecules; {len(unsupported)} out-of-set elements")

    def plausible(smi: str) -> bool:
        """Unknown molecules count as plausible -- the gate must never invent failures."""
        if smi in unsupported:
            return False
        r = cand.get(smi)
        if r is None:
            return True
        res = cand_res.get(smi)
        return not (r["status"] != "ok" or not r["converged"] or r["clash"]
                    or (res is not None and res > cut))

    # ---------- scoring ----------
    values = json.loads(args.oracles.read_text())["values"]
    rows = {}
    for line in args.data.open():
        r = json.loads(line)
        if r["task"] in IND_TASKS and r["instr_setting"] == args.setting:
            rows[r["id"]] = r
    ids = sorted(rows)
    print(f"[data] {len(ids)} instances, {args.setting}")

    def improves(row, c, src, decimals=None):
        if not c or c == src or c not in values or src not in values:
            return False
        for obj in row["objectives"]:
            sign = 1 if obj["direction"] == "increase" else -1
            a, b = values[c][obj["property"]], values[src][obj["property"]]
            if decimals is not None:
                a, b = round(a, decimals), round(b, decimals)
            if sign * (a - b) <= 1e-12:
                return False
        return True

    fp_cache: dict[str, object] = {}

    def fp(smi):
        if smi not in fp_cache:
            m = Chem.MolFromSmiles(smi)
            fp_cache[smi] = mfp.GetFingerprint(m) if m is not None else None
        return fp_cache[smi]

    def tanimoto(a, b):
        fa, fb = fp(a), fp(b)
        return None if (fa is None or fb is None) else DataStructs.TanimotoSimilarity(fa, fb)

    gates = ["published", "magnitude", "similarity", "plausibility", "ALL"]
    record = {"setting": args.setting, "n_instances": len(ids), "decimals": args.decimals,
              "tanimoto_floors": args.tanimoto, "percentile": args.percentile,
              "residual_cut": cut, "results": {}}

    hdr = f"{'arm':<10}" + "".join(f"{g:>14}" for g in gates)
    print("\nSuccess Rate under each gate, and all together  "
          f"(n = {len(ids)}, best-of-20 oracle selection retained)")
    print(f"magnitude = improvements survive rounding to {args.decimals} dp; "
          f"similarity = Tanimoto >= {args.tanimoto[0]}; "
          f"plausibility = 4c p{args.percentile}")
    print("-" * len(hdr))
    print(hdr)
    print("-" * len(hdr))

    for mode in args.modes:
        preds = {}
        for sh in sorted((args.root / mode).glob("predictions_*.jsonl")):
            for line in sh.open():
                it = json.loads(line)
                preds.setdefault(it["id"], []).append((it["beam"], it["prediction"]))

        solved = {(g, k): np.zeros(len(ids), dtype=bool) for g in gates for k in args.ks}
        sim_only = {t: np.zeros(len(ids), dtype=bool) for t in args.tanimoto}
        tani_win: list[float] = []
        for k, i in enumerate(ids):
            src = canonical_smiles(rows[i]["source_smiles"])
            for rank, txt in sorted(preds.get(i, []), key=lambda x: x[0]):
                # predictions are raw generations ("<SMILES>...</SMILES>"); extract before
                # canonicalizing, exactly as plausibility.py and sr_ladder.py do
                raw = extract_smiles(txt)
                m = Chem.MolFromSmiles(raw) if raw else None
                c = Chem.MolToSmiles(m) if m is not None else None
                if not c:
                    continue
                ok_raw = improves(rows[i], c, src)
                if not ok_raw:
                    continue
                ok_mag = improves(rows[i], c, src, decimals=args.decimals)
                sim = tanimoto(c, src)
                ok_plaus = plausible(c)
                tani_win.append(sim if sim is not None else np.nan)

                ok_sim = sim is not None and sim >= args.tanimoto[0]
                for kk in args.ks:
                    if rank >= kk:            # beams are returned best-first
                        continue
                    solved[("published", kk)][k] = True
                    if ok_mag:
                        solved[("magnitude", kk)][k] = True
                    if ok_sim:
                        solved[("similarity", kk)][k] = True
                    if ok_plaus:
                        solved[("plausibility", kk)][k] = True
                    if ok_mag and ok_plaus and ok_sim:
                        solved[("ALL", kk)][k] = True
                for t in args.tanimoto:
                    if sim is not None and sim >= t:
                        sim_only[t][k] = True

        srs = {g: round(100 * solved[(g, args.ks[0])].mean(), 2) for g in gates}
        srs_by_k = {k: {g: round(100 * solved[(g, k)].mean(), 2) for g in gates}
                    for k in args.ks}
        tw = np.array(tani_win, dtype=float)
        record["results"][mode] = {
            "SR": srs,
            "SR_by_k": {str(k): v for k, v in srs_by_k.items()},
            "delta_vs_published": {g: round(srs[g] - srs["published"], 2) for g in gates},
            "SR_by_tanimoto_floor": {str(t): round(100 * sim_only[t].mean(), 2)
                                     for t in args.tanimoto},
            "tanimoto_winning_candidates": {
                "mean": round(float(np.nanmean(tw)), 4),
                "median": round(float(np.nanmedian(tw)), 4),
                "frac_below_floor": round(float(np.nanmean(tw < args.tanimoto[0])), 4),
            },
            "n_winning_candidates": int(len(tw)),
        }
        print(f"{mode:<10}" + "".join(f"{srs[g]:>14.2f}" for g in gates))

    print("-" * len(hdr))
    for mode in args.modes:
        r = record["results"][mode]
        t = r["tanimoto_winning_candidates"]
        print(f"{mode:<10} winning candidates {r['n_winning_candidates']:>7}  "
              f"Tanimoto to source: mean {t['mean']:.3f} median {t['median']:.3f}  "
              f"below floor {100*t['frac_below_floor']:.1f}%")
    if len(args.ks) > 1:
        print(f"\nSame gates at each beam budget  (k = 1 drops oracle selection entirely)")
        print(f"{'arm':<10}{'k':>4}" + "".join(f"{g:>14}" for g in gates))
        for mode in args.modes:
            for k in args.ks:
                r = record["results"][mode]["SR_by_k"][str(k)]
                print(f"{mode:<10}{k:>4}" + "".join(f"{r[g]:>14.2f}" for g in gates))

    if len(args.tanimoto) > 1:
        print(f"\n{'arm':<10}" + "".join(f"{'T>='+str(t):>10}" for t in args.tanimoto))
        for mode in args.modes:
            r = record["results"][mode]["SR_by_tanimoto_floor"]
            print(f"{mode:<10}" + "".join(f"{r[str(t)]:>10.2f}" for t in args.tanimoto))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1))
    print(f"\nwrote {args.out}")
    print("\nRead: 'published' must reproduce the headline (88.18 / 87.62 / 87.26) -- it is the "
          "correctness check.\n'ALL' is the number to quote beside it.")


if __name__ == "__main__":
    main()
