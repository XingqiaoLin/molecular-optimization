#!/usr/bin/env python3
"""Can anything other than an oracle pick the right beam?

§4.6 found a 44-point gap between generating a working molecule (SR@20 = 88.18) and identifying
it (SR@1 = 44.03), with beam rank worth only +3.9 over a random beam. This asks whether a
chemistry prior closes any of it.

Rankers, each selecting ONE candidate per instance:

  random        expected success of a uniformly drawn beam -- the floor
  likelihood    the model's own beam order (= SR@1); length-normalised log-prob
  valid_first   beam order, but skip candidates that do not parse or do not embed.
                NOT physics -- hygiene. Reported separately so it cannot be mistaken for one.
  residual      lowest element-normalized AIMNet2 energy residual (unrankable last)
  strain        lowest strain energy, E_initial - E_relaxed (unrankable last)
  tanimoto      highest Morgan/Tanimoto to the source molecule
  oracle        the published best-of-20 -- the ceiling

The physics effect is `residual` MINUS `valid_first`, not `residual` minus `likelihood`: the
residual rankers inherit validity filtering for free, and attributing that to physics would
overstate it.

ORACLE LEAKAGE -- the constraint that makes this honest. Rankers may use only AIMNet2-derived
quantities, validity/embeddability, and similarity to the source. They may NOT use RDKit QED or
SA score: QED is a target property in four of the five tasks and SA is a term inside penalized
logP, so ranking by either is ranking by a partial oracle and would manufacture a win.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plausibility import IND_TASKS, load_feats, residuals  # noqa: E402

RANKERS = ["random", "likelihood", "valid_first", "residual", "strain", "tanimoto", "oracle"]


def load_strain(dirs: list[Path]) -> dict[str, float]:
    """smiles -> strain energy (eV). Not exposed by plausibility.load_feats."""
    out: dict[str, float] = {}
    for d in dirs:
        for shard in sorted(d.glob("feat_*.npz")):
            z = np.load(shard, allow_pickle=True)
            if "strain_energy" not in z.files:
                continue
            for smi, s in zip(z["smiles"], z["strain_energy"]):
                if np.isfinite(s):
                    out[str(smi)] = float(s)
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
    ap.add_argument("--modes", nargs="+", default=["real", "aimnet2", "noimage"])
    ap.add_argument("--setting", default="seen")
    ap.add_argument("--limit", type=int, default=0, help="Only the first N instances (testing)")
    ap.add_argument("--out", type=Path, default=Path("docs/artifacts/rerank.json"))
    ap.add_argument("--scripts", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()

    sys.path.insert(0, str(args.scripts))
    from mumo_property_oracles import canonical_smiles, extract_smiles  # noqa: E402
    from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
    from rdkit.Chem import rdFingerprintGenerator  # noqa: E402
    RDLogger.DisableLog("rdApp.*")
    mfp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # ---------- descriptors ----------
    ref = load_feats([args.ref_feat_dir])
    acc: dict[int, list] = {}
    for r in ref.values():
        for z_, e_ in zip(r["z"], r["e"]):
            acc.setdefault(int(z_), []).append(float(e_))
    means = {z: float(np.mean(v)) for z, v in acc.items()}

    cand = load_feats(list(args.cand_feat_dir))
    cand.update({k: v for k, v in ref.items() if k not in cand})
    res = residuals(cand, means)
    strain = load_strain(list(args.cand_feat_dir) + [args.ref_feat_dir])
    print(f"[feat] {len(cand)} molecules, residual {len(res)}, strain {len(strain)}")

    def embeddable(smi: str) -> bool:
        r = cand.get(smi)
        return r is not None and r["status"] == "ok"

    # ---------- data ----------
    values = json.loads(args.oracles.read_text())["values"]
    rows = {}
    for line in args.data.open():
        r = json.loads(line)
        if r["task"] in IND_TASKS and r["instr_setting"] == args.setting:
            rows[r["id"]] = r
    ids = sorted(rows)
    if args.limit:
        ids = ids[:args.limit]
    print(f"[data] {len(ids)} instances, {args.setting}")

    def improves(row, c, src):
        if not c or c == src or c not in values or src not in values:
            return False
        for obj in row["objectives"]:
            sign = 1 if obj["direction"] == "increase" else -1
            if sign * (values[c][obj["property"]] - values[src][obj["property"]]) <= 1e-12:
                return False
        return True

    fp_cache: dict[str, object] = {}

    def tanimoto(a, b):
        for s in (a, b):
            if s not in fp_cache:
                m = Chem.MolFromSmiles(s)
                fp_cache[s] = mfp.GetFingerprint(m) if m is not None else None
        fa, fb = fp_cache[a], fp_cache[b]
        return None if (fa is None or fb is None) else DataStructs.TanimotoSimilarity(fa, fb)

    record = {"setting": args.setting, "n_instances": len(ids), "modes": args.modes,
              "rankers": RANKERS, "results": {}}
    INF = float("inf")

    for mode in args.modes:
        preds = {}
        for sh in sorted((args.root / mode).glob("predictions_*.jsonl")):
            for line in sh.open():
                it = json.loads(line)
                preds.setdefault(it["id"], []).append((it["beam"], it["prediction"]))

        hit = {r: 0 for r in RANKERS}
        # per task, to test WHY a ranker works: plogP contains an SA-score term, so a strain-like
        # descriptor has a mechanical path to it that BBBP/DRD2/QED do not provide.
        hit_task: dict[str, dict] = {}
        n_task: dict[str, int] = {}
        rand_num = 0.0
        sep_ok: list[tuple] = []      # (residual, strain, tanimoto) for successes
        sep_no: list[tuple] = []      # ... and for failures
        n_beams_tot = 0

        for i in ids:
            task = rows[i]["task"]
            hit_task.setdefault(task, {r: 0 for r in RANKERS})
            n_task[task] = n_task.get(task, 0) + 1
            src = canonical_smiles(rows[i]["source_smiles"])
            cands = []                 # (rank, smi|None, ok, residual, strain, tani)
            for rank, txt in sorted(preds.get(i, []), key=lambda x: x[0]):
                raw = extract_smiles(txt)
                m = Chem.MolFromSmiles(raw) if raw else None
                smi = Chem.MolToSmiles(m) if m is not None else None
                ok = improves(rows[i], smi, src) if smi else False
                if smi is None or not embeddable(smi):
                    cands.append((rank, smi, ok, INF, INF, -INF))
                    continue
                rr = res.get(smi, INF)
                ss = strain.get(smi, INF)
                tt = tanimoto(smi, src)
                tt = -INF if tt is None else tt
                cands.append((rank, smi, ok, rr, ss, tt))
                (sep_ok if ok else sep_no).append((rr, ss, tt))
            if not cands:
                continue
            n_beams_tot += len(cands)
            rand_num += sum(c[2] for c in cands) / len(cands)

            usable = [c for c in cands if c[1] is not None and embeddable(c[1])]
            def pick(key, pool=None):
                p = pool if pool is not None else cands
                return min(p, key=key) if p else None

            sel = {
                "likelihood":  pick(lambda c: c[0]),
                "valid_first": pick(lambda c: c[0], usable) or pick(lambda c: c[0]),
                "residual":    pick(lambda c: (c[3], c[0])),
                "strain":      pick(lambda c: (c[4], c[0])),
                "tanimoto":    pick(lambda c: (-c[5], c[0])),
            }
            for r, c in sel.items():
                if c is not None and c[2]:
                    hit[r] += 1
                    hit_task[task][r] += 1
            if any(c[2] for c in cands):
                hit["oracle"] += 1
                hit_task[task]["oracle"] += 1

        n = len(ids)
        srs = {r: round(100 * hit[r] / n, 2) for r in RANKERS if r != "random"}
        srs["random"] = round(100 * rand_num / n, 2)

        def summ(a, j):
            v = np.array([x[j] for x in a], dtype=float)
            v = v[np.isfinite(v)]
            return (round(float(v.mean()), 4), round(float(np.median(v)), 4), len(v))

        record["results"][mode] = {
            "SR": {r: srs[r] for r in RANKERS},
            "gain_over_likelihood": {r: round(srs[r] - srs["likelihood"], 2) for r in RANKERS},
            "physics_effect": round(srs["residual"] - srs["valid_first"], 2),
            "separation": {
                name: {"success": summ(sep_ok, j), "failure": summ(sep_no, j)}
                # sep_* hold (residual, strain, tanimoto) triples, not `cands` rows
                for j, name in ((0, "residual"), (1, "strain"), (2, "tanimoto"))},
            "per_task": {tk: {r: round(100 * hit_task[tk][r] / n_task[tk], 2)
                              for r in RANKERS if r != "random"}
                         for tk in sorted(hit_task)},
            "n_successful_candidates": len(sep_ok),
            "n_failed_candidates": len(sep_no),
        }

    hdr = f"{'arm':<10}" + "".join(f"{r:>13}" for r in RANKERS)
    print(f"\nSR@1 by reranker  (n = {len(ids)}; 'oracle' is the best-of-20 ceiling)")
    print("-" * len(hdr)); print(hdr); print("-" * len(hdr))
    for mode in args.modes:
        s = record["results"][mode]["SR"]
        print(f"{mode:<10}" + "".join(f"{s[r]:>13.2f}" for r in RANKERS))
    print("-" * len(hdr))
    for mode in args.modes:
        print(f"{mode:<10} physics effect (residual - valid_first) = "
              f"{record['results'][mode]['physics_effect']:+.2f} pts")

    print("\nDo the descriptors separate successes from failures at all?")
    print(f"{'arm':<10}{'descriptor':>12}{'success mean':>15}{'failure mean':>15}")
    for mode in args.modes:
        for d in ("residual", "strain", "tanimoto"):
            sp = record["results"][mode]["separation"][d]
            print(f"{mode:<10}{d:>12}{sp['success'][0]:>15.4f}{sp['failure'][0]:>15.4f}")

    print("\nPer task -- does the gain track plogP? (plogP = logP - SA - ring penalty, so a "
          "strain-like\ndescriptor can reach it; BBBP / DRD2 / QED offer no such path.)")
    cols = [r for r in RANKERS if r != "random"]
    for mode in args.modes:
        pt = record["results"][mode]["per_task"]
        if not pt:
            continue
        print(f"\n  {mode}")
        print(f"    {'task':<22}" + "".join(f"{c:>13}" for c in cols)
              + f"{'resid-lik':>12}{'plogP?':>8}")
        for tk, v in pt.items():
            d = v["residual"] - v["likelihood"]
            print(f"    {tk:<22}" + "".join(f"{v[c]:>13.2f}" for c in cols)
                  + f"{d:>+12.2f}{('yes' if 'plogp' in tk else 'no'):>8}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1))
    print(f"\nwrote {args.out}")
    print("\nRead: 'likelihood' must reproduce SR@1 (44.03 / 45.71 / 42.39) and 'oracle' must "
          "reproduce SR@20 (88.18 / 87.62 / 87.26). Both are correctness checks.")


if __name__ == "__main__":
    main()
