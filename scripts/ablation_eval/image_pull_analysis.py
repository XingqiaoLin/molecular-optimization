#!/usr/bin/env python3
"""Does a MISMATCHED depiction pull the generated molecule toward the partner molecule?

The modality ablation (scripts/mcnemar_ablation.py) shows real ~= blank: the correct image adds
nothing measurable on top of SMILES. That is consistent with two different mechanisms, and the
distinction matters for what we are allowed to claim:

  W1  informative but redundant -- the model really does read structure off the depiction,
      SMILES simply gets there first.
  W2  not read as structure at all -- the mismatch penalty is generic distraction from
      conflicting tokens, with no specific wrong molecule being extracted.

This script separates them. If W1 holds, a wrong depiction should bias generation toward THAT
wrong molecule. The control is the same partner assignment measured on the REAL run, where the
partner image was never shown -- i.e. the chance-similarity null, on identical molecules and an
identical pairing, so the only difference is whether the model saw the partner's picture.

Metric: Morgan(r=2, 2048) Tanimoto between the top-beam prediction and the partner's source
molecule, paired per molecule across the two runs, tested with a one-sided Wilcoxon signed-rank.
Reported with and without the exact-partner emissions, so the effect cannot be an artifact of a
few literal transcriptions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics as st
import sys

IND_TASKS = {"bbbp+drd2+plogp", "bbbp+drd2+qed", "bbbp+plogp+qed",
             "drd2+plogp+qed", "bbbp+drd2+plogp+qed"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/data/jarret/molecular_optimization/ablation"))
    ap.add_argument("--data", type=Path, default=Path("/data/jarret/molecular_optimization/test.jsonl"))
    ap.add_argument("--setting", default="seen")
    ap.add_argument("--mismatch-seed", type=int, default=0,
                    help="MUST match infer_beam20.py --mismatch-seed used for the run")
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--fp-size", type=int, default=2048)
    ap.add_argument("--out", type=Path, default=Path("docs/artifacts/image_pull.json"))
    ap.add_argument("--scripts", type=Path, default=Path(__file__).resolve().parent.parent,
                    help="Where to import the shared oracle helpers from (the scripts/ dir)")
    args = ap.parse_args()

    sys.path.insert(0, str(args.scripts))
    from mumo_property_oracles import canonical_smiles, extract_smiles  # noqa: E402
    from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
    from rdkit.Chem import rdFingerprintGenerator  # noqa: E402
    from scipy import stats  # noqa: E402
    RDLogger.DisableLog("rdApp.*")

    rows = {}
    for line in args.data.open():
        r = json.loads(line)
        if r["task"] in IND_TASKS and r["instr_setting"] == args.setting:
            rows[r["id"]] = r

    # Replicate infer_beam20.py's derangement exactly: seeded shuffle of the sorted ids,
    # each id pointing at the next in the cycle.
    order = sorted(rows)
    random.Random(args.mismatch_seed).shuffle(order)
    partner = {order[k]: order[(k + 1) % len(order)] for k in range(len(order))}
    assert all(partner[i] != i for i in order), "derangement has a fixed point"

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=args.radius, fpSize=args.fp_size)

    def fp(smi: str | None):
        mol = Chem.MolFromSmiles(smi) if smi else None
        return gen.GetFingerprint(mol) if mol else None

    fp_src = {i: fp(rows[i]["source_smiles"]) for i in rows}

    def load(mode: str) -> dict[str, list[str]]:
        acc: dict[str, list[tuple[int, str]]] = {}
        for shard in sorted((args.root / mode).glob("predictions_*.jsonl")):
            for line in shard.open():
                it = json.loads(line)
                acc.setdefault(it["id"], []).append((it["beam"], it["prediction"]))
        return {i: [t for _, t in sorted(v)] for i, v in acc.items()}

    preds = {m: load(m) for m in ("real", "mismatch")}

    to_partner: dict[str, list[float]] = {"real": [], "mismatch": []}
    to_source: dict[str, list[float]] = {"real": [], "mismatch": []}
    is_exact: list[bool] = []
    for i in order:
        f_src, f_prt = fp_src[i], fp_src[partner[i]]
        if f_src is None or f_prt is None:
            continue
        got = {}
        for mode in ("real", "mismatch"):
            cand = canonical_smiles(extract_smiles(preds[mode][i][0]) or "")
            f = fp(cand) if cand else None
            if f is None:
                break
            got[mode] = (DataStructs.TanimotoSimilarity(f, f_prt),
                         DataStructs.TanimotoSimilarity(f, f_src),
                         cand == canonical_smiles(rows[partner[i]]["source_smiles"]))
        if len(got) != 2:          # unparseable in at least one run -> cannot pair
            continue
        for mode in ("real", "mismatch"):
            to_partner[mode].append(got[mode][0])
            to_source[mode].append(got[mode][1])
        is_exact.append(got["mismatch"][2])

    a, b = to_partner["real"], to_partner["mismatch"]
    n = len(a)
    keep = [j for j, ex in enumerate(is_exact) if not ex]
    a2, b2 = [a[j] for j in keep], [b[j] for j in keep]

    rec = {
        "n_paired": n,
        "mismatch_seed": args.mismatch_seed,
        "fingerprint": f"Morgan r={args.radius} nBits={args.fp_size}",
        "tanimoto_to_partner": {"real": st.mean(a), "mismatch": st.mean(b),
                                "mean_diff": st.mean([y - x for x, y in zip(a, b)])},
        "tanimoto_to_true_source": {"real": st.mean(to_source["real"]),
                                    "mismatch": st.mean(to_source["mismatch"])},
        "exact_partner_emissions": {"real": 0, "mismatch": sum(is_exact)},
        "frac_moved_closer_to_partner": sum(1 for x, y in zip(a, b) if y > x) / n,
        "wilcoxon_p_mismatch_gt_real": float(stats.wilcoxon(b, a, alternative="greater").pvalue),
        "ttest_rel_p": float(stats.ttest_rel(b, a, alternative="greater").pvalue),
        "excluding_exact_emissions": {
            "n": len(a2),
            "mean_diff": st.mean([y - x for x, y in zip(a2, b2)]),
            "wilcoxon_p": float(stats.wilcoxon(b2, a2, alternative="greater").pvalue),
        },
    }

    print(f"paired molecules (top beam parsed in BOTH runs): n={n}")
    print(f"  Tanimoto -> partner      real={st.mean(a):.4f}  mismatch={st.mean(b):.4f}  "
          f"diff={rec['tanimoto_to_partner']['mean_diff']:+.4f}")
    print(f"  Tanimoto -> true source  real={st.mean(to_source['real']):.4f}  "
          f"mismatch={st.mean(to_source['mismatch']):.4f}")
    print(f"  emitted partner exactly: real=0  mismatch={sum(is_exact)}")
    print(f"  moved closer to partner: {100 * rec['frac_moved_closer_to_partner']:.1f}% of molecules")
    print(f"  Wilcoxon (mismatch > real): p={rec['wilcoxon_p_mismatch_gt_real']:.3g}")
    print(f"  excluding {n - len(a2)} exact emissions: diff="
          f"{rec['excluding_exact_emissions']['mean_diff']:+.4f}, "
          f"p={rec['excluding_exact_emissions']['wilcoxon_p']:.3g}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
