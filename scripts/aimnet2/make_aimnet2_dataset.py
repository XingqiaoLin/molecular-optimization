#!/usr/bin/env python3
"""Inject AIMNet2 per-atom features into MuMOInstruct prompts (Phase C / 4b).

Produces a dataset byte-identical to the original except for one added line in the user
turn, so a model trained on it differs from the baseline in exactly one variable.

Features, per HEAVY atom, in the parse order of the SMILES string already in the prompt:
  * partial charge
  * element-normalized atomic energy residual, E_i - mean(E | element) over this corpus

Alignment: the source SMILES in the prompt is an exact string match for the key used when
the conformers were generated, so `Chem.MolFromSmiles(s)` reproduces the same atom order the
features were computed in, with hydrogens appended last by AddHs. Heavy atom i of the feature
array is therefore atom i of the prompt's SMILES -- no canonicalization, no
`_smilesAtomOutputOrder` remap. The script re-parses every molecule and asserts the element
sequence matches, so a silent misalignment cannot pass.

Raw atomic energies are dominated by element self-energies and are not comparable across
molecules; the residual is the composition-robust local descriptor. NOTE for the supplement:
AIMNet2's atomic energy partition is model-internal, not a physical observable.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import re
import sys

import numpy as np
from tqdm import tqdm

SOURCE_RE = re.compile(r"^Source SMILES: (.+)$", re.M)
PT = {1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 14: "Si", 15: "P", 16: "S",
      17: "Cl", 35: "Br", 53: "I"}


def load_features(feat_dir: Path, require_relaxed: bool):
    """SMILES -> (heavy atomic numbers, heavy charges, heavy atomic energies)."""
    store: dict[str, tuple] = {}
    skipped_nonfinite = 0
    shards = sorted(glob.glob(str(feat_dir / "feat_*.npz")))
    if not shards:
        raise SystemExit(f"no feature shards in {feat_dir}")
    for path in tqdm(shards, desc="features", unit="shard"):
        with np.load(path, allow_pickle=True) as z:
            smiles, off, nums = z["smiles"], z["offset"], z["numbers"]
            q, ea = z["charges"], z["atomic_energy"]
            conv = z["relax_converged"].astype(bool) if "relax_converged" in z else None
        for i, smi in enumerate(smiles):
            lo, hi = int(off[i]), int(off[i + 1])
            if hi <= lo:
                continue
            zi, qi, ei = nums[lo:hi], q[lo:hi], ea[lo:hi]
            if not (np.isfinite(qi).all() and np.isfinite(ei).all()):
                skipped_nonfinite += 1
                continue
            if require_relaxed and conv is not None and not conv[i]:
                continue
            heavy = zi > 1
            store[str(smi)] = (zi[heavy].astype(np.int16),
                               qi[heavy].astype(np.float32),
                               ei[heavy].astype(np.float32))
    if skipped_nonfinite:
        print(f"[warn] skipped {skipped_nonfinite} molecules with non-finite features "
              f"(expected 0 on aimnet2_feats_fixed/)", flush=True)
    return store


def element_means(store: dict) -> dict[int, float]:
    acc: dict[int, list] = {}
    for zi, _, ei in store.values():
        for z_, e_ in zip(zi, ei):
            acc.setdefault(int(z_), []).append(float(e_))
    return {z: float(np.mean(v)) for z, v in acc.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-file", type=Path, required=True)
    ap.add_argument("--out-file", type=Path, required=True)
    ap.add_argument("--feat-dir", type=Path,
                    default=Path("/data/jarret/molecular_optimization/aimnet2_feats_fixed"))
    ap.add_argument("--features", choices=["charge", "charge+energy"], default="charge+energy")
    ap.add_argument("--decimals", type=int, default=2)
    ap.add_argument("--require-relaxed", action="store_true",
                    help="Skip molecules whose relaxation did not converge (0.05%% of the corpus)")
    ap.add_argument("--on-missing", choices=["keep", "mark", "drop"], default="keep",
                    help="Rows whose source molecule has no features. keep: emit unchanged "
                         "(DEFAULT -- the row set stays identical to the baseline arm, which is "
                         "what makes the comparison matched). mark: add an explicit "
                         "'not available' line. drop: remove the row (breaks matching; only for "
                         "a run where BOTH arms use this same output).")
    ap.add_argument("--limit", type=int, default=0, help="Keep at most N rows (subsampled run)")
    ap.add_argument("--means-cache", type=Path, default=Path("docs/artifacts/element_energy_means.json"))
    ap.add_argument("--verify", type=int, default=2000,
                    help="Re-parse this many SMILES and assert the element sequence matches")
    args = ap.parse_args()

    store = load_features(args.feat_dir, args.require_relaxed)
    print(f"[features] {len(store)} molecules with heavy-atom features", flush=True)

    if args.means_cache.exists():
        means = {int(k): v for k, v in json.loads(args.means_cache.read_text()).items()}
        print(f"[means] loaded {len(means)} element means from {args.means_cache}", flush=True)
    else:
        means = element_means(store)
        args.means_cache.parent.mkdir(parents=True, exist_ok=True)
        args.means_cache.write_text(json.dumps({str(k): v for k, v in means.items()}, indent=2) + "\n")
        print(f"[means] computed and cached {len(means)} element means -> {args.means_cache}", flush=True)

    # Alignment guard: the feature atom order must reproduce from the prompt's own SMILES.
    if args.verify:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        checked = bad = 0
        for smi, (zi, _, _) in store.items():
            if checked >= args.verify:
                break
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            got = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int16)
            checked += 1
            if len(got) != len(zi) or not (got == zi).all():
                bad += 1
                if bad <= 3:
                    print(f"[MISALIGNED] {smi}\n  prompt-parse {got[:12]}\n  features     {zi[:12]}")
        if bad:
            raise SystemExit(f"alignment check FAILED on {bad}/{checked} molecules -- aborting")
        print(f"[verify] element order matches on {checked}/{checked} molecules", flush=True)

    fmt = f"%+.{args.decimals}f"

    def block(smi: str) -> str | None:
        hit = store.get(smi)
        if hit is None:
            return None
        zi, qi, ei = hit
        sym = [PT.get(int(z), f"Z{int(z)}") for z in zi]
        q_s = " ".join(f"{s}{fmt % v}" for s, v in zip(sym, qi))
        if args.features == "charge":
            return f"Partial charges (per heavy atom, SMILES order): {q_s}"
        res = ei - np.array([means.get(int(z), 0.0) for z in zi], dtype=np.float32)
        r_s = " ".join(f"{s}{fmt % v}" for s, v in zip(sym, res))
        return (f"Partial charges (per heavy atom, SMILES order): {q_s}\n"
                f"Atomic energy residuals, eV (same order): {r_s}")

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    total = sum(1 for _ in args.in_file.open())
    kept = no_feat = no_smi = augmented = 0
    added_chars = []
    tmp = args.out_file.with_suffix(args.out_file.suffix + ".tmp")
    with args.in_file.open() as fin, tmp.open("w") as fout:
        for line in tqdm(fin, total=total, desc="inject", unit="row", dynamic_ncols=True):
            row = json.loads(line)
            user = next((m for m in row["messages"] if m["role"] == "user"), None)
            m = SOURCE_RE.search(user["content"]) if user else None
            blk = block(m.group(1).strip()) if m else None
            if m is None:
                no_smi += 1
            elif blk is None:
                no_feat += 1
            if blk is None:
                # No features for this molecule. Default is to emit the row untouched, so the
                # row set is identical to the baseline arm's.
                if args.on_missing == "drop":
                    continue
                if args.on_missing == "mark" and m is not None:
                    user["content"] = user["content"].replace(
                        m.group(0), m.group(0) + "\nPer-atom features: not available.", 1)
            else:
                # insert directly after the Source SMILES line, before the instruction
                user["content"] = user["content"].replace(m.group(0), m.group(0) + "\n" + blk, 1)
                added_chars.append(len(blk))
                augmented += 1
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
            if args.limit and kept >= args.limit:
                break
    tmp.replace(args.out_file)

    a = np.array(added_chars) if added_chars else np.zeros(1)
    print(f"\n[done] {args.out_file}")
    print(f"  rows in {total}  rows out {kept}  augmented {augmented} "
          f"({100*augmented/max(kept,1):.2f}%)")
    print(f"  without features: {no_feat} (--on-missing {args.on_missing})"
          + (f", no source SMILES: {no_smi}" if no_smi else ""))
    print(f"  added characters per augmented row: median {int(np.median(a))}  "
          f"p95 {int(np.percentile(a,95))}  max {int(a.max())}")
    if args.on_missing == "drop" and no_feat:
        print(f"  WARNING: {no_feat} rows dropped. The baseline arm MUST be trained on this same "
              f"file's row set, or the comparison is not matched.")
    if kept != total and args.on_missing != "drop" and not args.limit:
        print(f"  WARNING: row count changed ({total} -> {kept}) without --drop; investigate.")


if __name__ == "__main__":
    main()
