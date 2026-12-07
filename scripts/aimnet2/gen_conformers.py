#!/usr/bin/env python3
"""Generate one ETKDG + MMFF94-optimized conformer per unique source molecule.

CPU-only and resumable. Writes flat ragged shards consumable by AIMNet2 batching:
    smiles   (S,)      canonical SMILES, one per molecule
    natoms   (S,)      atom count including explicit H
    offset   (S+1,)    prefix sums into `numbers` / `coords`
    numbers  (sum,)    atomic numbers
    coords   (sum, 3)  float32 Angstrom
    charge   (S,)      total formal charge
    status   (S,)      'ok' | 'embed_fail' | 'mmff_fail' (mmff_fail keeps ETKDG coords)
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path
import time

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")


def embed_one(args: tuple[str, int, int]) -> tuple | None:
    smiles, seed, max_iters = args
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    params.maxIterations = 200
    status = "ok"
    charge = Chem.GetFormalCharge(mol)

    def try_embed() -> int:
        """-1 on an RDKit C++ Invariant Violation, which EmbedMolecule can raise on
        pathological geometry (e.g. 'bad direction in linearSearch' out of BFGSOpt.h).
        Uncaught it escapes the worker, kills the pool and segfaults on teardown; a
        molecule RDKit cannot even embed is exactly what the caller wants flagged."""
        try:
            return AllChem.EmbedMolecule(mol, params)
        except Exception:
            return -1

    rc = try_embed()
    if rc != 0:
        # fall back to unconstrained random coordinates
        params.useRandomCoords = True
        rc2 = try_embed()
        if rc2 != 0:
            # keep the real formal charge even with no geometry, so the column stays truthful
            return (smiles, None, None, charge,
                    "embed_error" if (rc == -1 and rc2 == -1) else "embed_fail")
    try:
        if AllChem.MMFFOptimizeMolecule(mol, maxIters=max_iters) != 0:
            status = "mmff_fail"
    except Exception:
        status = "mmff_fail"
    try:
        coords = mol.GetConformer().GetPositions().astype(np.float32)
    except Exception:
        return (smiles, None, None, charge, "embed_error")
    numbers = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int32)
    return (smiles, numbers, coords, charge, status)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smiles-file", type=Path, required=True, help="One SMILES per line")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--shard-size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0xF00D)
    ap.add_argument("--mmff-iters", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0, help="Benchmark on the first N molecules")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    smiles = [s.strip() for s in args.smiles_file.read_text().splitlines() if s.strip()]
    if args.limit:
        smiles = smiles[: args.limit]
    shards = [smiles[i : i + args.shard_size] for i in range(0, len(smiles), args.shard_size)]
    print(f"[conformers] {len(smiles)} molecules -> {len(shards)} shards of {args.shard_size}", flush=True)

    already = sum(len(s) for i, s in enumerate(shards) if (args.out_dir / f"conf_{i:05d}.npz").exists())
    if already:
        print(f"[conformers] resuming: {already} molecules already done", flush=True)

    t_start = time.monotonic()
    done_total = already
    non_ok_total = 0
    bar = tqdm(total=len(smiles), initial=already, unit="mol", desc="conformers",
               smoothing=0.02, dynamic_ncols=True)
    for idx, shard in enumerate(shards):
        out_path = args.out_dir / f"conf_{idx:05d}.npz"
        if out_path.exists():
            continue
        t0 = time.monotonic()
        with Pool(args.workers) as pool:
            results = []
            for row in pool.imap(embed_one, [(s, args.seed, args.mmff_iters) for s in shard], chunksize=16):
                results.append(row)
                bar.update(1)

        keep_smiles, nums, crds, charges, statuses, natoms = [], [], [], [], [], []
        for row in results:
            if row is None:
                continue
            smi, numbers, coords, charge, status = row
            if numbers is None:
                keep_smiles.append(smi); natoms.append(0)
                charges.append(charge if charge is not None else 0); statuses.append(status)
                continue
            keep_smiles.append(smi); natoms.append(len(numbers)); charges.append(charge); statuses.append(status)
            nums.append(numbers); crds.append(coords)

        offset = np.zeros(len(keep_smiles) + 1, dtype=np.int64)
        offset[1:] = np.cumsum(natoms)
        tmp = out_path.with_name(out_path.name + ".tmp")
        with tmp.open("wb") as handle:
            np.savez_compressed(
                handle,
                smiles=np.array(keep_smiles, dtype=object),
                natoms=np.array(natoms, dtype=np.int32),
                offset=offset,
                numbers=np.concatenate(nums) if nums else np.zeros(0, dtype=np.int32),
                coords=np.concatenate(crds) if crds else np.zeros((0, 3), dtype=np.float32),
                charge=np.array(charges, dtype=np.int32),
                status=np.array(statuses, dtype=object),
            )
        tmp.replace(out_path)

        done_total += len(shard)
        fails = sum(1 for s in statuses if s != "ok")
        non_ok_total += fails
        processed = done_total - already
        dt = time.monotonic() - t0
        bar.set_postfix(shard=f"{idx+1}/{len(shards)}", non_ok=non_ok_total,
                        pct_non_ok=f"{100*non_ok_total/max(processed,1):.1f}%")
        bar.write(f"[conformers] shard {idx+1}/{len(shards)} n={len(shard)} "
                  f"{dt:.1f}s ({len(shard)/dt:.0f} mol/s) non_ok={fails} -> {out_path.name}")
    bar.close()
    print(f"[conformers] DONE {done_total} molecules "
          f"({non_ok_total} non-ok) in {(time.monotonic()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
