#!/usr/bin/env python3
"""Validate the batched relaxers against the serial ASE reference.

Relaxes the same molecules with ase-lbfgs (reference), lbfgs and fire, then reports
agreement in final energy and geometry. Agreement to within optimizer tolerance means the
batched implementations are trustworthy; disagreement means there is a bug in them.

    python scripts/aimnet2/relax_tests/compare_relax.py --conf-dir <dir> --n 200 --device cuda:0
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # scripts/ is the sibling dir
from aimnet2_features import AtomicEnergyTap, ase_relax, fire_relax, lbfgs_relax  # noqa: E402,F401
from aimnet.calculators import AIMNet2Calculator


def load_batch(conf_dir: Path, n: int, device: str):
    path = sorted(conf_dir.glob("conf_*.npz"))[0]
    with np.load(path, allow_pickle=True) as z:
        smiles, natoms, offset = z["smiles"], z["natoms"], z["offset"]
        numbers_all, coords_all, charge = z["numbers"], z["coords"], z["charge"]
        status = z["status"]
    keep = [i for i in range(len(smiles)) if natoms[i] > 0 and status[i] != "embed_fail"][:n]
    width = max(int(natoms[i]) for i in keep)
    nums = np.zeros((len(keep), width), dtype=np.int64)
    crds = np.zeros((len(keep), width, 3), dtype=np.float32)
    for row, i in enumerate(keep):
        lo, hi = int(offset[i]), int(offset[i + 1])
        nums[row, : hi - lo] = numbers_all[lo:hi]
        crds[row, : hi - lo] = coords_all[lo:hi]
    inp = {
        "coord": torch.tensor(crds, device=device),
        "numbers": torch.tensor(nums, device=device),
        "charge": torch.tensor([float(charge[i]) for i in keep], device=device),
    }
    return inp, inp["numbers"] > 0, [smiles[i] for i in keep]


def rmsd(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-molecule RMSD without superposition: both start from the same geometry."""
    d = ((a - b) ** 2).sum(-1) * mask
    return np.sqrt(d.sum(1) / np.maximum(mask.sum(1), 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--conf-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--model", default="aimnet2")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--ase-rebuild-each", action="store_true")
    args = ap.parse_args()

    calc = AIMNet2Calculator(args.model, device=args.device)
    AtomicEnergyTap(calc.model)
    inp, mask, smiles = load_batch(args.conf_dir, args.n, args.device)
    mask_np = mask.cpu().numpy()
    print(f"comparing {len(smiles)} molecules, fmax={args.fmax}, max_steps={args.steps}\n")

    runs = {}
    for name, fn, kw in (
        ("ase-lbfgs", ase_relax, {"rebuild_each": args.ase_rebuild_each,
                                  "model_name": args.model, "device": args.device}),
        ("lbfgs", lbfgs_relax, {}),
        ("fire", fire_relax, {}),
    ):
        t0 = time.monotonic()
        out = fn(calc, inp, mask, args.steps, args.fmax, **kw)
        dt = time.monotonic() - t0
        runs[name] = (out, dt)
        print(f"{name:10s} {dt:7.1f}s  {len(smiles)/dt:6.2f} mol/s  "
              f"converged={out['converged'].mean()*100:5.1f}%  "
              f"mean_steps={out['steps'].mean():6.1f}  "
              f"mean_Efinal={out['energy_final'].mean():.4f} eV")

    ref, ref_dt = runs["ase-lbfgs"]
    ref_xyz = ref["coord"].cpu().numpy()
    print(f"\n{'':10s} {'dE vs ASE (eV)':>28s}   {'RMSD vs ASE (A)':>24s}   speedup")
    print(f"{'':10s} {'mean':>9s}{'median':>9s}{'max':>10s}   "
          f"{'mean':>8s}{'median':>8s}{'max':>8s}")
    for name in ("lbfgs", "fire"):
        out, dt = runs[name]
        dE = np.abs(out["energy_final"] - ref["energy_final"])
        r = rmsd(out["coord"].cpu().numpy(), ref_xyz, mask_np)
        print(f"{name:10s} {dE.mean():9.4f}{np.median(dE):9.4f}{dE.max():10.4f}   "
              f"{r.mean():8.4f}{np.median(r):8.4f}{r.max():8.4f}   {ref_dt/dt:6.1f}x")

    print("\nInterpretation: both relaxers descend to local minima from the SAME start, so"
          "\nagreement is expected but not guaranteed to be exact -- different step paths can"
          "\nland in different nearby minima. Judge on the MEDIAN, and inspect the tail:"
          "\n  median |dE| < ~0.01 eV and median RMSD < ~0.05 A  -> batched path validated"
          "\n  a few large outliers                              -> different minima, usually fine"
          "\n  systematic offset or many large dE                -> bug in the batched optimizer")

    worst = np.argsort(-np.abs(runs["lbfgs"][0]["energy_final"] - ref["energy_final"]))[:5]
    print("\nworst 5 lbfgs-vs-ASE disagreements:")
    for i in worst:
        print(f"  dE={abs(runs['lbfgs'][0]['energy_final'][i]-ref['energy_final'][i]):9.4f} eV  "
              f"steps(ase/batched)={ref['steps'][i]}/{runs['lbfgs'][0]['steps'][i]}  {smiles[i][:60]}")


if __name__ == "__main__":
    main()
