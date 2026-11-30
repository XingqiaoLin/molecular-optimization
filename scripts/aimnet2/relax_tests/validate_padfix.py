"""Validate the FIXED batched relaxer against serial ASE on the molecules padding had broken.

These 19 have no old reference -- they were NaN -- so bit-identity with the previous run says
nothing about them. ASE drives its own LBFGS with a per-molecule AIMNet2ASE calculator and
never touches the batching code, so it is a genuinely independent reference.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # scripts/ is the sibling dir
import numpy as np, torch
from aimnet2_features import ase_relax, lbfgs_relax, call_padded
from aimnet.calculators import AIMNet2Calculator

CONF = "/data/jarret/molecular_optimization/conformers"
OLD  = "/data/jarret/molecular_optimization/aimnet2_feats_relaxed"
DEV  = "cuda:0"

# collect the previously-broken molecules from shards 0 and 2, plus size-matched controls
targets = []
for sh in ("00000", "00002"):
    with np.load(f"{OLD}/feat_{sh}.npz", allow_pickle=True) as z:
        off, rc, na = z["offset"], z["relaxed_coords"], z["natoms"]
        smi = z["smiles"]
        fin = np.array([np.isfinite(rc[off[i]:off[i+1]]).all() for i in range(len(smi))])
    with np.load(f"{CONF}/conf_{sh}.npz", allow_pickle=True) as c:
        cs, cna, coff = c["smiles"], c["natoms"], c["offset"]
        cnum, ccrd, cchg = c["numbers"], c["coords"], c["charge"]
        idx = {str(s): i for i, s in enumerate(cs)}
    bad = np.where(~fin)[0]
    ctrl = np.where(fin & (na > 95))[0][:5]        # size-matched sound molecules
    for i in list(bad) + list(ctrl):
        j = idx[str(smi[i])]
        lo, hi = int(coff[j]), int(coff[j+1])
        targets.append((str(smi[i]), cnum[lo:hi], ccrd[lo:hi], int(cchg[j]),
                        "rescued" if i in set(bad) else "control"))

print(f"{len(targets)} molecules: {sum(1 for t in targets if t[4]=='rescued')} rescued, "
      f"{sum(1 for t in targets if t[4]=='control')} control")
print(f"natoms: {sorted(len(t[1]) for t in targets)}")

width = max(len(t[1]) for t in targets)
B = len(targets)
nums = np.zeros((B, width), dtype=np.int64)
crds = np.zeros((B, width, 3), dtype=np.float32)
for r, (_, z, x, _, _) in enumerate(targets):
    nums[r, :len(z)] = z; crds[r, :len(z)] = x
inp = {"coord": torch.tensor(crds, device=DEV),
       "numbers": torch.tensor(nums, device=DEV),
       "charge": torch.tensor([float(t[3]) for t in targets], device=DEV)}
mask = inp["numbers"] > 0
print(f"padded width = {width}  (padding stripped before the model by call_padded)")

calc = AIMNet2Calculator("aimnet2", device=DEV)

t0 = time.monotonic()
bat = lbfgs_relax(calc, inp, mask, 200, 0.05)
t_bat = time.monotonic() - t0
print(f"\nbatched lbfgs (fixed): {t_bat:.1f}s")

t0 = time.monotonic()
ref = ase_relax(calc, inp, mask, 200, 0.05, model_name="aimnet2", device=DEV)
t_ase = time.monotonic() - t0
print(f"serial ASE reference : {t_ase:.1f}s   ({t_ase/max(t_bat,1e-9):.1f}x slower)")

m = mask.cpu().numpy()
cb = bat["coord"].cpu().numpy(); cr = ref["coord"].cpu().numpy()
d = (((cb - cr) ** 2).sum(-1) * m)
rmsd = np.sqrt(d.sum(1) / np.maximum(m.sum(1), 1))
dE = np.abs(bat["energy_final"] - ref["energy_final"])

print(f"\n{'kind':>9}{'natoms':>8}{'|dE| eV':>11}{'RMSD A':>10}{'fmax_bat':>10}{'fmax_ase':>10}"
      f"{'conv_bat':>10}{'conv_ase':>10}")
for r, t in enumerate(targets):
    print(f"{t[4]:>9}{int(m[r].sum()):8d}{dE[r]:11.4f}{rmsd[r]:10.4f}"
          f"{bat['max_force_final'][r]:10.4f}{ref['max_force_final'][r]:10.4f}"
          f"{str(bool(bat['converged'][r])):>10}{str(bool(ref['converged'][r])):>10}")

for kind in ("rescued", "control"):
    s = np.array([i for i, t in enumerate(targets) if t[4] == kind])
    print(f"\n{kind}: median |dE| {np.median(dE[s]):.4f} eV  max {dE[s].max():.4f} | "
          f"median RMSD {np.median(rmsd[s]):.4f} A  max {rmsd[s].max():.4f}")
print(f"\nall finite: batched {bool(np.isfinite(cb[m.astype(bool)]).all())}  "
      f"ase {bool(np.isfinite(cr[m.astype(bool)]).all())}")
