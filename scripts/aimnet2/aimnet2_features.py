#!/usr/bin/env python3
"""Batched AIMNet2 single-point features for MuMOInstruct source molecules.

Extracts, per atom:
  * partial charge
  * element-normalized atomic energy residual  (E_i - mean(E | element))

The residual is the composition-robust local descriptor; raw atomic energies are dominated
by element self-energies and are not comparable across molecules. Atomic energies are not
exposed by `keys_out`, so they are captured with a forward pre-hook on `outputs.atomic_sum`,
which is the module that reduces the per-atom energy tensor to a per-molecule scalar.

IMPORTANT: `atomic_energy` is the local MLP + atomic-shift contribution only. Short-range
Coulomb (`outputs.srcoulomb`) and D3 dispersion are applied AFTER `atomic_sum`, so
sum(atomic_energy) differs from `total_energy` by ~2 eV. That is expected, not an error --
and for a localized per-atom descriptor the pre-Coulomb quantity is arguably the one you want.

Molecules are bucketed by atom count before batching so padding waste stays low.
Shards are written incrementally and the run is resumable.

PADDING: batches are assembled on a padded (B, width) grid for the optimizer's convenience,
but padded slots are stripped before the model ever sees them -- `call_padded` hands AIMNet2 a
flat atom list plus `mol_idx`. This is required for correctness. Zero-filled padding put every
padded slot at (0, 0, 0), so any batch with two or more of them contained a pair at zero
separation; the pairwise terms produced NaN which propagated into real atoms. In the relaxation
path the failure was silent, because `max_f < fmax` is False for NaN, so the molecule dropped
out of the active set on step 1 and was written out as converged. Fixed 2026-11-27; a
non-finite guard now also forces relax_converged=False and warns, so a recurrence cannot be
silent.
"""
from __future__ import annotations

# AIMNet2 wb97m-d3 is trained on a restricted element set; anything outside it yields undefined
# output and the calculator raises ValueError. Source molecules were pre-filtered upstream
# (sources_supported.txt), but model-GENERATED candidates carry no such guarantee -- they
# contain organotin, Ca-for-C substitutions and the like. Skip them and record what was
# dropped: an unsupported element is itself a plausibility verdict, not a missing datum.
IMPLEMENTED_Z = frozenset({1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53})

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

from aimnet.calculators import AIMNet2Calculator
from aimnet.calculators.calculator import NeighborOverflowError


def flat_batch(inp: dict, mask: torch.Tensor) -> tuple[dict, torch.Tensor]:
    """Padded (B, W) batch -> AIMNet2 flat/`mol_idx` batch with padded slots removed.

    `mol_idx` is ascending by construction (row-major over the padded grid), which is what
    the model's segment reductions assume.
    """
    numbers = inp["numbers"]
    B, W = numbers.shape
    sel = mask.reshape(-1)
    mol_idx = torch.arange(B, device=numbers.device).unsqueeze(1).expand(B, W).reshape(-1)[sel]
    return {
        "coord": inp["coord"].reshape(-1, 3)[sel],
        "numbers": numbers.reshape(-1)[sel],
        "mol_idx": mol_idx,
        "charge": inp["charge"],
    }, sel


def unflatten(flat: torch.Tensor, sel: torch.Tensor, b: int, w: int) -> torch.Tensor:
    """Scatter a flat per-real-atom tensor back onto the (B, W, ...) grid; padding stays 0."""
    out = flat.new_zeros((b * w,) + tuple(flat.shape[1:]))
    out[sel] = flat
    return out.view((b, w) + tuple(flat.shape[1:]))


def call_padded(calc, inp: dict, mask: torch.Tensor, forces: bool = False) -> tuple[dict, torch.Tensor]:
    """Evaluate a padded batch WITHOUT ever handing padding to the model.

    This is a correctness fix, not an optimization. Padded slots were zero-filled, so every
    padded slot sat at exactly (0, 0, 0): with two or more of them in a batch, a pair is at
    zero separation, the pairwise 1/r terms blow up, and the NaN propagates into the real
    atoms' forces and charges. In the relaxation path it also produced a *silent* failure --
    `max_f < fmax` is False for NaN, so the molecule left the active set on step 1 and was
    recorded as converged. Feeding a flat atom list plus `mol_idx` removes padded slots
    entirely, so the degenerate pair cannot exist.

    Returns (outputs scattered back onto the padded grid, the flat-selection mask).
    """
    b, w = inp["numbers"].shape
    flat, sel = flat_batch(inp, mask)
    out = calc(flat, forces=forces)
    res = {"energy": out["energy"].detach()}
    if "charges" in out:
        res["charges"] = unflatten(out["charges"].detach(), sel, b, w)
    if forces:
        res["forces"] = unflatten(out["forces"].detach(), sel, b, w)
    return res, sel


def ase_relax(calc, inp: dict, mask: torch.Tensor, max_steps: int, fmax: float,
              max_step_len: float = 0.2, rebuild_each: bool = False, model_name: str = "aimnet2",
              device: str = "cuda:0", progress=None) -> dict:
    """Serial ASE LBFGS reference path. SLOW BY DESIGN -- one molecule at a time.

    Exists to validate the batched optimizers, not for production runs. Same signature and
    return dict as `lbfgs_relax` / `fire_relax` so it drops into the same call site.
    """
    from ase import Atoms
    from ase.optimize import LBFGS
    from aimnet.calculators.aimnet2ase import AIMNet2ASE

    B = inp["coord"].shape[0]
    numbers = inp["numbers"].cpu().numpy()
    coords = inp["coord"].detach().cpu().numpy()
    charges = inp["charge"].cpu().numpy()
    mask_np = mask.cpu().numpy()

    final = coords.copy()
    converged = np.zeros(B, dtype=bool)
    steps = np.zeros(B, dtype=np.int64)
    e_init = np.zeros(B, dtype=np.float64)
    e_final = np.zeros(B, dtype=np.float64)
    f_init = np.zeros(B, dtype=np.float32)
    f_final = np.zeros(B, dtype=np.float32)

    for b in range(B):
        sel = mask_np[b]
        atoms = Atoms(numbers=numbers[b][sel], positions=coords[b][sel])
        # the reported failure mode was stale calculator state across compounds
        base = AIMNet2Calculator(model_name, device=device) if rebuild_each else calc
        atoms.calc = AIMNet2ASE(base, charge=float(charges[b]))
        e_init[b] = atoms.get_potential_energy()
        f_init[b] = np.linalg.norm(atoms.get_forces(), axis=1).max()
        opt = LBFGS(atoms, maxstep=max_step_len, logfile=None)
        opt.run(fmax=fmax, steps=max_steps)
        steps[b] = opt.get_number_of_steps()
        converged[b] = bool(np.linalg.norm(atoms.get_forces(), axis=1).max() < fmax)
        e_final[b] = atoms.get_potential_energy()
        f_final[b] = np.linalg.norm(atoms.get_forces(), axis=1).max()
        final[b][sel] = atoms.get_positions()
        if progress is not None and b % 5 == 0:
            progress.set_postfix_str(f"ase-lbfgs mol {b}/{B}", refresh=False)

    return {
        "coord": torch.tensor(final, device=inp["coord"].device),
        "converged": converged,
        "steps": steps,
        "energy_initial": e_init,
        "energy_final": e_final,
        "max_force_initial": f_init,
        "max_force_final": f_final,
    }


def lbfgs_relax(calc, inp: dict, mask: torch.Tensor, max_steps: int, fmax: float,
                memory: int = 20, alpha_init: float = 70.0, max_step_len: float = 0.2,
                progress=None) -> dict:
    """Batched ASE-style L-BFGS (two-loop recursion, no line search, maxstep clamp).

    History is kept for every molecule; the curvature condition is enforced per molecule by
    zeroing rho for pairs that fail s.y > 0, which removes that pair's contribution without
    needing ragged per-molecule history lengths.
    """
    device = inp["coord"].device
    B = inp["coord"].shape[0]
    coord = inp["coord"].clone()
    m3 = mask.unsqueeze(-1).float()

    s_hist: list[torch.Tensor] = []
    y_hist: list[torch.Tensor] = []
    rho_hist: list[torch.Tensor] = []

    active = torch.ones(B, dtype=torch.bool, device=device)
    steps_taken = torch.zeros(B, dtype=torch.long, device=device)
    prev_coord = prev_grad = None
    e_init = max_f_init = e_last = max_f_last = None

    def mdot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a * b).flatten(1).sum(1)

    for step in range(max_steps):
        with torch.enable_grad():
            out, _ = call_padded(calc, {**inp, "coord": coord}, mask, forces=True)
        forces = out["forces"] * m3
        energy = out["energy"]
        max_f = forces.norm(dim=-1).masked_fill(~mask, 0.0).max(dim=1).values

        if e_init is None:
            e_init, max_f_init = energy.clone(), max_f.clone()
        e_last, max_f_last = energy, max_f

        newly_done = active & (max_f < fmax)
        active = active & ~newly_done
        steps_taken = steps_taken + active.long()
        if not bool(active.any()):
            break

        grad = -forces  # minimize energy
        if prev_coord is not None:
            s = coord - prev_coord
            y = grad - prev_grad
            sy = mdot(s, y)
            rho = torch.where(sy > 1e-10, 1.0 / sy.clamp_min(1e-10), torch.zeros_like(sy))
            s_hist.append(s); y_hist.append(y); rho_hist.append(rho)
            if len(s_hist) > memory:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)

        q = grad.clone()
        alphas = []
        for s, y, rho in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a = rho * mdot(s, q)
            q = q - a.view(B, 1, 1) * y
            alphas.append(a)
        z = q / alpha_init
        for (s, y, rho), a in zip(zip(s_hist, y_hist, rho_hist), reversed(alphas)):
            beta = rho * mdot(y, z)
            z = z + s * (a - beta).view(B, 1, 1)

        direction = -z * m3
        act3 = active.view(B, 1, 1).float() * m3
        direction = direction * act3
        d_norm = direction.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        direction = direction * torch.clamp(max_step_len / d_norm, max=1.0)

        prev_coord, prev_grad = coord, grad
        coord = (coord + direction).detach()

        if progress is not None and step % 10 == 0:
            progress.set_postfix_str(f"lbfgs step {step}/{max_steps} active={int(active.sum())}", refresh=False)

    return {
        "coord": coord.detach(),
        "converged": (~active).cpu().numpy(),
        "steps": steps_taken.cpu().numpy(),
        "energy_initial": e_init.float().cpu().numpy(),
        "energy_final": e_last.float().cpu().numpy(),
        "max_force_initial": max_f_init.float().cpu().numpy(),
        "max_force_final": max_f_last.float().cpu().numpy(),
    }


def fire_relax(calc, inp: dict, mask: torch.Tensor, max_steps: int, fmax: float,
               dt_start: float = 0.1, dt_max: float = 1.0, n_min: int = 5,
               f_inc: float = 1.1, f_dec: float = 0.5,
               a_start: float = 0.1, f_alpha: float = 0.99,
               max_step_len: float = 0.2, progress=None) -> dict:
    """Batched FIRE geometry optimization, unit masses, one state per molecule.

    Converged molecules are frozen in place rather than removed, so tensor shapes stay
    constant; their force contribution is masked out and they stop costing optimizer work.
    Returns final coords plus per-molecule diagnostics.
    """
    device = inp["coord"].device
    B = inp["coord"].shape[0]
    coord = inp["coord"].clone()
    m3 = mask.unsqueeze(-1).float()

    vel = torch.zeros_like(coord)
    dt = torch.full((B,), dt_start, device=device)
    alpha = torch.full((B,), a_start, device=device)
    n_pos = torch.zeros(B, dtype=torch.long, device=device)
    active = torch.ones(B, dtype=torch.bool, device=device)
    steps_taken = torch.zeros(B, dtype=torch.long, device=device)

    e_init = max_f_init = None
    e_last = max_f_last = None

    for step in range(max_steps):
        with torch.enable_grad():
            out, _ = call_padded(calc, {**inp, "coord": coord}, mask, forces=True)
        forces = out["forces"] * m3
        energy = out["energy"]
        fnorm = forces.norm(dim=-1)                      # (B, N)
        fnorm = fnorm.masked_fill(~mask, 0.0)
        max_f = fnorm.max(dim=1).values                  # (B,)

        if e_init is None:
            e_init, max_f_init = energy.clone(), max_f.clone()
        e_last, max_f_last = energy, max_f

        newly_done = active & (max_f < fmax)
        active = active & ~newly_done
        steps_taken = steps_taken + active.long()
        if not bool(active.any()):
            break

        act3 = (active.unsqueeze(-1).unsqueeze(-1)).float() * m3
        forces = forces * act3

        power = (forces * vel).flatten(1).sum(1)         # (B,)
        uphill = power <= 0
        n_pos = torch.where(uphill, torch.zeros_like(n_pos), n_pos + 1)
        grow = (~uphill) & (n_pos > n_min)
        dt = torch.where(grow, torch.clamp(dt * f_inc, max=dt_max), dt)
        alpha = torch.where(grow, alpha * f_alpha, alpha)
        dt = torch.where(uphill, dt * f_dec, dt)
        alpha = torch.where(uphill, torch.full_like(alpha, a_start), alpha)
        vel = torch.where(uphill.view(B, 1, 1), torch.zeros_like(vel), vel)

        vel = vel + dt.view(B, 1, 1) * forces
        v_norm = vel.flatten(1).norm(dim=1).clamp_min(1e-12).view(B, 1, 1)
        f_hat = forces / forces.flatten(1).norm(dim=1).clamp_min(1e-12).view(B, 1, 1)
        vel = (1.0 - alpha.view(B, 1, 1)) * vel + alpha.view(B, 1, 1) * v_norm * f_hat
        vel = vel * act3

        disp = dt.view(B, 1, 1) * vel
        d_norm = disp.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        disp = disp * torch.clamp(max_step_len / d_norm, max=1.0)
        coord = (coord + disp * act3).detach()

        if progress is not None and step % 10 == 0:
            progress.set_postfix_str(f"relax step {step}/{max_steps} active={int(active.sum())}", refresh=False)

    return {
        "coord": coord.detach(),
        "converged": (~active).cpu().numpy(),
        "steps": steps_taken.cpu().numpy(),
        "energy_initial": e_init.float().cpu().numpy(),
        "energy_final": e_last.float().cpu().numpy(),
        "max_force_initial": max_f_init.float().cpu().numpy(),
        "max_force_final": max_f_last.float().cpu().numpy(),
    }


class AtomicEnergyTap:
    """Capture the per-atom energy tensor entering `outputs.atomic_sum`."""

    def __init__(self, model: torch.nn.Module):
        self.value: torch.Tensor | None = None
        target = dict(model.named_modules()).get("outputs.atomic_sum")
        if target is None:
            raise RuntimeError("outputs.atomic_sum not found; cannot capture atomic energies")
        target.register_forward_pre_hook(self._hook)

    def _hook(self, module, args):  # noqa: ANN001
        data = args[0]
        tensor = data.get("energy") if isinstance(data, dict) else None
        self.value = tensor.detach() if tensor is not None else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--conf-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", default="aimnet2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-atoms-per-batch", type=int, default=16000,
                    help="Padded atom budget per batch; lower this if VRAM is tight")
    ap.add_argument("--limit-shards", type=int, default=0)
    ap.add_argument("--forces", action="store_true",
                    help="Also compute forces (needs autograd: ~2-3x slower, more VRAM). "
                         "On unrelaxed MMFF geometries these are strain/geometry-quality "
                         "diagnostics, NOT a clean physical feature.")
    ap.add_argument("--relax", action="store_true",
                    help="FIRE-relax each geometry with AIMNet2 before computing features. "
                         "Costs one forward+backward per step (see --relax-steps).")
    ap.add_argument("--optimizer", choices=["lbfgs", "fire", "ase-lbfgs"], default="lbfgs",
                    help="lbfgs: ASE-style batched two-loop recursion, usually 1.5-3x fewer "
                         "steps. fire: more robust on pathological starting geometries. "
                         "ase-lbfgs: SERIAL reference path using real ASE, for validating the "
                         "batched optimizers on a few hundred molecules -- far too slow for "
                         "production.")
    ap.add_argument("--ase-rebuild-each", action="store_true",
                    help="ase-lbfgs only: rebuild the calculator per molecule (the workaround "
                         "for stale-state errors seen with ASE on crystal structures).")
    ap.add_argument("--relax-steps", type=int, default=200, help="Max optimizer steps per molecule")
    ap.add_argument("--relax-fmax", type=float, default=0.05,
                    help="Convergence threshold on max per-atom force, eV/Angstrom")
    ap.add_argument("--lbfgs-memory", type=int, default=20, help="L-BFGS history length")
    ap.add_argument("--log-interval", type=float, default=30.0,
                    help="Seconds between progress updates when stderr is NOT a terminal "
                         "(i.e. redirected to a log). Ignored when running interactively.")
    ap.add_argument("--rank", type=int, default=0, help="Worker index for multi-GPU sharding")
    ap.add_argument("--world", type=int, default=1, help="Total workers; worker r takes shards r::world")
    ap.add_argument("--rebuild-every", type=int, default=0,
                    help="Rebuild the calculator every N shards. 0 = never. Defensive against "
                         "AdaptiveNeighborList state drift; also triggered automatically on "
                         "NeighborOverflowError.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    def build_calculator():
        c = AIMNet2Calculator(args.model, device=args.device)
        return c, AtomicEnergyTap(c.model)

    calc, tap = build_calculator()

    shard_paths = sorted(args.conf_dir.glob("conf_*.npz"))
    if args.limit_shards:
        shard_paths = shard_paths[: args.limit_shards]
    if args.world > 1:
        shard_paths = shard_paths[args.rank :: args.world]
        if not shard_paths:
            print(f"[aimnet2] rank {args.rank}/{args.world}: no shards assigned", flush=True)
            return
    total_mols = 0
    for p in shard_paths:
        with np.load(p, allow_pickle=True) as z:
            total_mols += int((z["natoms"] > 0).sum())
    already = 0
    for p in shard_paths:
        if (args.out_dir / f"feat_{p.stem.split('_')[-1]}.npz").exists():
            with np.load(p, allow_pickle=True) as z:
                already += int((z["natoms"] > 0).sum())
    tag = f"rank {args.rank}/{args.world}: " if args.world > 1 else ""
    print(f"[aimnet2] {tag}{len(shard_paths)} shards, {total_mols} molecules "
          f"({already} already done)", flush=True)
    # Redirected to a log file, tqdm would emit a \r update per batch and drown the log.
    # Throttle hard when stderr is not a terminal so `tail -f` stays readable.
    is_tty = sys.stderr.isatty()
    bar = tqdm(total=total_mols, initial=already, unit="mol",
               desc=f"aimnet2 r{args.rank}" if args.world > 1 else "aimnet2",
               position=args.rank if is_tty else 0, smoothing=0.02,
               dynamic_ncols=is_tty, ascii=not is_tty,
               mininterval=0.5 if is_tty else args.log_interval,
               ncols=None if is_tty else 100)

    nonlocal_warn = [None]   # one-shot warning if the atomic-energy layout is unexpected
    energy_checked = [False]  # verify sum(atomic) == total once, then stop paying for it
    nonfinite = [0]           # molecules whose relaxed geometry came back non-finite
    unsupported: list[dict] = []  # molecules skipped for out-of-set elements

    t_start = time.monotonic()
    n_done = 0
    for shard_idx, path in enumerate(shard_paths):
        out_path = args.out_dir / f"feat_{path.stem.split('_')[-1]}.npz"
        if out_path.exists():
            continue
        if args.rebuild_every and shard_idx and shard_idx % args.rebuild_every == 0:
            del calc
            torch.cuda.empty_cache()
            calc, tap = build_calculator()
            bar.write(f"[aimnet2] rebuilt calculator before {path.name}")

        with np.load(path, allow_pickle=True) as z:
            smiles, natoms, offset = z["smiles"], z["natoms"], z["offset"]
            numbers_all, coords_all, charge_all = z["numbers"], z["coords"], z["charge"]
            status = z["status"]

        keep = []
        for i in range(len(smiles)):
            if natoms[i] <= 0 or status[i] == "embed_fail":
                continue
            lo_, hi_ = int(offset[i]), int(offset[i + 1])
            extra = sorted(set(int(x) for x in numbers_all[lo_:hi_]) - IMPLEMENTED_Z)
            if extra:
                unsupported.append({"smiles": str(smiles[i]), "elements": extra,
                                    "shard": path.name})
                continue
            keep.append(i)
        keep.sort(key=lambda i: natoms[i])  # bucket by size to limit padding

        out_charges: dict[int, np.ndarray] = {}
        out_energies: dict[int, np.ndarray] = {}
        out_forces: dict[int, np.ndarray] = {}
        out_coords: dict[int, np.ndarray] = {}
        relax_info: dict[int, tuple] = {}
        out_total: dict[int, float] = {}

        batch: list[int] = []
        def flush(batch: list[int], _retry: bool = True) -> None:
            nonlocal calc, tap
            if not batch:
                return
            try:
                return _flush_inner(batch)
            except NeighborOverflowError:
                if not _retry:
                    raise
                bar.write("[aimnet2] NeighborOverflowError -> rebuilding calculator and retrying")
                del calc
                torch.cuda.empty_cache()
                calc, tap = build_calculator()
                return flush(batch, _retry=False)

        def _flush_inner(batch: list[int]) -> None:
            width = max(int(natoms[i]) for i in batch)
            nums = np.zeros((len(batch), width), dtype=np.int64)
            crds = np.zeros((len(batch), width, 3), dtype=np.float32)
            for row, i in enumerate(batch):
                lo, hi = int(offset[i]), int(offset[i + 1])
                nums[row, : hi - lo] = numbers_all[lo:hi]
                crds[row, : hi - lo] = coords_all[lo:hi]
            inp = {
                "coord": torch.tensor(crds, device=args.device),
                "numbers": torch.tensor(nums, device=args.device),
                "charge": torch.tensor([float(charge_all[i]) for i in batch], device=args.device),
            }
            atom_mask = inp["numbers"] > 0
            if args.relax:
                relax_fn = {"lbfgs": lbfgs_relax, "fire": fire_relax,
                            "ase-lbfgs": ase_relax}[args.optimizer]
                if args.optimizer == "lbfgs":
                    kw = {"memory": args.lbfgs_memory}
                elif args.optimizer == "ase-lbfgs":
                    kw = {"rebuild_each": args.ase_rebuild_each,
                          "model_name": args.model, "device": args.device}
                else:
                    kw = {}
                rlx = relax_fn(calc, inp, atom_mask, args.relax_steps, args.relax_fmax,
                               progress=bar, **kw)
                start = inp["coord"]
                inp = {**inp, "coord": rlx["coord"]}
                disp = ((rlx["coord"] - start) * atom_mask.unsqueeze(-1)).pow(2).sum(-1)
                rmsd = (disp.sum(1) / atom_mask.sum(1).clamp_min(1)).sqrt().cpu().numpy()
                finite = torch.isfinite(rlx["coord"]).all(-1).all(-1).cpu().numpy()
                if not finite.all():
                    nonfinite[0] += int((~finite).sum())
                    bar.write(f"[aimnet2] WARNING: {int((~finite).sum())} molecule(s) relaxed to a "
                              f"non-finite geometry in this batch (width={width}); marked "
                              f"relax_converged=False")
                for row, i in enumerate(batch):
                    relax_info[i] = (
                        bool(rlx["converged"][row] and finite[row]),
                        int(rlx["steps"][row]), float(rmsd[row]),
                        float(rlx["energy_initial"][row]), float(rlx["energy_final"][row]),
                        float(rlx["max_force_initial"][row]), float(rlx["max_force_final"][row]),
                    )
                    out_coords[i] = rlx["coord"][row, : int(natoms[i])].cpu().numpy().astype(np.float32)
            # forces require autograd, so inference_mode must be skipped in that path
            if args.forces:
                with torch.enable_grad():
                    out, sel = call_padded(calc, inp, atom_mask, forces=True)
            else:
                with torch.inference_mode():
                    out, sel = call_padded(calc, inp, atom_mask)
            q = out["charges"].float().cpu().numpy()
            e_tot = out["energy"].float().cpu().numpy()
            f_all = out["forces"].float().cpu().numpy() if args.forces else None
            # The tap sees the model's own flat atom list, which is now exactly our real
            # atoms (no padded slots are sent at all); make_nbmat still appends one padding
            # row, so the captured tensor is (n_real,) or (n_real + 1,).
            sel_np = sel.cpu().numpy()
            n_real = int(sel_np.sum())
            e_atom = tap.value.float().cpu().numpy() if tap.value is not None else None
            if e_atom is not None:
                flat = e_atom.reshape(-1)
                if flat.size == n_real + 1:
                    flat = flat[:n_real]
                elif flat.size != n_real:
                    nonlocal_warn[0] = (f"unexpected atomic-energy layout: got {flat.size}, "
                                        f"expected {n_real} or {n_real + 1}; "
                                        f"atomic_energy will be omitted")
                    flat = None
                if flat is None:
                    e_atom = None
                else:
                    grid = np.zeros(len(batch) * width, dtype=np.float32)
                    grid[sel_np] = flat
                    e_atom = grid.reshape(len(batch), width)
                # Consistency check, once per run. sum(atomic) != total_energy by ~2 eV and
                # that is correct -- outputs.srcoulomb and D3 dispersion are applied AFTER
                # outputs.atomic_sum, so atomic_energy is the local MLP+shift part only.
                if e_atom is not None and not energy_checked[0]:
                    energy_checked[0] = True
                    e_gap = float(np.abs(e_atom.sum(1) - e_tot).mean())
                    bar.write(f"[aimnet2] atomic energies: {n_real} real atoms, no padded slots "
                              f"sent to the model; mean |sum(atomic) - total| = {e_gap:.2f} eV "
                              f"= srcoulomb + D3, expected)")
            for row, i in enumerate(batch):
                n = int(natoms[i])
                out_charges[i] = q[row, :n].astype(np.float32)
                out_total[i] = float(e_tot[row])
                if e_atom is not None:
                    out_energies[i] = e_atom[row, :n].astype(np.float32)
                if f_all is not None:
                    out_forces[i] = f_all[row, :n].astype(np.float32)
            bar.update(len(batch))

        budget = args.max_atoms_per_batch
        for i in keep:
            prospective = (len(batch) + 1) * max([int(natoms[j]) for j in batch] + [int(natoms[i])])
            if batch and prospective > budget:
                flush(batch)
                batch = []
            batch.append(i)
        flush(batch)

        order = sorted(out_charges)
        out_natoms = np.array([natoms[i] for i in order], dtype=np.int32)
        out_offset = np.zeros(len(order) + 1, dtype=np.int64)
        out_offset[1:] = np.cumsum(out_natoms)
        tmp = out_path.with_name(out_path.name + ".tmp")
        with tmp.open("wb") as handle:
            np.savez_compressed(
                handle,
                smiles=np.array([smiles[i] for i in order], dtype=object),
                natoms=out_natoms,
                offset=out_offset,
                charges=np.concatenate([out_charges[i] for i in order]) if order else np.zeros(0, np.float32),
                atomic_energy=(np.concatenate([out_energies[i] for i in order])
                               if order and out_energies else np.zeros(0, np.float32)),
                numbers=np.concatenate([numbers_all[int(offset[i]):int(offset[i + 1])] for i in order])
                        if order else np.zeros(0, np.int32),
                total_energy=np.array([out_total[i] for i in order], dtype=np.float64),
                formal_charge=np.array([charge_all[i] for i in order], dtype=np.int32),
                status=np.array([status[i] for i in order], dtype=object),
                **(
                    {
                        "forces": np.concatenate([out_forces[i] for i in order]),
                        "max_force": np.array(
                            [float(np.linalg.norm(out_forces[i], axis=1).max()) for i in order],
                            dtype=np.float32),
                        "rms_force": np.array(
                            [float(np.sqrt((out_forces[i] ** 2).sum(axis=1).mean())) for i in order],
                            dtype=np.float32),
                    }
                    if out_forces else {}
                ),
                **(
                    {
                        "relaxed_coords": np.concatenate([out_coords[i] for i in order]),
                        "relax_converged": np.array([relax_info[i][0] for i in order], dtype=bool),
                        "relax_steps": np.array([relax_info[i][1] for i in order], dtype=np.int32),
                        "relax_rmsd": np.array([relax_info[i][2] for i in order], dtype=np.float32),
                        "energy_initial": np.array([relax_info[i][3] for i in order], dtype=np.float64),
                        "energy_relaxed": np.array([relax_info[i][4] for i in order], dtype=np.float64),
                        "strain_energy": np.array(
                            [relax_info[i][3] - relax_info[i][4] for i in order], dtype=np.float64),
                        "max_force_initial": np.array([relax_info[i][5] for i in order], dtype=np.float32),
                        "max_force_relaxed": np.array([relax_info[i][6] for i in order], dtype=np.float32),
                    }
                    if relax_info else {}
                ),
            )
        tmp.replace(out_path)

        n_done += len(order)
        elapsed = time.monotonic() - t_start
        bar.set_postfix(shard=path.name, atomE="yes" if out_energies else "NO")
        bar.write(json.dumps({"shard": path.name, "molecules": len(order), "cumulative": n_done,
                              "elapsed_s": round(elapsed, 1),
                              "mol_per_s": round(n_done / max(elapsed, 1e-9), 1),
                              "atomic_energy_captured": bool(out_energies)}))

    bar.close()
    if nonlocal_warn[0]:
        print(f"[aimnet2] WARNING: {nonlocal_warn[0]}", flush=True)
    if nonfinite[0]:
        print(f"[aimnet2] WARNING: {nonfinite[0]} molecule(s) relaxed to a non-finite geometry "
              f"and are marked relax_converged=False -- investigate before using them",
              flush=True)
    if unsupported:
        up = args.out_dir / "unsupported_elements.json"
        prev = json.loads(up.read_text()) if up.exists() else []
        seen = {r["smiles"] for r in prev}
        prev += [r for r in unsupported if r["smiles"] not in seen]
        up.write_text(json.dumps(prev, indent=1))
        zc: dict[int, int] = {}
        for r in unsupported:
            for e in r["elements"]:
                zc[e] = zc.get(e, 0) + 1
        print(f"[aimnet2] skipped {len(unsupported)} molecules with out-of-set elements "
              f"{dict(sorted(zc.items()))} -> {up}", flush=True)
    print(f"[aimnet2] DONE {n_done} molecules in {(time.monotonic()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
