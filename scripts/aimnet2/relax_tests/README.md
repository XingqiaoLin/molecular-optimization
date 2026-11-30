# Relaxation validation

One-off checks on the batched AIMNet2 geometry optimizers in `../aimnet2_features.py`.
Neither is part of the production pipeline; both import the optimizers directly and are
meant to be run by hand when that file changes.

| script | what it checks |
| --- | --- |
| `compare_relax.py` | Batched `lbfgs` and `fire` against the serial ASE reference on the first N molecules of a conformer shard. Establishes that the batched optimizers are trustworthy at all. |
| `validate_padfix.py` | The 2026-11-27 zero-padding fix, on the molecules it had corrupted. Rebuilds a batch at the width that produced the NaN and compares against serial ASE, with size-matched sound molecules as controls. Reads the pre-fix output in `aimnet2_feats_relaxed/` to find the broken molecules, so it only works while that output is present. |

Both need the `aimnet2_csp` environment:

```bash
CUDA_VISIBLE_DEVICES=0 /home/jarret/miniconda3/envs/aimnet2_csp/bin/python \
  scripts/aimnet2/relax_tests/compare_relax.py --conf-dir /data/jarret/molecular_optimization/conformers --n 200
```
