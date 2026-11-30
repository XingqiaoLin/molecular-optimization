# AIMNet2 pipeline

3D features for MuMOInstruct source molecules, and the training arm that consumes them
(Task 4b). Result: **null** — see `docs/PROJECT_PLAN.md` §4.3.

Environment is **`aimnet2_csp`**, not the training env, for everything except
`train_sft_aimnet2.sh`:

    /home/jarret/miniconda3/envs/aimnet2_csp/bin/python

| file | what it does |
| --- | --- |
| `gen_conformers.py` | RDKit ETKDG + MMFF conformers for every unique source SMILES. CPU. |
| `aimnet2_features.py` | Batched AIMNet2 relaxation + per-atom charges and energies. GPU, shardable with `--rank`/`--world`. |
| `make_aimnet2_dataset.py` | Injects a per-heavy-atom feature line into the prompts. Asserts the element sequence matches, so a misalignment cannot pass silently. |
| `train_sft_aimnet2.sh` | SFT on the augmented data. Every hyperparameter matches `../train_sft.sh`. |
| `relax_tests/` | One-off validation of the batched optimizers against serial ASE. Not part of the pipeline. |

Run paths are relative to the repo root, e.g.
`python scripts/aimnet2/make_aimnet2_dataset.py --help`.
