# No-image training arm (Task 4d)

Tests whether the depiction contributed during **training**, which the blank-image ablation
(`docs/PROJECT_PLAN.md` §4.1) structurally cannot: blanking the image at inference leaves any
benefit already baked into the weights.

| file | what it does |
| --- | --- |
| `make_noimage_dataset.py` | Drops the `images` field and the `<image>` line. Every other character is unchanged — see the docstring for why the "shown in the image" phrase deliberately stays. |
| `train_sft_noimage.sh` | SFT on the no-image data. Every hyperparameter matches `../train_sft.sh`. |

Evaluate with `../infer_beam20.py --image-mode none` against a no-image test set. That mode is
**not** interchangeable with `--image-mode blank`: blank still spends ~97 image tokens per row,
none spends zero.

    python scripts/noimage/make_noimage_dataset.py \
      --in-file  /data/jarret/molecular_optimization/train.jsonl \
      --out-file /data/jarret/molecular_optimization/noimage_data/train.jsonl
    bash scripts/noimage/train_sft_noimage.sh
