#!/usr/bin/env python3
"""Download Xingqiao-2002/MuMOInstruct-Image-SMILES-Opt from Hugging Face Hub,
extract image tar shards, and materialize local JSONLs ready for ms-swift SFT & inference."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import tarfile
import time

from huggingface_hub import snapshot_download

DEFAULT_REPO = "Xingqiao-2002/MuMOInstruct-Image-SMILES-Opt"


def rewrite_jsonl(src_path: Path, dst_path: Path, data_root: Path, is_gz: bool) -> int:
    opener = (lambda p: gzip.open(p, "rt", encoding="utf-8")) if is_gz else (lambda p: p.open("r", encoding="utf-8"))
    count = 0
    with opener(src_path) as fin, dst_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            row["images"] = [str((data_root / rel).resolve()) for rel in row["images"]]
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO, help="Hugging Face dataset repo ID")
    parser.add_argument("--out-dir", type=Path, default=Path("./data"), help="Output directory")
    parser.add_argument("--skip-extract", action="store_true", help="Skip tar extraction if images/ already exists")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = args.out_dir.resolve()
    raw_dir = out_dir / "_hf_download"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Downloading {args.repo_id} -> {raw_dir} ...", flush=True)
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(raw_dir),
    )

    manifest = json.loads((raw_dir / "manifest.json").read_text())

    if not args.skip_extract:
        print(f"[2/3] Extracting {len(manifest['image_tar_shards'])} image tar shards into {out_dir} ...", flush=True)
        for shard_name in manifest["image_tar_shards"]:
            tar_path = raw_dir / shard_name
            with tarfile.open(tar_path, "r") as tf:
                tf.extractall(path=out_dir)
            print(f"  extracted {shard_name}", flush=True)
    else:
        print("[2/3] Skipping tar extraction (--skip-extract)", flush=True)

    print("[3/3] Rewriting JSONL splits with local absolute image paths ...", flush=True)
    for src_name, dst_name, is_gz in (
        ("train.jsonl.gz", "train.jsonl", True),
        ("valid.jsonl.gz", "valid.jsonl", True),
        ("valid_2048.jsonl", "valid_2048.jsonl", False),
        ("test.jsonl.gz", "test.jsonl", True),
    ):
        src_p = raw_dir / src_name
        if not src_p.exists():
            continue
        dst_p = out_dir / dst_name
        n = rewrite_jsonl(src_p, dst_p, out_dir, is_gz=is_gz)
        print(f"  wrote {dst_p} ({n:,} rows)", flush=True)

    # Sanity check first image path in train.jsonl
    first = json.loads((out_dir / "train.jsonl").open().readline())
    img0 = Path(first["images"][0])
    if not img0.exists():
        raise FileNotFoundError(f"Expected extracted image missing: {img0}")
    print(f"[DONE] Dataset ready in {out_dir} (elapsed {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
