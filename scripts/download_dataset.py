#!/usr/bin/env python3
"""Download COBB2035-Final/molecular-optimization dataset from Hugging Face Hub,
extract image tar shards, materialize local JSONLs with absolute image paths,
and verify split row counts and extracted PNGs."""
from __future__ import annotations

import argparse
import gzip
import inspect
import json
import os
from pathlib import Path
import tarfile
import time

from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError

DEFAULT_REPO = "COBB2035-Final/molecular-optimization"


def safe_extract(tf: tarfile.TarFile, dest: Path) -> None:
    if "filter" in inspect.signature(tf.extractall).parameters:
        tf.extractall(path=dest, filter="data")
    else:
        tf.extractall(path=dest)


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


def verify_split(jsonl_path: Path, expected_rows: int | None = None, sample_check: int = 50) -> int:
    count = 0
    checked_imgs = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            count += 1
            if checked_imgs < sample_check or (count % 10000 == 0):
                row = json.loads(line)
                for p in row["images"]:
                    if not Path(p).is_file():
                        raise FileNotFoundError(f"Missing image referenced in {jsonl_path.name} row {count}: {p}")
                checked_imgs += 1
    if expected_rows is not None and count != expected_rows:
        raise ValueError(f"{jsonl_path.name} row count mismatch: got {count}, expected {expected_rows}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO, help="Hugging Face dataset repo ID")
    parser.add_argument("--out-dir", type=Path, default=Path("./data"), help="Output directory")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN") or None, help="HF token (or use `hf auth login`)")
    parser.add_argument("--skip-extract", action="store_true", help="Skip tar extraction if images/ already exists")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = args.out_dir.resolve()
    raw_dir = out_dir / "_hf_download"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Downloading {args.repo_id} -> {raw_dir} ...", flush=True)
    try:
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            local_dir=str(raw_dir),
            token=args.token,
        )
    except HfHubHTTPError as e:
        raise SystemExit(
            f"Failed to download {args.repo_id} ({e}).\n"
            f"If this is a private dataset, run `hf auth login` (or `huggingface-cli login`) "
            f"or pass `--token <HF_TOKEN>` with access to {args.repo_id}."
        ) from e

    manifest = json.loads((raw_dir / "manifest.json").read_text())

    if not args.skip_extract:
        print(f"[2/4] Extracting {len(manifest['image_tar_shards'])} image tar shards into {out_dir} ...", flush=True)
        for shard_name in manifest["image_tar_shards"]:
            tar_path = raw_dir / shard_name
            with tarfile.open(tar_path, "r") as tf:
                safe_extract(tf, out_dir)
            print(f"  extracted {shard_name}", flush=True)
    else:
        print("[2/4] Skipping tar extraction (--skip-extract)", flush=True)

    print("[3/4] Rewriting JSONL splits with local absolute image paths ...", flush=True)
    expected = manifest.get("counts", {})
    written_splits = []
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
        written_splits.append((dst_p, expected.get(dst_name)))
        print(f"  wrote {dst_p} ({n:,} rows)", flush=True)

    print("[4/4] Verifying row counts and extracted images ...", flush=True)
    for dst_p, exp_n in written_splits:
        n = verify_split(dst_p, expected_rows=exp_n)
        print(f"  verified {dst_p.name}: {n:,} rows OK", flush=True)

    print(f"[DONE] Dataset ready in {out_dir} (elapsed {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
