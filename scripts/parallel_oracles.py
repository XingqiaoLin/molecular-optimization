#!/usr/bin/env python3
"""Multi-GPU parallel driver around scripts/mumo_property_oracles.py (e.g., 4 GPUs x 4 workers)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def run_worker(args: argparse.Namespace) -> None:
    from mumo_property_oracles import MuMOOracles

    smiles = json.loads(args.shard_in.read_text())
    model = MuMOOracles(gellmo_dir=args.gellmo_dir)
    calibration = model.calibrate()
    if not calibration["pass"]:
        raise RuntimeError(f"worker {args.worker_id} calibration failed: {calibration}")

    out: dict[str, dict[str, float]] = {}
    started = time.monotonic()
    for start in range(0, len(smiles), args.batch_size):
        chunk = smiles[start : start + args.batch_size]
        out.update(model.predict(chunk))
        done = min(start + len(chunk), len(smiles))
        if done % (args.batch_size * 4) == 0 or done == len(smiles):
            print(
                json.dumps(
                    {
                        "worker": args.worker_id,
                        "done": done,
                        "total": len(smiles),
                        "elapsed_s": round(time.monotonic() - started, 1),
                    }
                ),
                flush=True,
            )

    tmp = args.shard_out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"calibration": calibration, "values": out}, allow_nan=False))
    tmp.replace(args.shard_out)


def run_coordinator(args: argparse.Namespace) -> None:
    from mumo_property_oracles import MuMOOracles, canonical_smiles, extract_smiles, oracle_metadata

    metadata = oracle_metadata(gellmo_dir=args.gellmo_dir)
    values: dict[str, dict[str, float]] = {}
    if args.output.exists():
        previous = json.loads(args.output.read_text())
        if previous.get("metadata") == metadata:
            values.update(previous.get("values", {}))

    wanted: set[str | None] = set()
    with args.data.open() as f:
        for line in f:
            row = json.loads(line)
            if row["task_family"] == "optimize":
                wanted.add(canonical_smiles(row["source_smiles"]))
    for pred_dir in args.predictions:
        for path in sorted(pred_dir.glob("predictions_*.jsonl")):
            with path.open() as f:
                for line in f:
                    row = json.loads(line)
                    if row["task_family"] == "optimize":
                        wanted.add(extract_smiles(row["prediction"]))
    wanted.discard(None)

    pending = sorted(s for s in wanted if s not in values)
    print(f"[parallel_oracles] cached={len(values)} wanted={len(wanted)} pending={len(pending)}", flush=True)

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        raise ValueError("empty --gpus")

    calibration = None
    if pending:
        with tempfile.TemporaryDirectory(prefix="mumo_oracle_shards_") as tmpdir:
            tmp_path = Path(tmpdir)
            procs: list[tuple[int, subprocess.Popen, Path]] = []
            num_workers = min(args.workers, len(pending))
            for wid in range(num_workers):
                shard = pending[wid::num_workers]
                shard_in = tmp_path / f"shard_{wid}_in.json"
                shard_out = tmp_path / f"shard_{wid}_out.json"
                shard_in.write_text(json.dumps(shard))
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = gpus[wid % len(gpus)]
                env["OMP_NUM_THREADS"] = "4"
                env["MKL_NUM_THREADS"] = "4"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--worker-id",
                    str(wid),
                    "--batch-size",
                    str(args.batch_size),
                    "--shard-in",
                    str(shard_in),
                    "--shard-out",
                    str(shard_out),
                ]
                if args.gellmo_dir is not None:
                    cmd.extend(["--gellmo-dir", str(args.gellmo_dir)])
                proc = subprocess.Popen(cmd, env=env)
                procs.append((wid, proc, shard_out))

            for wid, proc, shard_out in procs:
                ret = proc.wait()
                if ret != 0:
                    for _, other, _ in procs:
                        if other.poll() is None:
                            other.terminate()
                    raise RuntimeError(f"worker {wid} failed with exit code {ret}")
                payload = json.loads(shard_out.read_text())
                if calibration is None:
                    calibration = payload["calibration"]
                values.update(payload["values"])
    else:
        calibration = MuMOOracles(gellmo_dir=args.gellmo_dir).calibrate()
        if not calibration["pass"]:
            raise RuntimeError(f"calibration failed: {calibration}")

    payload = {"metadata": metadata, "calibration": calibration, "values": values}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"calibration": calibration, "molecules": len(values), "output": str(args.output)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gellmo-dir", type=Path, default=None, help="Path to cloned ninglab/GeLLMO repo")
    parser.add_argument("--data", type=Path, help="Prepared test.jsonl path")
    parser.add_argument("--predictions", type=Path, nargs="*", default=[], help="Prediction shard directories")
    parser.add_argument("--output", type=Path, help="Output oracle JSON cache path")
    parser.add_argument("--workers", type=int, default=16, help="Total parallel oracle workers")
    parser.add_argument("--gpus", type=str, default="0,1,2,3", help="Comma-separated GPU IDs")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--shard-in", type=Path)
    parser.add_argument("--shard-out", type=Path)
    args = parser.parse_args()

    if args.worker:
        run_worker(args)
    else:
        if not args.data or not args.output:
            parser.error("--data and --output are required in coordinator mode")
        run_coordinator(args)


if __name__ == "__main__":
    main()
