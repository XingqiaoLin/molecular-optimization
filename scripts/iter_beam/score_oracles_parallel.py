#!/usr/bin/env python3
"""Incremental calibrated oracle cache builder using official scripts/mumo_property_oracles.py.
Runs N worker subprocesses (on CPU or round-robin GPUs) and merges into ONE unified JSON cache.
Only collects source_smiles from --data rows matching --tasks (default: 5 IND seen rows) plus all
predictions_*.jsonl inside --predictions directories (supports nested/explicit dirs).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

REPO_SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_SCRIPTS))

IND_TASKS = {
    "bbbp+drd2+plogp",
    "bbbp+drd2+qed",
    "bbbp+plogp+qed",
    "drd2+plogp+qed",
    "bbbp+drd2+plogp+qed",
}


def run_worker(args):
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    from mumo_property_oracles import MuMOOracles
    import torch
    torch.set_num_threads(args.threads_per_worker)
    smiles = json.loads(args.shard_in.read_text())
    model = MuMOOracles(gellmo_dir=args.gellmo_dir)
    out = {}
    t0 = time.monotonic()
    for start in range(0, len(smiles), args.batch_size):
        chunk = smiles[start : start + args.batch_size]
        out.update(model.predict(chunk))
        done = min(start + len(chunk), len(smiles))
        if done % (args.batch_size * 5) == 0 or done == len(smiles):
            print(json.dumps({"worker": args.worker_id, "done": done, "total": len(smiles),
                              "sec": round(time.monotonic() - t0, 1)}), flush=True)
    args.shard_out.write_text(json.dumps(out, allow_nan=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--shard-in", type=Path)
    ap.add_argument("--shard-out", type=Path)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    ap.add_argument("--gellmo-dir", type=Path, required=True)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--predictions", type=Path, nargs="*", default=[])
    ap.add_argument("--output", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gpus", type=str, default="", help="Comma-separated GPU IDs, or empty for CPU")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--setting", default="seen")
    args = ap.parse_args()

    if args.worker:
        run_worker(args)
        return

    from mumo_property_oracles import MuMOOracles, canonical_smiles, extract_smiles, oracle_metadata

    t0 = time.monotonic()
    metadata = oracle_metadata(gellmo_dir=args.gellmo_dir)
    values = {}
    calibration = None
    if args.output.exists():
        prev = json.loads(args.output.read_text())
        if prev.get("metadata") != metadata:
            raise RuntimeError(f"Metadata mismatch vs existing cache {args.output}!")
        values.update(prev.get("values", {}))
        calibration = prev.get("calibration")
        print(f"Loaded {len(values):,} cached SMILES from {args.output}", flush=True)

    if not calibration or not calibration.get("pass"):
        print("Running official 64-molecule GeLLMO calibration...", flush=True)
        m0 = MuMOOracles(gellmo_dir=args.gellmo_dir)
        calibration = m0.calibrate()
        if not calibration["pass"]:
            raise RuntimeError(f"Calibration FAILED: {calibration}")
        print("Calibration PASSED:", json.dumps(calibration), flush=True)
        del m0

    wanted = set()
    with args.data.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("task") in IND_TASKS and (args.setting == "both" or r.get("instr_setting") == args.setting):
                c = canonical_smiles(r["source_smiles"])
                if c:
                    wanted.add(c)
    for d in args.predictions:
        for fp in sorted(d.glob("predictions_*.jsonl")):
            with fp.open() as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    p = r.get("prediction", "")
                    if p:
                        c = extract_smiles(p)
                        if c:
                            wanted.add(c)

    pending = sorted(s for s in wanted if s not in values)
    print(f"Total wanted unique canonical SMILES: {len(wanted):,} | already cached: {len(values):,} | pending: {len(pending):,}", flush=True)

    if pending:
        gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
        n_w = min(args.workers, len(pending))
        shards = [pending[i::n_w] for i in range(n_w)]
        with tempfile.TemporaryDirectory(prefix="mumo_orc_") as td:
            tdp = Path(td)
            procs = []
            for wi, sh in enumerate(shards):
                sin = tdp / f"in_{wi}.json"
                sout = tdp / f"out_{wi}.json"
                sin.write_text(json.dumps(sh))
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = gpu_list[wi % len(gpu_list)] if gpu_list else ""
                env["OMP_NUM_THREADS"] = str(args.threads_per_worker)
                env["MKL_NUM_THREADS"] = str(args.threads_per_worker)
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--worker", "--worker-id", str(wi),
                    "--shard-in", str(sin), "--shard-out", str(sout),
                    "--gellmo-dir", str(args.gellmo_dir),
                    "--batch-size", str(args.batch_size),
                    "--threads-per-worker", str(args.threads_per_worker),
                ]
                procs.append((wi, sout, subprocess.Popen(cmd, env=env)))
            fail = 0
            for wi, sout, p in procs:
                rc = p.wait()
                if rc != 0:
                    print(f"ERROR: worker {wi} exited {rc}", flush=True)
                    fail = 1
            if fail:
                raise SystemExit(1)
            for wi, sout, _ in procs:
                values.update(json.loads(sout.read_text()))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"metadata": metadata, "calibration": calibration, "values": values}, allow_nan=False))
    tmp.replace(args.output)
    print(f"DONE: saved {len(values):,} unique SMILES to {args.output} in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
