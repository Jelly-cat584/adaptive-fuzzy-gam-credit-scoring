"""Checkpointed v3 main experiment runner (M0: gmsc).

Differences from ``run_experiments_v2.py`` (numerics are untouched):

* one atomic checkpoint per (dataset, seed, fold) written by the worker that
  computed it, so a killed batch never loses completed splits;
* every checkpoint carries a SHA-256 protocol fingerprint (input bytes, split
  indices, preprocessing, estimator config, implementation sources);
* resuming skips only complete checkpoints with a matching fingerprint;
* per-model runtimes and full validation/test scores are stored for the v3
  delivery interface (``runs.csv``, ``predictions/*.npz``);
* training curves are recorded for seed=0/fold=0 (diagnostic only).

Usage (production)::

    set PYTHONPATH=src_v2
    python src_v2/run_experiments_v3.py --datasets gmsc --jobs 10

Interruption test::

    python src_v2/run_experiments_v3.py --datasets australian --seeds 0 \
        --folds 0 1 --jobs 1 --pre-dispatch 1 --stop-after 1 \
        --allow-archived-rerun
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np
from joblib import Parallel, delayed

from config import DATASETS, FOLDS, SEEDS
from protocol_v3 import (ARCHIVED_MAIN, MODELS, RES_V3, atomic_json_dump,
                         inspect_checkpoint, main_ckpt_path, utc_now,
                         write_checkpoint, write_progress, task_fingerprint)
from run_experiments_v2 import run_one


def _model_problems(res: dict):
    missing = [m for m in MODELS if not isinstance(res.get(m), dict)]
    errors = []
    for m in MODELS:
        d = res.get(m)
        if isinstance(d, dict) and "error" in d:
            errors.append(f"{m}: {str(d['error'])[:160]}")
    return missing, errors


def run_main_task(ds: str, seed: int, fold: int, fp: dict,
                  save_scores: bool, record_curve: bool,
                  max_attempts: int = 2) -> dict:
    path = main_ckpt_path(ds, seed, fold)
    key = f"{ds}/s{seed}/f{fold}"
    info = inspect_checkpoint(path, fp["digest"])
    if info["status"] == "ok":
        return {"key": key, "status": "skip", "path": path,
                "runtime_s": info["payload"].get("runtime_s")}
    if info["status"] == "error" and info["attempts"] >= max_attempts:
        return {"key": key, "status": "error_kept", "path": path,
                "error": info["payload"].get("error", "")[:200]}
    attempt = int(info.get("attempts", 0)) + 1
    t0 = time.time()
    try:
        res = run_one(ds, seed, fold, save_scores=save_scores,
                      record_curve=record_curve)
        missing, errors = _model_problems(res)
        status = "ok" if not missing and not errors else "error"
        err = None
        if status == "error":
            parts = []
            if missing:
                parts.append("missing models: " + ",".join(missing))
            if errors:
                parts.append("; ".join(errors[:3]))
            err = " | ".join(parts)[:1500]
        write_checkpoint(path, fp, status, result=res, error=err,
                         attempts=attempt, runtime_s=time.time() - t0,
                         extra={"key": key})
        return {"key": key, "status": status, "path": path,
                "runtime_s": round(time.time() - t0, 1), "error": err}
    except BaseException as exc:  # record even MemoryError so the batch lives on
        err = f"{type(exc).__name__}: {exc}"[:1500]
        try:
            write_checkpoint(path, fp, "error", result=None, error=err,
                             attempts=attempt, runtime_s=time.time() - t0,
                             extra={"key": key})
        except Exception:
            pass
        return {"key": key, "status": "error", "path": path,
                "runtime_s": round(time.time() - t0, 1), "error": err}


def assemble(ds: str) -> dict:
    rows, missing, errors = [], [], []
    for seed in SEEDS:
        for fold in FOLDS:
            path = main_ckpt_path(ds, seed, fold)
            payload = None
            try:
                with open(path, "rb") as fh:
                    payload = pickle.load(fh)
            except Exception:
                pass
            if not isinstance(payload, dict) or payload.get("status") != "ok":
                missing.append([seed, fold])
                if isinstance(payload, dict):
                    errors.append({"seed": seed, "fold": fold,
                                   "error": payload.get("error")})
                continue
            rows.append(payload["result"])
    out = os.path.join(RES_V3, f"main_{ds}_v3.pkl")
    os.makedirs(RES_V3, exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rows, fh)
    os.replace(tmp, out)
    summary = {"dataset": ds, "rows": len(rows),
               "expected": len(SEEDS) * len(FOLDS),
               "missing": missing, "errors": errors,
               "assembled": out, "timestamp": utc_now()}
    atomic_json_dump(summary, os.path.join(
        RES_V3, f"main_{ds}_v3.status.json"))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["gmsc"])
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--folds", nargs="*", type=int, default=FOLDS)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--pre-dispatch", default=None,
                    help="joblib pre_dispatch; use 1 for interruption tests")
    ap.add_argument("--stop-after", type=int, default=0,
                    help="exit after N finished tasks (interruption test)")
    ap.add_argument("--no-save-scores", action="store_true")
    ap.add_argument("--curves", default="seed0fold0",
                    choices=["seed0fold0", "all", "none"])
    ap.add_argument("--backend", default="loky",
                    choices=["loky", "sequential"],
                    help="sequential backend is for deterministic tests")
    ap.add_argument("--allow-archived-rerun", action="store_true",
                    help="permit recomputing an archived dataset (tests only)")
    args = ap.parse_args()

    blocked = [d for d in args.datasets
               if d in ARCHIVED_MAIN and not args.allow_archived_rerun]
    if blocked:
        raise SystemExit(
            "refusing to recompute archived datasets "
            f"{blocked}; they are reused read-only from results_v2 "
            "(pass --allow-archived-rerun only for a deliberate protocol change)")
    if not args.datasets:
        raise SystemExit("no datasets requested")

    os.makedirs(os.path.join(RES_V3, "logs"), exist_ok=True)
    tasks = [(d, s, f) for d in args.datasets for s in args.seeds
             for f in args.folds]
    print(f"[v3-main] {len(tasks)} tasks, jobs={args.jobs}, "
          f"fingerprinting...", flush=True)
    fps = {}
    for (d, s, f) in tasks:
        fps[(d, s, f)] = task_fingerprint(d, s, f)
    digests = {k: v["digest"][:12] for k, v in fps.items()}
    print(f"[v3-main] fingerprint digests (12 chars): "
          f"{sorted(set(digests.values()))}", flush=True)
    atomic_json_dump(
        {"created": utc_now(), "tasks": len(tasks), "jobs": args.jobs,
         "datasets": args.datasets, "seeds": args.seeds, "folds": args.folds,
         "fingerprints": {f"{k[0]}/s{k[1]}/f{k[2]}": v
                          for k, v in digests.items()}},
        os.path.join(RES_V3, "logs", "main_run_config.json"))

    t_start = time.time()
    done = {"ok": 0, "skip": 0, "error": 0, "error_kept": 0}
    results = []

    def handle(res):
        results.append(res)
        done[res["status"]] = done.get(res["status"], 0) + 1
        n_finished = len(results)
        elapsed = time.time() - t_start
        write_progress("main", {
            "finished": n_finished, "total": len(tasks), "counts": done,
            "elapsed_s": round(elapsed, 1),
            "last": res["key"], "last_status": res["status"],
            "last_runtime_s": res.get("runtime_s"),
        })
        print(f"[v3-main] {n_finished}/{len(tasks)} {res['key']} "
              f"{res['status']} ({elapsed/60:.1f} min) "
              f"counts={done}", flush=True)
        if args.stop_after and n_finished >= args.stop_after:
            print(f"[v3-main] simulated interruption after {n_finished} "
                  f"tasks", flush=True)
            raise SystemExit(3)

    if args.backend == "sequential":
        for (d, s, f) in tasks:
            handle(run_main_task(
                d, s, f, fps[(d, s, f)],
                save_scores=not args.no_save_scores,
                record_curve=(args.curves == "all" or
                              (args.curves == "seed0fold0" and s == 0 and f == 0)),
                max_attempts=args.max_attempts))
    else:
        gen = Parallel(n_jobs=args.jobs, return_as="generator", batch_size=1,
                       verbose=10,
                       pre_dispatch=args.pre_dispatch or "2*n_jobs")(
            delayed(run_main_task)(
                d, s, f, fps[(d, s, f)],
                save_scores=not args.no_save_scores,
                record_curve=(args.curves == "all" or
                              (args.curves == "seed0fold0" and s == 0 and f == 0)),
                max_attempts=args.max_attempts)
            for (d, s, f) in tasks)
        for res in gen:
            handle(res)

    summaries = [assemble(d) for d in args.datasets]
    total_errors = sum(len(s["errors"]) for s in summaries)
    total_missing = sum(len(s["missing"]) for s in summaries)
    print(f"[v3-main] DONE in {(time.time()-t_start)/60:.1f} min: "
          f"{summaries}", flush=True)
    if total_errors or total_missing:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
