"""Run V3-A / V3-B arms with per-task atomic checkpoints.

Each task is one (arm, dataset, seed, fold); the checkpoint carries the arm
fingerprint (M0 task fingerprint + V3 arm source/config hashes).  V3-B first
selects K/lambda/rank on the training fold with a single base learner under the
pre-registered one-standard-error rule, then fits the final 10-learner ensemble.
"""
from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score

from arms_v3 import (ARM_MODELS, arm_ckpt_path, arm_fingerprint,
                     arm_row_path)
from config import DATASETS, FOLDS, SEEDS
from data_v2 import make_splits
from field_dictionary_v3 import categorical_indices, dataset_spec
from models_v2 import metrics, tune_threshold
from protocol_v3 import (RES_V3, atomic_json_dump, inspect_checkpoint,
                         utc_now, write_checkpoint, write_progress)
from v3_lib import FuzzyEnsembleV3, select_v3b


def _evaluate(ens, Xv, yv, Xte, yte):
    s_te = np.asarray(ens.predict_score(Xte), float)
    s_val = np.asarray(ens.predict_score(Xv), float)
    tau = float(ens.tau_)
    dflt = metrics(yte, s_te, 0.5)
    tuned = metrics(yte, s_te, tau)
    return {
        "AUC": float(dflt["AUC"]),
        "ap": float(average_precision_score(yte, s_te)),
        "default": dflt, "tuned": tuned, "val_tau": tau,
        "score_val": s_val.tolist(), "score_test": s_te.tolist(),
        "n_epochs": int(getattr(ens.models_[0], "epochs", 0)),
        "n_sweeps": int(len(getattr(
            ens.models_[0], "history_", {"sweep": []}).get("sweep", []))),
    }


def run_arm_task(arm: str, ds: str, seed: int, fold: int, fp: dict,
                 save_scores: bool = True, record_curve: bool = False,
                 max_attempts: int = 2) -> dict:
    key = f"{arm}/{ds}/s{seed}/f{fold}"
    path = arm_ckpt_path(arm, ds, seed, fold)
    info = inspect_checkpoint(path, fp["digest"])
    if info["status"] == "ok":
        return {"key": key, "status": "skip", "path": path}
    if info["status"] == "error" and info["attempts"] >= max_attempts:
        return {"key": key, "status": "error_kept", "path": path,
                "error": info.get("payload", {}).get("error", "")[:200]}
    attempt = int(info.get("attempts", 0)) + 1
    t0 = time.time()
    try:
        Xtr, ytr, Xv, yv, Xte, yte, _ = list(make_splits(ds, seed))[fold]
        ens_seed = seed * 100 + fold
        t_sel = 0.0
        if arm == "A":
            cfg = {"kind": "categorical", "selected_K": 5}
            ens = FuzzyEnsembleV3(
                "A", k=10, seed=ens_seed,
                categorical_idx=categorical_indices(ds),
                record_curve=record_curve)
            ens.fit(Xtr, ytr, Xv, yv)
            cfg.update({"lam": float(ens.lam_),
                        "used_K": int(ens.n_knots),
                        "categorical_names": list(
                            dataset_spec(ds)["categorical_names"]),
                        "categorical_idx": [int(j) for j in
                                            categorical_indices(ds)]})
        elif arm == "B":
            t1 = time.time()
            cfg = select_v3b(Xtr, ytr, Xv, yv, seed=ens_seed)
            t_sel = time.time() - t1
            cfg["selected_K"] = int(cfg.get("K") or 0)
            if cfg["kind"] == "linear":
                ens = FuzzyEnsembleV3("B", k=10, seed=ens_seed,
                                      exact_linear=True,
                                      record_curve=record_curve)
            else:
                ens = FuzzyEnsembleV3(
                    "B", k=10, seed=ens_seed, lam=float(cfg["lam"]),
                    n_knots=int(cfg["K"]),
                    rank_caps={int(j): int(r) for j, r in
                               cfg["rank_caps"].items()},
                    exact_linear=False, record_curve=record_curve)
            ens.fit(Xtr, ytr, Xv, yv)
            cfg["used_K"] = (int(ens.n_knots)
                             if cfg["kind"] == "gam" else 0)
        else:
            raise ValueError(arm)
        rec = _evaluate(ens, Xv, yv, Xte, yte)
        rec["n_knots"] = int(getattr(ens, "n_knots", 0)) \
            if arm == "A" else int(cfg.get("used_K", 0))
        rec["selected_K"] = int(cfg.get("selected_K", 0))
        rec["runtime_s"] = round(time.time() - t0, 3)
        rec["selection_runtime_s"] = round(t_sel, 3)
        if record_curve:
            curve = getattr(ens.models_[0], "curve_", None)
            if curve is None:
                curve = getattr(ens.models_[0], "history", None)
            if curve:
                rec["curve"] = curve
        model_key = "V3A" if arm == "A" else "V3B"
        row = {
            "dataset": ds, "seed": int(seed), "fold": int(fold),
            "n_train": int(len(ytr)), "n_val": int(len(yv)),
            "n_test": int(len(yte)), "arm": arm,
            "arm_config": cfg,
            model_key: rec,
            "score_val_truth": np.asarray(yv).tolist() if save_scores else None,
            "score_test_truth": np.asarray(yte).tolist() if save_scores else None,
        }
        write_checkpoint(path, fp, "ok", result=row, attempts=attempt,
                         runtime_s=rec["runtime_s"], extra={"key": key})
        return {"key": key, "status": "ok", "path": path,
                "runtime_s": rec["runtime_s"]}
    except BaseException as exc:
        err = f"{type(exc).__name__}: {exc}"[:1500]
        try:
            write_checkpoint(path, fp, "error", result=None, error=err,
                             attempts=attempt, runtime_s=time.time() - t0,
                             extra={"key": key})
        except Exception:
            pass
        return {"key": key, "status": "error", "path": path,
                "runtime_s": round(time.time() - t0, 1), "error": err}


def assemble(arms, datasets, seeds, folds) -> dict:
    out = {}
    for arm in arms:
        rows, missing, errors = [], [], []
        for ds in datasets:
            for s in seeds:
                for f in folds:
                    path = arm_ckpt_path(arm, ds, s, f)
                    payload = None
                    try:
                        with open(path, "rb") as fh:
                            payload = pickle.load(fh)
                    except Exception:
                        pass
                    if not isinstance(payload, dict) or \
                            payload.get("status") != "ok":
                        missing.append([ds, s, f])
                        if isinstance(payload, dict):
                            errors.append({"dataset": ds, "seed": s,
                                           "fold": f,
                                           "error": payload.get("error")})
                        continue
                    rows.append(payload["result"])
        os.makedirs(os.path.dirname(arm_row_path(arm)), exist_ok=True)
        path = arm_row_path(arm)
        with open(path + ".tmp", "wb") as fh:
            pickle.dump(rows, fh)
        os.replace(path + ".tmp", path)
        summary = {"arm": arm, "rows": len(rows),
                   "expected": len(datasets) * len(seeds) * len(folds),
                   "missing": missing, "errors": errors, "assembled": path,
                   "timestamp": utc_now()}
        atomic_json_dump(summary, os.path.join(
            RES_V3, "arms", f"{arm}_v3.status.json"))
        out[arm] = summary
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=list(ARM_MODELS))
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--folds", nargs="*", type=int, default=FOLDS)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--stop-after", type=int, default=0)
    ap.add_argument("--backend", default="loky",
                    choices=["loky", "sequential"])
    ap.add_argument("--no-save-scores", action="store_true")
    ap.add_argument("--curves", default="seed0fold0",
                    choices=["seed0fold0", "all", "none"])
    args = ap.parse_args()
    os.makedirs(os.path.join(RES_V3, "logs"), exist_ok=True)
    tasks = [(a, d, s, f) for a in args.arms for d in args.datasets
             for s in args.seeds for f in args.folds]
    print(f"[v3-arms] {len(tasks)} tasks, jobs={args.jobs}, "
          f"fingerprinting...", flush=True)
    fps = {(a, d, s, f): arm_fingerprint(a, d, s, f)
           for (a, d, s, f) in tasks}
    atomic_json_dump(
        {"created": utc_now(), "tasks": len(tasks), "jobs": args.jobs,
         "arms": args.arms, "datasets": args.datasets,
         "fingerprints": {f"{a}/{d}/s{s}/f{f}": v["digest"]
                          for (a, d, s, f), v in fps.items()}},
        os.path.join(RES_V3, "logs", "arms_run_config.json"))

    t0 = time.time()
    done = {"ok": 0, "skip": 0, "error": 0, "error_kept": 0}
    results = []

    def handle(res):
        results.append(res)
        done[res["status"]] = done.get(res["status"], 0) + 1
        n = len(results)
        write_progress("arms", {
            "finished": n, "total": len(tasks), "counts": done,
            "elapsed_s": round(time.time() - t0, 1),
            "last": res["key"], "last_status": res["status"]})
        print(f"[v3-arms] {n}/{len(tasks)} {res['key']} {res['status']} "
              f"({(time.time()-t0)/60:.1f} min) counts={done}", flush=True)
        if args.stop_after and n >= args.stop_after:
            raise SystemExit(3)

    def task_args(a, d, s, f):
        return dict(save_scores=not args.no_save_scores,
                    record_curve=(args.curves == "all" or
                                  (args.curves == "seed0fold0" and s == 0 and
                                   f == 0)),
                    max_attempts=args.max_attempts)

    if args.backend == "sequential":
        for (a, d, s, f) in tasks:
            handle(run_arm_task(a, d, s, f, fps[(a, d, s, f)],
                                **task_args(a, d, s, f)))
    else:
        gen = Parallel(n_jobs=args.jobs, return_as="generator", batch_size=1,
                       verbose=10)(
            delayed(run_arm_task)(a, d, s, f, fps[(a, d, s, f)],
                                  **task_args(a, d, s, f))
            for (a, d, s, f) in tasks)
        for res in gen:
            handle(res)

    summary = assemble(args.arms, args.datasets, args.seeds, args.folds)
    print(f"[v3-arms] DONE in {(time.time()-t0)/60:.1f} min: {summary}",
          flush=True)
    if any(s["missing"] for s in summary.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
