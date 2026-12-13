"""Checkpointed v3 ablations: k (ensemble size), m (fuzziness), M (interactions).

Each parameter value is checkpointed separately, so an interruption in the
middle of a task keeps the values that already finished.  The estimator calls
are copied verbatim from ``run_ablations_v2.py`` (same seed derivation, same
``FuzzyEnsemble`` arguments) so the results are on the same protocol as the
archived ablations.

M0 matrix (``experiments.yaml``): 5 datasets x seeds [0,1] x folds [0,2]
x 6 values per mode = 20 tasks / 120 value rows per mode.
"""
from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np

from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

from config import ABLATION, DATASETS
from data_v2 import make_splits
from fuzzy_lib_v2 import (FuzzyAdditiveLogit, defuzzify, fuzzify_labels,
                          fwe_aggregate)
from models_v2 import FuzzyEnsemble, metrics, tune_threshold
from protocol_v3 import (ABLATION_OUTPUT, RES_V3, ablation_ckpt_path,
                         ablation_fingerprint, atomic_json_dump,
                         inspect_checkpoint, utc_now, write_checkpoint,
                         write_progress)

PARAM_NAMES = {"k": "k", "m": "m", "M": "top_m",
               "lam": "lambda", "tauw": "tau_w"}
BASE_MODELS = {"k": "FuzzyGAM", "m": "FuzzyGAM", "M": "FuzzyGA2M",
               "lam": "FuzzyLogit", "tauw": "FuzzyGAM"}
DATASETS_ABL = DATASETS
SEEDS_ABL = [0, 1]
FOLDS_ABL = [0, 2]
_TAUW_CACHE = {}


def _fit_value(mode: str, ds: str, seed: int, fold: int, value):
    Xtr, ytr, Xv, yv, Xte, yte, _ = list(make_splits(ds, seed))[fold]
    if mode == "lam":
        yf = fuzzify_labels(ytr, rng=np.random.default_rng(seed))
        mdl = FuzzyAdditiveLogit(lam=float(value), n_sweeps=20).fit(Xtr, yf)
        sv = defuzzify(mdl.predict_fuzzy(Xv))
        st = defuzzify(mdl.predict_fuzzy(Xte))
        default = metrics(yte, st, 0.5)
        tau = tune_threshold(yv, sv)
        tuned = metrics(yte, st, tau)
        return {
            "mode": mode, "dataset": ds, "seed": int(seed),
            "fold": int(fold), "param_name": PARAM_NAMES[mode],
            "param_value": float(value), "model": BASE_MODELS[mode],
            "AUC": float(default["AUC"]),
            "ap": float(average_precision_score(yte, st)),
            "default": default, "tuned": tuned, "val_tau": float(tau),
            "val_AUC": float(roc_auc_score(yv, sv)),
            "n_sweeps": int(len(mdl.history_["sweep"])),
        }
    if mode == "tauw":
        ck = (ds, seed, fold)
        cached = _TAUW_CACHE.get(ck)
        if cached is None:
            model = FuzzyEnsemble("gam", k=8, seed=seed * 10 + fold).fit(
                Xtr, ytr, Xv, yv)
            pv = np.stack([m.predict_fuzzy(Xv) for m in model.models_],
                          axis=1)
            pt = np.stack([m.predict_fuzzy(Xte) for m in model.models_],
                          axis=1)
            cached = (model, pv, pt)
            _TAUW_CACHE[ck] = cached
        model, pv, pt = cached
        av = fwe_aggregate(pv, model.sens_, model.spec_, float(value))
        at = fwe_aggregate(pt, model.sens_, model.spec_, float(value))
        sv, st = defuzzify(av), defuzzify(at)
        default = metrics(yte, st, 0.5)
        tau = tune_threshold(yv, sv)
        tuned = metrics(yte, st, tau)
        return {
            "mode": mode, "dataset": ds, "seed": int(seed),
            "fold": int(fold), "param_name": PARAM_NAMES[mode],
            "param_value": float(value), "model": BASE_MODELS[mode],
            "AUC": float(default["AUC"]),
            "ap": float(average_precision_score(yte, st)),
            "default": default, "tuned": tuned, "val_tau": float(tau),
            "n_sweeps": int(len(model.models_[0].history_["sweep"])),
        }
    if mode == "k":
        model = FuzzyEnsemble("gam", k=int(value),
                              seed=seed * 10 + fold)
    elif mode == "m":
        model = FuzzyEnsemble("gam", k=8, seed=seed * 10 + fold,
                              m=float(value))
    elif mode == "M":
        model = FuzzyEnsemble("ga2m", k=8, seed=seed * 10 + fold,
                              top_m=int(value))
    else:
        raise ValueError(mode)
    model.fit(Xtr, ytr, Xv, yv)
    score = model.predict_score(Xte)
    default = metrics(yte, score, 0.5)
    tuned = metrics(yte, score, model.tau_)
    return {
        "mode": mode, "dataset": ds, "seed": int(seed), "fold": int(fold),
        "param_name": PARAM_NAMES[mode], "param_value": float(value),
        "model": BASE_MODELS[mode],
        "AUC": float(default["AUC"]),
        "ap": float(average_precision_score(yte, score)),
        "default": default, "tuned": tuned,
        "val_tau": float(model.tau_),
        "n_sweeps": int(len(model.models_[0].history_["sweep"]))
        if hasattr(model.models_[0], "history_") else 0,
    }


def run_value(mode: str, ds: str, seed: int, fold: int, value: float,
              fp: dict, max_attempts: int = 2) -> dict:
    path = ablation_ckpt_path(mode, ds, seed, fold, value)
    key = f"{mode}/{ds}/s{seed}/f{fold}/p{value:g}"
    info = inspect_checkpoint(path, fp["digest"])
    if info["status"] == "ok":
        return {"key": key, "status": "skip", "path": path}
    if info["status"] == "error" and info["attempts"] >= max_attempts:
        return {"key": key, "status": "error_kept", "path": path,
                "error": info["payload"].get("error", "")[:200]}
    attempt = int(info.get("attempts", 0)) + 1
    t0 = time.time()
    try:
        res = _fit_value(mode, ds, seed, fold, value)
        res["runtime_s"] = round(time.time() - t0, 3)
        write_checkpoint(path, fp, "ok", result=res, attempts=attempt,
                         runtime_s=time.time() - t0, extra={"key": key})
        return {"key": key, "status": "ok", "path": path,
                "runtime_s": res["runtime_s"]}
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


def run_task(mode: str, ds: str, seed: int, fold: int, values, fps: dict,
             max_attempts: int) -> dict:
    out = {}
    for value in values:
        res = run_value(mode, ds, seed, fold, value, fps[value],
                        max_attempts=max_attempts)
        out[str(value)] = res
    return {"mode": mode, "dataset": ds, "seed": seed, "fold": fold,
            "values": out}


def assemble(mode: str, datasets=None, seeds=None, folds=None) -> dict:
    datasets = list(datasets or DATASETS_ABL)
    seeds = list(seeds or SEEDS_ABL)
    folds = list(folds or FOLDS_ABL)
    rows, missing, errors = [], [], []
    for ds in datasets:
        for seed in seeds:
            for fold in folds:
                out = {}
                for value in ABLATION[mode]:
                    path = ablation_ckpt_path(mode, ds, seed, fold, value)
                    payload = None
                    try:
                        with open(path, "rb") as fh:
                            payload = pickle.load(fh)
                    except Exception:
                        pass
                    if not isinstance(payload, dict) or payload.get("status") != "ok":
                        missing.append([ds, seed, fold, float(value)])
                        if isinstance(payload, dict):
                            errors.append({"dataset": ds, "seed": seed,
                                           "fold": fold, "value": float(value),
                                           "error": payload.get("error")})
                        continue
                    out[float(value)] = payload["result"]
                if out:
                    rows.append({"mode": mode, "dataset": ds, "seed": seed,
                                 "fold": fold, "out": out})
    os.makedirs(RES_V3, exist_ok=True)
    out_id = ABLATION_OUTPUT[mode]
    path = os.path.join(RES_V3, f"abl_{out_id}_v3.pkl")
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(rows, fh)
    os.replace(path + ".tmp", path)
    summary = {"mode": mode, "output_id": out_id,
               "tasks_assembled": len(rows),
               "expected_tasks": len(datasets) * len(seeds) * len(folds),
               "expected_values": len(datasets) * len(seeds) * len(folds)
               * len(ABLATION[mode]),
               "missing": missing, "errors": errors,
               "assembled": path, "timestamp": utc_now()}
    atomic_json_dump(summary, os.path.join(
        RES_V3, f"abl_{out_id}_v3.status.json"))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["k", "m", "M", "lam", "tauw"])
    ap.add_argument("--datasets", nargs="*", default=DATASETS_ABL)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS_ABL)
    ap.add_argument("--folds", nargs="*", type=int, default=FOLDS_ABL)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--pre-dispatch", default=None)
    ap.add_argument("--stop-after", type=int, default=0)
    ap.add_argument("--backend", default="loky",
                    choices=["loky", "sequential"])
    ap.add_argument("--value-jobs", action="store_true",
                    help="schedule each (dataset, seed, fold, value) as an "
                         "independent job (faster on gmsc; results identical)")
    args = ap.parse_args()
    mode = args.mode
    out_id = ABLATION_OUTPUT[mode]
    values = [float(v) for v in ABLATION[mode]]
    os.makedirs(os.path.join(RES_V3, "logs"), exist_ok=True)
    tasks = [(d, s, f) for d in args.datasets for s in args.seeds
             for f in args.folds]
    print(f"[v3-abl-{mode}] {len(tasks)} tasks x {len(values)} values, "
          f"jobs={args.jobs}, fingerprinting...", flush=True)
    fps = {}
    for (d, s, f) in tasks:
        for v in values:
            fps[(d, s, f, v)] = ablation_fingerprint(d, s, f, mode, v)
    atomic_json_dump(
        {"created": utc_now(), "mode": mode, "values": values,
         "tasks": len(tasks), "jobs": args.jobs,
         "fingerprints": {f"{d}/s{s}/f{f}/p{v:g}": fp["digest"]
                          for (d, s, f, v), fp in fps.items()}},
        os.path.join(RES_V3, "logs", f"abl_{out_id}_run_config.json"))

    t_start = time.time()
    done = {"ok": 0, "skip": 0, "error": 0, "error_kept": 0}
    n_finished = 0

    def handle_result(r):
        nonlocal n_finished
        done[r["status"]] = done.get(r["status"], 0) + 1
        n_finished += 1
        write_progress(f"abl_{out_id}", {
            "finished_values": n_finished,
            "total_values": len(tasks) * len(values),
            "counts": done, "elapsed_s": round(time.time() - t_start, 1),
            "last": r["key"], "last_status": r["status"]})
        print(f"[v3-abl-{mode}] {n_finished}/{len(tasks)*len(values)} "
              f"{r['key']} {r['status']} "
              f"({(time.time()-t_start)/60:.1f} min) counts={done}",
              flush=True)
        if args.stop_after and n_finished >= args.stop_after:
            print(f"[v3-abl-{mode}] simulated interruption after "
                  f"{n_finished} values", flush=True)
            raise SystemExit(3)

    if args.value_jobs and args.backend != "sequential":
        vtasks = [(d, s, f, v) for (d, s, f) in tasks for v in values]
        print(f"[v3-abl-{mode}] value-level scheduling: {len(vtasks)} jobs",
              flush=True)
        gen = Parallel(n_jobs=args.jobs, return_as="generator", batch_size=1,
                       verbose=10,
                       pre_dispatch=args.pre_dispatch or "2*n_jobs")(
            delayed(run_value)(mode, d, s, f, v, fps[(d, s, f, v)],
                               max_attempts=args.max_attempts)
            for (d, s, f, v) in vtasks)
        for r in gen:
            handle_result(r)
    elif args.backend == "sequential":
        for (d, s, f) in tasks:
            for v in values:
                handle_result(run_value(
                    mode, d, s, f, v, fps[(d, s, f, v)],
                    max_attempts=args.max_attempts))
    else:
        gen = Parallel(n_jobs=args.jobs, return_as="generator", batch_size=1,
                       verbose=10,
                       pre_dispatch=args.pre_dispatch or "2*n_jobs")(
            delayed(run_task)(mode, d, s, f, values,
                              {v: fps[(d, s, f, v)] for v in values},
                              args.max_attempts)
            for (d, s, f) in tasks)
        for task in gen:
            for v in values:
                handle_result(task["values"][str(v)])

    summary = assemble(mode, args.datasets, args.seeds, args.folds)
    print(f"[v3-abl-{mode}] DONE in {(time.time()-t_start)/60:.1f} min: "
          f"{summary}", flush=True)
    if summary["missing"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
