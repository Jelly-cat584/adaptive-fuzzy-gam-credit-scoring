"""V3 protocol fingerprints, atomic checkpoints and result paths.

Every v3 task is identified by a stable key and a SHA-256 fingerprint that
covers (prereg v3, P0 bullet 1):

* the input file bytes,
* the split indices (8:1:1 stratified partition),
* the preprocessing protocol and its constants,
* the estimator configuration,
* the implementation source files.

A task is reused on restart only when its checkpoint is complete *and* its
fingerprint is identical to the freshly computed one.  Checkpoints are written
to a temporary file in the same directory and atomically renamed, so a crash
can never leave a half-written result in place.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
import uuid
from datetime import datetime, timezone
from functools import lru_cache

from config import (ABLATION, BENCH_CAPS, COST_RATIO_FN_FP, EPOCHS_LINEAR,
                    INTERACTION_BINS, K_ENSEMBLE, LAM_GRID, LAM_LINEAR_LIMIT,
                    LR_LINEAR, L2_LINEAR, LOW_CARD_MAX_UNIQUE, M_FUZZ,
                    N_FOLDS, N_SWEEPS, SPLINE_DEGREE, SPLINE_KNOTS,
                    TOP_M_INTERACTIONS, TAU_GRID, TAU_W, U_RANGE, WINSOR_Q,
                    A_LEFT, A_RIGHT)
from data_v2 import (PROTOCOL_TRAINFOLD, load_raw, split_indices)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_V2 = os.path.join(ROOT, "results_v2")
#: Overridable for tests (never for production runs).
RES_V3 = os.environ.get("V3_RESULTS_ROOT", os.path.join(ROOT, "results_v3"))

SCHEMA = "v3-task-v1"
SOURCE_FILES = ("config.py", "data_v2.py", "fuzzy_lib_v2.py", "models_v2.py",
                "run_experiments_v2.py")
ARCHIVED_MAIN = {
    "australian": "main_australian_v2.pkl",
    "lending": "main_lending_v2.pkl",
    "chinese": "main_chinese_v2.pkl",
    "default": "main_default_v2.pkl",
}
NEW_MAIN = ["gmsc"]
MODELS = ["LR", "LDA", "KNN", "DT", "SVM", "BP", "RF", "AdaBoost", "GBDT",
          "XGBoost", "LR_balanced", "RF_balanced", "XGB_balanced",
          "FuzzyLogit", "FuzzyGAM", "FuzzyAdaptive", "FuzzyCost",
          "FuzzyGA2M", "FuzzySynergy"]
ABLATION_PARAM_NAME = {"k": "k", "m": "m", "M": "top_m",
                       "lam": "lambda", "tauw": "tau_w"}
ABLATION_BASE_MODEL = {"k": "FuzzyGAM", "m": "FuzzyGAM", "M": "FuzzyGA2M",
                       "lam": "FuzzyLogit", "tauw": "FuzzyGAM"}
#: Windows is case-insensitive: "m" (fuzziness) and "M" (interactions) must
#: never share a directory, pkl or csv name.  "Mint" follows the v2 convention
#: (config.ABLATION_FILES).
ABLATION_OUTPUT = {"k": "k", "m": "m", "M": "Mint",
                   "lam": "lam", "tauw": "tauw"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=float)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=32)
def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_hashes() -> dict:
    out = {}
    for name in SOURCE_FILES:
        path = os.path.join(ROOT, "src_v2", name)
        out[name] = file_sha256(path) if os.path.exists(path) else "missing"
    return out


def dataset_sha256(ds: str) -> str:
    from data_v2 import PATHS
    return file_sha256(PATHS[ds])


@lru_cache(maxsize=64)
def _split_sha(ds: str, seed: int, fold: int, n_folds: int = N_FOLDS) -> str:
    tr, val, test = split_indices(ds, seed, n_folds)[fold]
    payload = b"".join(np_i8(a).tobytes() for a in (tr, val, test))
    return sha256_bytes(payload)


def np_i8(a):
    import numpy as np
    return np.asarray(a, dtype="<i8")


def preprocess_spec() -> dict:
    return {
        "protocol": PROTOCOL_TRAINFOLD,
        "impute": "train_fold_column_mean",
        "winsor_q": [float(x) for x in WINSOR_Q],
        "standardise": "train_fold_mean_sd",
        "apply_to_val_test": "fit_on_train_only",
    }


def estimator_spec() -> dict:
    return {
        "K_ENSEMBLE": int(K_ENSEMBLE),
        "M_FUZZ": float(M_FUZZ),
        "A_LEFT": float(A_LEFT), "A_RIGHT": float(A_RIGHT),
        "U_RANGE": [float(U_RANGE[0]), float(U_RANGE[1])],
        "EPOCHS_LINEAR": int(EPOCHS_LINEAR),
        "LR_LINEAR": float(LR_LINEAR), "L2_LINEAR": float(L2_LINEAR),
        "LAM_GRID": [float(x) for x in LAM_GRID],
        "LAM_LINEAR_LIMIT": float(LAM_LINEAR_LIMIT),
        "N_SWEEPS": int(N_SWEEPS),
        "TAU_GRID": [float(x) for x in TAU_GRID], "TAU_W": float(TAU_W),
        "COST_RATIO_FN_FP": float(COST_RATIO_FN_FP),
        "TOP_M_INTERACTIONS": int(TOP_M_INTERACTIONS),
        "INTERACTION_BINS": int(INTERACTION_BINS),
        "BENCH_CAPS": {k: int(v) for k, v in BENCH_CAPS.items()},
        "LOW_CARD_MAX_UNIQUE": int(LOW_CARD_MAX_UNIQUE),
        "SPLINE_KNOTS": int(SPLINE_KNOTS),
        "SPLINE_DEGREE": int(SPLINE_DEGREE),
        "ABLATION": {k: [float(x) for x in v] for k, v in ABLATION.items()},
    }


def task_fingerprint(ds: str, seed: int, fold: int,
                     extra: dict | None = None) -> dict:
    """Return the full fingerprint payload (including its digest)."""
    payload = {
        "schema": SCHEMA,
        "dataset": ds,
        "dataset_sha256": dataset_sha256(ds),
        "split": {"seed": int(seed), "fold": int(fold),
                  "n_folds": int(N_FOLDS),
                  "index_sha256": _split_sha(ds, seed, fold)},
        "preprocess": preprocess_spec(),
        "estimator": estimator_spec(),
        "source_sha256": source_hashes(),
    }
    if extra:
        payload["task"] = extra
    payload["digest"] = sha256_bytes(canonical_json(payload).encode("utf-8"))
    return payload


def ablation_fingerprint(ds: str, seed: int, fold: int, mode: str,
                         value) -> dict:
    """Fingerprint of one ablation value (mode + grid point included)."""
    return task_fingerprint(
        ds, seed, fold,
        extra={"mode": mode,
               "param_name": ABLATION_PARAM_NAME[mode],
               "param_value": float(value),
               "base_model": ABLATION_BASE_MODEL[mode]})


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
def ckpt_dir(kind: str, mode: str | None = None) -> str:
    base = os.path.join(RES_V3, "checkpoints", kind)
    if mode is not None:
        base = os.path.join(base, mode)
    os.makedirs(base, exist_ok=True)
    return base


def main_ckpt_path(ds: str, seed: int, fold: int) -> str:
    return os.path.join(ckpt_dir("main"),
                        f"{ds}__s{seed}__f{fold}.pkl")


def _value_tag(value) -> str:
    return format(float(value), "g").replace(".", "p").replace("-", "m")


def ablation_ckpt_path(mode: str, ds: str, seed: int, fold: int,
                       value) -> str:
    return os.path.join(ckpt_dir("ablations", ABLATION_OUTPUT[mode]),
                        f"{ds}__s{seed}__f{fold}__p{_value_tag(value)}.pkl")


# ---------------------------------------------------------------------------
# atomic I/O
# ---------------------------------------------------------------------------
def atomic_write_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def atomic_pickle_dump(obj, path: str) -> None:
    atomic_write_bytes(path, pickle.dumps(obj, protocol=4))


def atomic_json_dump(obj, path: str) -> None:
    atomic_write_bytes(path, json.dumps(
        obj, indent=2, ensure_ascii=False, default=float).encode("utf-8"))


def safe_pickle_load(path: str):
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except Exception:
        return None


def write_checkpoint(path: str, fingerprint: dict, status: str,
                     result=None, error: str | None = None,
                     attempts: int = 1, runtime_s: float | None = None,
                     extra: dict | None = None) -> dict:
    payload = {
        "schema": SCHEMA,
        "fingerprint": fingerprint,
        "status": status,
        "error": error,
        "attempts": int(attempts),
        "runtime_s": None if runtime_s is None else float(runtime_s),
        "created": utc_now(),
        "result": result,
    }
    if extra:
        payload.update(extra)
    atomic_pickle_dump(payload, path)
    return payload


def inspect_checkpoint(path: str, digest: str) -> dict:
    """Classify a checkpoint against the expected fingerprint digest."""
    if not os.path.exists(path):
        return {"status": "missing", "attempts": 0, "path": path}
    payload = safe_pickle_load(path)
    if not isinstance(payload, dict) or "fingerprint" not in payload:
        return {"status": "corrupt", "attempts": 0, "path": path}
    got = (payload.get("fingerprint") or {}).get("digest")
    if got != digest:
        return {"status": "stale", "attempts": int(payload.get("attempts", 0)),
                "path": path}
    st = payload.get("status", "unknown")
    return {"status": st, "attempts": int(payload.get("attempts", 0)),
            "path": path, "payload": payload}


def load_valid_result(path: str, digest: str):
    info = inspect_checkpoint(path, digest)
    if info["status"] != "ok":
        return None
    return info["payload"].get("result")


def write_progress(name: str, payload: dict) -> None:
    path = os.path.join(RES_V3, "logs", f"{name}_progress.json")
    payload = dict(payload)
    payload["timestamp"] = utc_now()
    atomic_json_dump(payload, path)


def write_status(status: dict, name: str = "status") -> None:
    atomic_json_dump(status, os.path.join(RES_V3, f"{name}.json"))


def elapsed(start: float) -> float:
    return round(time.time() - start, 1)
