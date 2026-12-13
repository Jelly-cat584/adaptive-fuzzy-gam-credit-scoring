"""Arm fingerprints and checkpoint paths for V3-A / V3-B."""
from __future__ import annotations

import os

from config import K_ENSEMBLE, LAM_GRID, M_FUZZ, N_SWEEPS, SPLINE_DEGREE
from field_dictionary_v3 import (MIN_CATEGORY_COUNT, categorical_indices,
                                 dataset_spec)
from protocol_v3 import (RES_V3, canonical_json, file_sha256, sha256_bytes,
                         source_hashes, task_fingerprint, utc_now)

ARM_MODELS = ("V3A", "V3B")
ARM_CODE_FILES = ("v3_lib.py", "field_dictionary_v3.py", "run_arms_v3.py")
ARM_SCHEMA = "v3-arm-task-v1"


def arm_code_hashes() -> dict:
    root = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for name in ARM_CODE_FILES:
        p = os.path.join(root, name)
        out[name] = file_sha256(p) if os.path.exists(p) else "missing"
    return out


def arm_config(arm: str, ds: str) -> dict:
    spec = dataset_spec(ds)
    arm_id = {"A": "V3A", "B": "V3B"}.get(arm, arm)
    base = {
        "arm": arm_id,
        "k": int(K_ENSEMBLE),
        "m": float(M_FUZZ),
        "n_sweeps": int(N_SWEEPS),
        "seed_rule": "seed*100+fold",
        "thresholds": [0.5, "val_mcc_optimal"],
        "lambda_grid": [float(x) for x in LAM_GRID],
    }
    if arm_id == "V3A":
        base.update({
            "basis": "categorical_ridge_contrasts",
            "categorical_idx": [int(j) for j in categorical_indices(ds)],
            "categorical_names": list(spec["categorical_names"]),
            "min_category_count": int(MIN_CATEGORY_COUNT),
            "unknown_category_effect": 0.0,
            "smote": "numeric_smote_with_legal_category_donor",
            "field_dictionary_source": spec["source"],
        })
    elif arm_id == "V3B":
        base.update({
            "basis": "explicit_linear_plus_orthogonal_spline",
            "knots_candidates": [3, 5],
            "degree": int(SPLINE_DEGREE),
            "rank_cap_rule": "total <= floor(E/10); per feature <= "
                             "floor(E/(10*d)); E = pre-resampling train "
                             "positives",
            "rank_order": "train-fold penalty eigenvalues ascending",
            "selection": "smallest total rank within one SE of best "
                         "validation AUC; tie -> largest lambda -> smaller K",
            "validation_bootstrap": {"n_boot": 500, "stratified": True,
                                     "seed_offset": 17},
            "exact_linear_endpoint": "FuzzyLogitGD (same solver as M0 "
                                     "FuzzyLogit)",
        })
    else:
        raise ValueError(arm)
    return base


def arm_fingerprint(arm: str, ds: str, seed: int, fold: int) -> dict:
    base = task_fingerprint(ds, seed, fold)
    payload = {
        "schema": ARM_SCHEMA,
        "arm": arm,
        "dataset": ds,
        "seed": int(seed),
        "fold": int(fold),
        "base_task_digest": base["digest"],
        "base_task": {
            "dataset_sha256": base["dataset_sha256"],
            "split": base["split"],
            "preprocess": base["preprocess"],
        },
        "m0_source_sha256": source_hashes(),
        "arm_source_sha256": arm_code_hashes(),
        "arm_config": arm_config(arm, ds),
    }
    payload["digest"] = sha256_bytes(canonical_json(payload).encode("utf-8"))
    return payload


def arm_ckpt_dir(arm: str) -> str:
    p = os.path.join(RES_V3, "checkpoints", "arms", arm)
    os.makedirs(p, exist_ok=True)
    return p


def arm_ckpt_path(arm: str, ds: str, seed: int, fold: int) -> str:
    return os.path.join(arm_ckpt_dir(arm),
                        f"{ds}__s{seed}__f{fold}.pkl")


def arm_row_path(arm: str) -> str:
    return os.path.join(RES_V3, "arms", f"{arm}_v3.pkl")
