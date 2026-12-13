"""Formal-entry test: selected K is transmitted to every V3-B base learner.

Monkeypatches ``select_v3b`` (so we do not pay for a real selection) and calls
``run_arms_v3.run_arm_task`` - the same entry point used in production.  Covers
K=3, K=5 and the exact-linear branch.  Run with a temporary V3_RESULTS_ROOT:

    $env:V3_RESULTS_ROOT = '...\\_arm_k_test'
    python src_v2/test_arm_k.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src_v2"))

import run_arms_v3  # noqa: E402
from arms_v3 import arm_ckpt_path, arm_fingerprint  # noqa: E402
from data_v2 import make_splits  # noqa: E402
from protocol_v3 import inspect_checkpoint, safe_pickle_load  # noqa: E402
from v3_lib import v3b_rank_plan  # noqa: E402


def _cfg(kind, K):
    if kind == "linear":
        return {"kind": "linear", "K": 0, "lam": 1e6, "rank_caps": {},
                "total_rank": 0, "selection": {"forced": "linear"}}
    Xtr, ytr, Xv, yv, _, _, _ = list(make_splits("australian", 0))[0]
    plan = v3b_rank_plan(Xtr, ytr, K)
    caps = plan["budgets"][max(plan["budgets"])]
    return {"kind": "gam", "K": K, "lam": 30.0,
            "rank_caps": {int(j): int(r) for j, r in caps.items()},
            "total_rank": int(sum(caps.values())),
            "selection": {"forced": f"K={K}"}}


def main():
    results = {}
    for kind, K in (("gam", 3), ("gam", 5), ("linear", 0)):
        run_arms_v3.select_v3b = lambda *a, _c=_cfg(kind, K), **kw: dict(_c)
        fp = arm_fingerprint("B", "australian", 0, 0)
        path = arm_ckpt_path("B", "australian", 0, 0)
        if os.path.exists(path):
            os.remove(path)
        out = run_arms_v3.run_arm_task("B", "australian", 0, 0, fp)
        assert out["status"] == "ok", out
        payload = safe_pickle_load(path)
        assert payload and payload["status"] == "ok"
        row = payload["result"]
        cfg = row["arm_config"]
        rec = row["V3B"]
        label = f"{kind}_K{K}"
        results[label] = {
            "selected_K": cfg.get("selected_K"),
            "used_K": cfg.get("used_K"),
            "n_knots": rec.get("n_knots"),
            "kind": cfg.get("kind"),
            "auc": rec["AUC"],
            "scores_head": [round(float(x), 6)
                            for x in rec["score_test"][:3]],
        }
        if kind == "linear":
            assert cfg.get("selected_K") == 0
            assert cfg.get("used_K") == 0
            assert rec.get("n_knots") == 0
        else:
            assert cfg.get("selected_K") == K, cfg
            assert cfg.get("used_K") == K, cfg
            assert rec.get("n_knots") == K, rec
    # K=3 and K=5 must not produce identical predictions
    assert results["gam_K3"]["scores_head"] != results["gam_K5"]["scores_head"]
    print(results)
    print("ARM-K TEST PASSED")


if __name__ == "__main__":
    main()
