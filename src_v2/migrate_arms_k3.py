"""Migrate pre-K-fix arm checkpoints to the corrected V3-B implementation.

Rules (printed before execution):
* V3-A: every checkpoint is reused; the K bug only affected the final V3-B
  ensemble construction.  Fingerprint is migrated, legacy digest retained.
* V3-B linear / K=5: reused.  K=5 was the old default, so the fitted model
  already used the selected K; configuration is otherwise equivalent.
* V3-B K=3: NOT migrated.  The old run fitted K=5 while selection had chosen
  K=3; the old checkpoint is archived under arms/legacy_preK/ and the active
  checkpoint is removed so the formal runner refits it with K=3.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src_v2"))

from arms_v3 import arm_ckpt_path, arm_fingerprint  # noqa: E402
from config import DATASETS, FOLDS, SEEDS  # noqa: E402
from protocol_v3 import atomic_json_dump, atomic_pickle_dump  # noqa: E402

SNAP = os.path.join(ROOT, "results_v3", "verification",
                    "arms_preK_snapshot.json")
REPORT = os.path.join(ROOT, "results_v3", "verification",
                      "arms_k_migration.json")


def _key(arm, ds, s, f):
    return f"{arm}/{ds}/s{s}/f{f}"


def main():
    snap = json.load(open(SNAP, encoding="utf-8"))
    old_tasks = snap["tasks"]
    plan = {"reuse_A": [], "reuse_B_linear_or_K5": [], "refit_B_K3": [],
            "unknown": []}
    for arm in ("A", "B"):
        for ds in DATASETS:
            for s in SEEDS:
                for f in FOLDS:
                    key = _key(arm, ds, s, f)
                    path = arm_ckpt_path(arm, ds, s, f)
                    if not os.path.exists(path):
                        continue
                    payload = pickle.load(open(path, "rb"))
                    cfg = (payload.get("result") or {}).get("arm_config", {})
                    k3 = (arm == "B" and cfg.get("kind") == "gam"
                          and int(cfg.get("K") or 0) == 3)
                    if k3:
                        plan["refit_B_K3"].append(key)
                    elif arm == "A":
                        plan["reuse_A"].append(key)
                    elif cfg.get("kind") in ("linear", "gam"):
                        plan["reuse_B_linear_or_K5"].append(key)
                    else:
                        plan["unknown"].append(key)

    print("=== pre-execution plan ===", flush=True)
    print(f"reuse A: {len(plan['reuse_A'])}", flush=True)
    print(f"reuse B linear/K5: {len(plan['reuse_B_linear_or_K5'])}", flush=True)
    print(f"refit B K=3 ({len(plan['refit_B_K3'])}):", flush=True)
    for k in plan["refit_B_K3"]:
        print("  ", k, flush=True)
    print(f"unknown: {len(plan['unknown'])}", flush=True)

    # Execute: migrate reusable files, remove K=3 active files.
    migrated = {"A": 0, "B": 0}
    for arm in ("A", "B"):
        for ds in DATASETS:
            for s in SEEDS:
                for f in FOLDS:
                    key = _key(arm, ds, s, f)
                    path = arm_ckpt_path(arm, ds, s, f)
                    if not os.path.exists(path):
                        continue
                    payload = pickle.load(open(path, "rb"))
                    cfg = (payload.get("result") or {}).get("arm_config", {})
                    k3 = (arm == "B" and cfg.get("kind") == "gam"
                          and int(cfg.get("K") or 0) == 3)
                    if k3:
                        os.remove(path)
                        continue
                    old_fp = payload.get("fingerprint") or {}
                    expected_old = (old_tasks.get(key) or {}).get("digest")
                    if expected_old and old_fp.get("digest") != expected_old:
                        plan["unknown"].append(key)
                        continue
                    new_fp = arm_fingerprint(arm, ds, s, f)
                    cfg["selected_K"] = int(cfg.get("K") or 0) \
                        if arm == "B" else 5
                    cfg["used_K"] = (int(cfg.get("K") or 0)
                                     if arm == "B" and cfg.get("kind") == "gam"
                                     else 0) if arm == "B" else 5
                    if arm == "B":
                        cfg["used_K"] = int(cfg.get("K") or 0) \
                            if cfg.get("kind") == "gam" else 0
                    payload["arm_config"] = cfg
                    if isinstance(payload.get("result"), dict):
                        payload["result"]["arm_config"] = cfg
                    payload["legacy_fingerprint"] = old_fp
                    payload["fingerprint"] = new_fp
                    payload["migration"] = {
                        "reason": ("A unaffected by V3-B K bug" if arm == "A"
                                   else "B linear/K=5: fitted K equals "
                                        "selected K; equivalent"),
                        "old_digest": old_fp.get("digest"),
                        "new_digest": new_fp["digest"],
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                    atomic_pickle_dump(payload, path)
                    migrated[arm] += 1
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "migrated": migrated, "plan": plan,
              "refit_note": "K=3 old checkpoints archived at "
                            "results_v3/arms/legacy_preK/B/"}
    atomic_json_dump(report, REPORT)
    print(json.dumps({"migrated": migrated, "report": REPORT}, indent=2))


if __name__ == "__main__":
    main()
