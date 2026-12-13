"""Freeze the pre-K-fix arm state: old fingerprints, configs, K=3 archive.

Run BEFORE editing run_arms_v3.py.  Writes
``results_v3/verification/arms_preK_snapshot.json`` and copies the affected
K=3 B checkpoints (original payload/fingerprint) to
``results_v3/arms/legacy_preK/B/``.
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src_v2"))

from arms_v3 import arm_ckpt_path, arm_code_hashes, arm_fingerprint
from config import DATASETS, FOLDS, SEEDS
from protocol_v3 import inspect_checkpoint

OUT = os.path.join(ROOT, "results_v3", "verification",
                   "arms_preK_snapshot.json")
ARCH = os.path.join(ROOT, "results_v3", "arms", "legacy_preK")


def main():
    snap = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "old_code_sha256": arm_code_hashes(),
            "tasks": {}, "b_configs": [], "affected_K3": []}
    for arm in ("A", "B"):
        for ds in DATASETS:
            for s in SEEDS:
                for f in FOLDS:
                    fp = arm_fingerprint(arm, ds, s, f)
                    key = f"{arm}/{ds}/s{s}/f{f}"
                    info = inspect_checkpoint(
                        arm_ckpt_path(arm, ds, s, f), fp["digest"])
                    snap["tasks"][key] = {
                        "digest": fp["digest"], "status": info["status"]}
                    if arm != "B" or info["status"] != "ok":
                        continue
                    payload = info["payload"]
                    cfg = (payload.get("result") or {}).get("arm_config", {})
                    rec = {"key": key, "kind": cfg.get("kind"),
                           "K": cfg.get("K"), "lam": cfg.get("lam"),
                           "total_rank": cfg.get("total_rank"),
                           "path": arm_ckpt_path(arm, ds, s, f)}
                    snap["b_configs"].append(rec)
                    if cfg.get("kind") == "gam" and int(cfg.get("K") or 0) == 3:
                        snap["affected_K3"].append(rec)
    os.makedirs(ARCH, exist_ok=True)
    for rec in snap["affected_K3"]:
        dst = os.path.join(ARCH, os.path.basename(rec["path"]))
        if not os.path.exists(dst):
            shutil.copy2(rec["path"], dst)
    counts = {}
    for rec in snap["b_configs"]:
        k = (rec["kind"], rec.get("K"))
        counts[str(k)] = counts.get(str(k), 0) + 1
    snap["b_config_counts"] = counts
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(snap, fh, indent=2, ensure_ascii=False)
    print(json.dumps({"b_config_counts": counts,
                      "affected_K3": len(snap["affected_K3"]),
                      "archived": len(os.listdir(ARCH))}, indent=2))


if __name__ == "__main__":
    main()
