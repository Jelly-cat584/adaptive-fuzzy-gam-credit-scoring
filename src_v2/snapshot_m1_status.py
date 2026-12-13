"""Snapshot M1 arm progress into results_v3/STATUS_M1.json (read-only)."""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src_v2"))

from arms_v3 import (ARM_CODE_FILES, arm_ckpt_path, arm_code_hashes,
                     arm_fingerprint)
from config import DATASETS, FOLDS, SEEDS
from protocol_v3 import inspect_checkpoint

OUT = os.path.join(ROOT, "results_v3", "STATUS_M1.json")


def main():
    out = {"timestamp": None, "arms": {}, "code_sha256": arm_code_hashes(),
           "source_files_fingerprinted": list(ARM_CODE_FILES)}
    import time
    out["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    for arm in ("A", "B"):
        per_ds = {}
        missing = []
        for ds in DATASETS:
            ok = 0
            for s in SEEDS:
                for f in FOLDS:
                    fp = arm_fingerprint(arm, ds, s, f)
                    info = inspect_checkpoint(
                        arm_ckpt_path(arm, ds, s, f), fp["digest"])
                    if info["status"] == "ok":
                        ok += 1
                    else:
                        missing.append([ds, s, f, info["status"]])
            per_ds[ds] = {"ok": ok, "expected": 25}
        out["arms"][arm] = {"by_dataset": per_ds,
                            "ok": sum(v["ok"] for v in per_ds.values()),
                            "expected": 125,
                            "missing_count": len(missing),
                            "missing": missing}
    abl = {}
    for mode in ("k", "m", "M", "lam", "tauw"):
        d = os.path.join(ROOT, "results_v3", "checkpoints", "ablations",
                         {"M": "Mint"}.get(mode, mode))
        abl[mode] = len([f for f in os.listdir(d) if f.endswith(".pkl")]) \
            if os.path.isdir(d) else 0
    out["ablations_checkpoints"] = abl
    out["m0_snapshot"] = os.path.isdir(os.path.join(
        ROOT, "results_v3", "m0_snapshot"))
    ver = os.path.join(ROOT, "results_v3", "verification",
                       "v3_ab_verification.json")
    if os.path.exists(ver):
        with open(ver, encoding="utf-8") as fh:
            out["v3_ab_verification_pass"] = json.load(fh).get("pass")
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
