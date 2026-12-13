"""Post-processing pipeline: wait for all results, then build stats/figs/tables/macros/PDF/audit.

Run with PYTHONPATH=src_v2. Polls for required result pickles (bounded wait), then
executes the dependency-ordered stages. Every artifact is regenerated strictly
from the freshly produced result files -- no hardcoded experimental numbers.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_v2")
SRC = os.path.join(ROOT, "src_v2")
REP = os.path.join(ROOT, "report_v2")

sys.path.insert(0, SRC)
from config import ABLATION_FILES  # noqa: E402  (needs SRC on sys.path)

PY = sys.executable
ENV = dict(os.environ)
ENV.setdefault("OMP_NUM_THREADS", "1")
ENV.setdefault("OPENBLAS_NUM_THREADS", "1")
ENV.setdefault("MKL_NUM_THREADS", "1")

MAIN = [f"main_{d}_v2.pkl" for d in
        ("australian", "lending", "chinese", "default", "gmsc")]
ABL = [ABLATION_FILES[m] for m in ("k", "m", "tauw", "lam", "M")]
# interpret_v2.pkl is produced separately (memory-safe rerun); the pipeline
# waits for main+ablation only, then regenerates interpret figures if present.
REQUIRED = MAIN + ABL


def wait_for_results(timeout_s=129600, interval_s=30):
    """Wait until every required pickle exists and is stable (size>1KB)."""
    t0 = time.time()
    while True:
        missing = [f for f in REQUIRED
                   if not os.path.exists(os.path.join(RES, f))
                   or os.path.getsize(os.path.join(RES, f)) < 1024]
        if not missing:
            print(f"[finalize] all {len(REQUIRED)} result files ready "
                  f"({time.time()-t0:.0f}s)", flush=True)
            return True
        if time.time() - t0 > timeout_s:
            print("[finalize] TIMEOUT waiting for: " + ", ".join(missing),
                  flush=True)
            return False
        print(f"[finalize] waiting ({time.time()-t0:.0f}s); missing: "
              + ", ".join(missing), flush=True)
        time.sleep(interval_s)


def run(script, label):
    print(f"[finalize] === {label} ===", flush=True)
    r = subprocess.run([PY, os.path.join(SRC, script)], cwd=ROOT,
                       env=ENV, capture_output=True, text=True)
    out = (r.stdout or "")[-2500:]
    err = (r.stderr or "")[-1500:]
    print(out, flush=True)
    if r.returncode != 0:
        print(f"[finalize] FAILED {label} (rc={r.returncode})\n{err}", flush=True)
        raise SystemExit(r.returncode)
    return out


def compile_pdf():
    tectonic = "D:/texenv/Library/bin/tectonic.exe"
    outdir = os.path.join(ROOT, "report_v2", "build")
    os.makedirs(outdir, exist_ok=True)
    print("[finalize] === compile XeLaTeX PDF ===", flush=True)
    r = subprocess.run([tectonic, "-X", "compile", "main.tex",
                        "--outdir", outdir], cwd=REP, env=ENV,
                       capture_output=True, text=True)
    print((r.stdout or "")[-3000:], flush=True)
    print((r.stderr or "")[-2000:], flush=True)
    pdf = os.path.join(outdir, "main.pdf")
    if r.returncode != 0 or not os.path.exists(pdf):
        print("[finalize] PDF compilation failed", flush=True)
        raise SystemExit(r.returncode if r.returncode else 1)
    print(f"[finalize] PDF ready: {pdf} ({os.path.getsize(pdf)} bytes)",
          flush=True)


def main():
    if not wait_for_results():
        raise SystemExit(2)
    run("stats_v2.py", "statistics (Wilcoxon/Friedman/Nemenyi)")
    run("analysis_v2.py", "figures (all)")
    run("build_tables_v2.py", "LaTeX tables")
    run("gen_numbers_v2.py", "LaTeX numeric macros")
    run("audit_v2.py", "end-to-end consistency audit")
    compile_pdf()
    print("[finalize] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
