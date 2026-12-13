"""Exploratory post-hoc calibration using the frozen M1 prediction archives."""
from pathlib import Path
import hashlib
import json
import platform
import tempfile

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import wilcoxon
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results_v3"
DATASETS = ["australian", "lending", "chinese", "default", "gmsc"]
MODELS = ["V3B", "V3A", "LR", "RF", "GBDT"]
METHODS = ["raw", "offset", "platt", "isotonic", "logit_scale", "fwe_piecewise"]
METRICS = ["brier", "ece10", "log_loss", "auc", "ece20"]
EPS = 1e-12


def fit_logistic(features, labels, center, penalty, bounds):
    """Minimize summed cross-entropy with optional shrinkage to the identity."""
    center = np.asarray(center, dtype=float)
    penalty = np.asarray(penalty, dtype=float)

    def objective(theta):
        linear = features @ theta
        residual = expit(linear) - labels
        diff = theta - center
        loss = np.sum(np.logaddexp(0, linear) - labels * linear)
        gradient = features.T @ residual + penalty * diff
        return loss + 0.5 * (penalty * diff) @ diff, gradient

    result = minimize(objective, center, jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"ftol": 1e-12, "maxiter": 300})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def design(p, method):
    x = logit(np.clip(p, EPS, 1 - EPS))
    if method == "platt":
        return np.column_stack((np.ones_like(p), p))
    if method == "logit_scale":
        return np.column_stack((np.ones_like(p), x))
    if method == "fwe_piecewise":
        # Allow a different slope near the FWE switch. The archived score
        # is an aggregate, so this is a proxy for the per-learner switch.
        lo, hi = logit([0.4, 0.6])
        return np.column_stack((np.ones_like(p), np.minimum(x - lo, 0),
                                np.clip(x, lo, hi), np.maximum(x - hi, 0)))
    raise ValueError(method)


def fit_maps(p, y):
    # No test scores or labels enter any fit or hyperparameter decision.
    iso = IsotonicRegression(out_of_bounds="clip").fit(p, y)
    fitted = {"raw": {}, "isotonic": {"x": iso.X_thresholds_.tolist(),
                                      "y": iso.y_thresholds_.tolist()}}
    x = logit(np.clip(p, EPS, 1 - EPS))
    offset = scipy.optimize.brentq(lambda b: expit(x + b).mean() - y.mean(), -60, 60)
    fitted["offset"] = {"intercept": offset}
    for method in ["platt", "logit_scale", "fwe_piecewise"]:
        matrix = design(p, method)
        n = matrix.shape[1] - 1
        if method == "platt":
            # Platt target smoothing to avoid infinite coefficients on separation.
            pos, neg = y.sum(), len(y) - y.sum()
            labels = np.where(y == 1, (pos + 1) / (pos + 2), 1 / (neg + 2))
            center, penalty = [0, 0], [0, 0]
        else:
            labels = y
            center, penalty = [0] + [1] * n, [0] + [1] * n
        theta = fit_logistic(matrix, labels, center, penalty,
                             [(None, None)] + [(0.001, None)] * n)
        fitted[method] = {"coef": theta.tolist()}
    return fitted


def transform(p, method, params):
    if method == "raw":
        return p
    if method == "offset":
        return expit(logit(np.clip(p, EPS, 1 - EPS)) + params["intercept"])
    if method == "isotonic":
        return np.interp(p, params["x"], params["y"])
    return expit(design(p, method) @ params["coef"])


def ece(y, p, bins):
    index = np.searchsorted(np.linspace(0, 1, bins + 1)[1:-1], p, side="right")
    return np.abs(np.bincount(index, weights=y - p)).sum() / len(y)


def evaluate(y, p):
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Invalid probabilities")
    clipped = np.clip(p, EPS, 1 - EPS)
    return {"auc": roc_auc_score(y, p), "brier": np.mean((y - p)**2),
            "ece10": ece(y, p, 10), "ece20": ece(y, p, 20),
            "log_loss": -np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))}


def aggregate(frame):
    per_dataset = frame.groupby(["model", "method", "dataset"])[METRICS].mean()
    return per_dataset.groupby(level=["model", "method"]).mean().reset_index()


def paired_results(frame):
    data = frame[frame.model == "V3B"]
    rng = np.random.default_rng(20261212)
    resamples = rng.integers(0, len(DATASETS), size=(10000, len(DATASETS)))
    rows = []
    for metric in ["brier", "ece10", "log_loss"]:
        scores = data.pivot(index=["dataset", "fold", "seed"], columns="method", values=metric)
        for method, ref in [("logit_scale", "raw"), ("fwe_piecewise", "raw"),
                            ("fwe_piecewise", "logit_scale"), ("fwe_piecewise", "platt"),
                            ("fwe_piecewise", "isotonic"), ("logit_scale", "platt")]:
            delta = scores[method] - scores[ref]
            blocks = delta.groupby(level=["dataset", "fold"]).mean()
            by_ds = blocks.groupby(level="dataset").mean().reindex(DATASETS).to_numpy()
            ci = np.quantile(by_ds[resamples].mean(axis=1), [.025, .975])
            rows.append(dict(metric=metric, method=method, reference=ref,
                             mean_delta=by_ds.mean(), ci_low=ci[0], ci_high=ci[1],
                             improved_splits=int((delta < 0).sum()),
                             improved_datasets=int((by_ds < 0).sum()),
                             p_raw=wilcoxon(blocks).pvalue))
    result = pd.DataFrame(rows)
    order = result.p_raw.sort_values().index
    adjusted = np.maximum.accumulate(result.loc[order, "p_raw"] * np.arange(len(order), 0, -1))
    result.loc[order, "p_holm"] = np.minimum(adjusted, 1)
    return result


def main():
    reference = pd.read_csv(SOURCE / "runs.csv").set_index(["dataset", "seed", "fold", "model"])
    rows, maps, hashes = [], {}, {}
    for ds in DATASETS:
        for seed in range(5):
            for fold in range(5):
                key = f"{ds}__s{seed}__f{fold}"
                file = SOURCE / "predictions" / (key + ".npz")
                hashes[key] = hashlib.sha256(file.read_bytes()).hexdigest()
                maps[key] = {}
                with np.load(file, allow_pickle=False) as archive:
                    yv = archive["y_val"].astype(float)
                    yt = archive["y_test"].astype(float)
                    if any(set(np.unique(y)) != {0, 1} for y in (yv, yt)):
                        raise ValueError(f"{key} missing class")
                    for model in MODELS:
                        if model not in ("V3A", "V3B") and ds != "gmsc" and fold != 0:
                            continue
                        pv = archive["score_val__" + model].astype(float)
                        pt = archive["score_test__" + model].astype(float)
                        base = reference.loc[(ds, seed, fold, model)]
                        if (base.status != "ok" or len(yv) != base.n_val or len(yt) != base.n_test
                                or pv.shape != yv.shape or pt.shape != yt.shape
                                or not np.isfinite(pv).all() or pv.min() < 0 or pv.max() > 1):
                            raise ValueError(f"Bad input at {key}/{model}")
                        fitted = fit_maps(pv, yv)
                        maps[key][model] = fitted
                        for method in METHODS:
                            scores = evaluate(yt, transform(pt, method, fitted[method]))
                            if method == "raw" and (abs(scores["auc"] - base.auc) > 1e-4 or
                                                    abs(scores["brier"] - base.brier) > 1e-6):
                                raise ValueError(f"Reference mismatch at {key}/{model}")
                            rows.append(dict(dataset=ds, seed=seed, fold=fold, model=model,
                                             method=method, n_val=len(yv), n_test=len(yt), **scores))
        print(f"Finished {ds}: {len(rows)} metric rows", flush=True)

    frame = pd.DataFrame(rows)
    counts = frame.groupby(["model", "method"]).size()
    if frame.duplicated(["dataset", "seed", "fold", "model", "method"]).any():
        raise ValueError("Duplicate key")
    for model in MODELS:
        expected = 125 if model in ["V3A", "V3B"] else 45
        if not (counts.loc[model].reindex(METHODS) == expected).all():
            raise ValueError(f"Incomplete rows for {model}")
    paired = paired_results(frame)
    full = frame[frame.model.isin(["V3A", "V3B"])]
    common = frame[(frame.fold == 0) | (frame.dataset == "gmsc")]
    metadata = {
        "scope": "Exploratory recalibration of previously evaluated frozen M1 scores",
        "fit": "Each original validation split only. Base model selection also used that validation split.",
        "metrics": "Original test split; 10/20 equal-width ECE bins, natural-log loss clipped at 1e-12.",
        "aggregation": "Average splits per dataset then five equal dataset weights",
        "common": "45 matched splits: gmsc all 25; each other dataset fold 0, all five seeds",
        "paired": "V3B: method minus reference. 95% descriptive dataset bootstrap (10000, seed 20261212); approximate signed-rank on 25 seed-averaged blocks; Holm across all 18 tests.",
        "models": MODELS, "methods": METHODS, "rows": len(frame),
        "versions": [platform.python_version(), np.__version__, pd.__version__, scipy.__version__, sklearn.__version__],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "npz_sha256": hashes
    }
    destination = ROOT / "calibration_m1"
    if destination.exists():
        raise FileExistsError(f"Existing results at {destination}")
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        output = Path(temp) / "calibration_m1"
        output.mkdir()
        frame.to_csv(output / "runs.csv", index=False)
        frame.groupby(["model", "dataset", "method"])[METRICS].mean().to_csv(output / "per_dataset.csv")
        aggregate(full).to_csv(output / "full_125.csv", index=False)
        aggregate(common).to_csv(output / "matched_45.csv", index=False)
        paired.to_csv(output / "paired.csv", index=False)
        for filename, obj in [("manifest", metadata), ("calibrators", maps)]:
            (output / (filename + ".json")).write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf-8")
        output.rename(destination)
    print(aggregate(full).round(6).to_string(index=False))


if __name__ == "__main__":
    main()
