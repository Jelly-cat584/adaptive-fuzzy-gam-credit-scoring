# results_v3 data dictionary (M1: M0 + V3-A/V3-B, 2026-12-11)

All files are UTF-8, comma separated, no BOM, missing values are empty strings.
`results_v2/` is read-only. `results_v3/m0_snapshot/` preserves the accepted M0
delivery (runs.csv, summary.json, manifest.json, integrity.json, ablations).

## runs.csv

One row per (dataset, seed, fold, model): 125 splits x 21 models = 2625 rows.
The 19 M0 models keep their historical keys; `V3A` and `V3B` are the new arms.
`XGBoost` and `XGB_balanced` are the historical keys for the tuned
HistGradientBoosting implementation and its balanced version; the display names
are in `summary.json -> model_display` (not renamed in the data files).

| column | meaning |
|---|---|
| dataset | australian / lending / chinese / default / gmsc |
| seed, fold | split identifiers; fold 0-4 of the 8:1:1 stratified partition |
| model | stable model key (19 M0 methods + V3A/V3B) |
| family | fuzzy / tree / linear / kernel / neural / balanced |
| n_train, n_val, n_test | split sizes |
| auc | test ROC-AUC |
| ap | test average precision (empty where scores were not archived) |
| sens_05, spec_05, f1_05, mcc_05 | metrics at threshold 0.5 |
| sens_tau, spec_tau, f1_tau, mcc_tau | metrics at validation-MCC-optimal tau |
| brier, ece | test Brier score and 10-bin ECE at threshold 0.5 |
| tau | selected threshold |
| runtime_s | per-model wall-clock seconds (empty for archived M0 rows) |
| status | ok / error |
| error | error summary when status=error, otherwise empty |

The four archived datasets reuse the accepted M0 rows after the element-wise
preprocessing-equivalence proof. gmsc M0 rows were computed under the
train-fold imputation protocol. V3-A/V3-B rows were computed for all 125
splits under the same split/seed/threshold protocol.

## predictions/{dataset}__s{seed}__f{fold}.npz

All 125 splits now have `y_val`, `y_test`, `score_val__V3A`, `score_test__V3A`,
`score_val__V3B`, `score_test__V3B`. gmsc additionally has all 19 M0 models for
validation and test; archived datasets have all 19 M0 test scores at fold 0
(validation scores only for benchmarks and FuzzyCost). Archived folds != 0
therefore contain arm scores + truth but no M0 scores, as documented in
`predictions/coverage.json` (structural v2 limitation, not an error).

## curves/{model}__{dataset}__s0__f0.json

M0: gmsc, six fuzzy models. M1 adds V3A/V3B for all five datasets. `unit` is
`epoch` for linear endpoints and `sweep` for backfitting; `train_loss` /
`val_loss` are the respective objectives and `val_auc` is validation AUC after
each sweep/epoch block. Curves are learner 1 of the 10-learner ensemble.

## ablations/{k,m,Mint,lam,tauw}.csv

`k/m/Mint`: 5 datasets x seeds[0,1] x folds[0,2] x 6 values = 120 rows,
computed under the V3 protocol.

`lam/tauw`: 160 / 140 rows = 5 datasets x seeds[0,1] x folds[0,2] x
8/7 values. The gmsc subset (32/28 values) is recomputed under the train-fold
imputation protocol; the other four datasets are reused from
`results_v2/abl_lam_v2.pkl` / `abl_tauw_v2.pkl` and marked with
`protocol=archived_v2_global_impute`. The gmsc subset is marked
`protocol=trainfold_impute_v3`. The two protocols must not be pooled without
that column.

## summary.json

`aggregate` / `per_dataset` cover all 21 models. `paired_tests` are fold-level
paired Wilcoxon tests on `(dataset, fold)` blocks (seeds averaged first).
- M1 primary contrasts: `V3A-FuzzyGAM`, `V3B-FuzzyLogit` on AUC and MCC(tau*),
  with Holm applied across the two arms (`m1_<metric>_primary`).
- Per-dataset M1 tests: raw p plus Holm across the five datasets
  (`m1_<metric>_<arm>_per_dataset`); `holm_applied` records what was done.
- M0 fuzzy-vs-logit contrasts keep their exploratory family and Holm across
  five contrasts; M0 per-dataset GAM-Logit rows are descriptive (no Holm).
- The cross-dataset mean effect is bootstrapped by resampling **datasets**
  (5 units, 2000 replicates), with every leave-one-dataset-out mean and CI in
  `cross_dataset`.
`ranks` is Friedman + Nemenyi on 25 seed-averaged blocks.

## manifest.json

Environment, package versions, M0 and V3 source hashes, arm fingerprints,
counts, verification reports and archive-reuse statements.

## Provenance and limitations

* gmsc (150,000 rows, 10 features) is the only dataset with missing inputs
  (33,655 cells in MonthlyIncome / NumberOfDependents); imputation means are
  fitted on the training fold only.
* Chinese_imputed.csv was already imputed upstream; its field types are
  inferred from value semantics because the repository ships no codebook.
* The four archived M0 datasets are not rerun; only the V3-A/V3-B arms are new
  on them. gmsc M0 was rerun in M0 under train-fold imputation.
* V3-C (combination arm), effects/interactions exports and M2 mechanism
  matrices are not part of this delivery.
