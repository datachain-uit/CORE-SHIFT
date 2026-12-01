# CORE-SHIFT

Code and aggregated results for the paper **A Confirmatory Framework for Evaluating
Coreset Selection under Course Shift in Early Course-Quality Prediction**.

Project repository: [CORE-SHIFT](https://github.com/datachain-uit/CORE-SHIFT).

## Overview

CORE-SHIFT (COReset Evaluation under course SHIFT) evaluates coreset selection for
early course-quality prediction on unseen courses. It combines a course-family
split (F1), prespecified endpoints and tests (F2), constant-predictor and
log-coverage diagnostics (F3), selection-cost accounting (F4), and more than one
learner (F5). SKQ-PC is the evaluated structured kernel quadrature selector.

## Repository structure

| Path | Contents |
|---|---|
| `src/core_shift/methods/` | SKQ-PC, component controls and upstream baseline adapters |
| `src/core_shift/training/` | Weighted learners, probabilities and course-level evaluation |
| `src/core_shift/data/` | Event features, labels, family splits and training-only preprocessing |
| `src/core_shift/statistics.py` | Paired family bootstrap and Holm adjustment |
| `configs/` | Seventeen evaluated configurations, protocol, FullTrain-B and size controls |
| `results/` | Aggregate scientific results; no enrollment-level records |
| `tests/` | Synthetic scientific and command-line tests |
| `external/upstream_repositories.json` | Source revisions required by external baseline adapters |

## Installation

The measured runtime uses Python 3.13.2, NumPy 2.2.3, pandas 2.2.3,
scikit-learn 1.6.1 and XGBoost 3.0.0. Run commands from the repository root:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
```

XGBoost requires an OpenMP runtime. On macOS, install `libomp` before running
the XGBoost tests or training commands.

External baselines additionally require the pinned upstream source checkouts:

```sh
python scripts/fetch_upstream.py
python -m pip install '.[baselines]'
python -m pip install --no-build-isolation 'goodpoints @ git+https://github.com/microsoft/goodpoints.git@181b12ade5dd02a61b65ed5cb9444c916fa3135f'
```

Upstream dependencies retain their own licenses. Their source is not vendored.
Adapters report missing or incompatible dependencies without substituting other
algorithms. CoreTab uses a one-versus-all multiclass adaptation; Moderate-DS uses
normalized tabular distances; CCS uses OOF XGBoost EL2N; Data-OOB uses stable top-k
values; kernel thinning uses classwise quotas and declared candidate pooling.
GCoreSet calls the Gonzalez implementation in a tabular benchmark source.
BDIS retains its native realized size of 13,567 rows.

## Data

Source data: [MOOCCubeX](https://github.com/THU-KEG/MOOCCubeX).
The enrollment-level derived dataset is not publicly released.
[DATA_CARD.md](DATA_CARD.md) describes E/G/A labels, P1-P4 observation points,
the family split, cohort sizes and limitations. Reconstructing event inputs
requires source access and the mappings described by the synthetic examples.

Raw feature construction accepts a JSON mapping of the eleven input argument
names in `build_phase_features` to local Parquet files. The feature tests show
their schemas. Fit feature screening, category maps and median/IQR on the
complete training pool, then transform dev and test:

```sh
core-shift features --inputs data/event_inputs.json --output data/raw_features.parquet
core-shift prepare --train data/raw_train.parquet --dev data/raw_dev.parquet \
  --test data/raw_test.parquet --output data/ready
```

The first command builds the snapshots described by its input spine. Partition
the resulting features by the fixed family assignment before the second command.
No model fitting or feature selection is performed on dev or test.

The numeric archives contain `X_learner`, `X_selector`, `y` (E/G/A as 0/1/2),
`q`, `phase`, `row_id`, `enrollment_id`, `course_id`, `course_family_id`, and
`feature_contract` (a JSON scalar defining feature order, gender encoding and
the identifier of the fitted preprocessing parameters).
Each enrollment occurs once at every observation point with a fixed label.
String arrays use Unicode rather than Python objects. The loader checks row
alignment, labels and feature dimensions; training and evaluation reject
overlapping course families. Private run outputs belong under `local_outputs/`.

## Reproducing the main experiments

The four nominal budgets are 0.5%, 1%, 2% and 5%, with
`m = round(budget * N)`. For N=527,624, the 0.5% budget is 2,638 rows.
The selector seeds are 11, 29, 47, 71 and 101. Each subset trains XGB and LR
with model seed 42. FullTrain-B uses XGB model seeds 42, 43 and 44 and LR seed 42.
The scientific parameters are in `configs/protocol.json`.

XGB uses depth 6, learning rate 0.05, at most 1,000 boosting rounds, row/column
subsampling 0.8 and minimum child weight 1. Early stopping uses dev P4 only,
with patience 50. LR uses C=0.1, tolerance 1e-4, at most 1,000 iterations and
the newton-cholesky solver. Its scaler fits only selected training rows;
gender categories are defined using the complete training pool. LR inference
uses float64. Both learners use natural class frequencies and relative subset
weights normalized to mean 1.

For one seed and method:

```sh
core-shift select --train data/ready/train.npz --config configs/skq_pc_sqrt.json \
  --seed 11 --budget 0.005 --output local_outputs/sqrt_selection.npz
core-shift train --train data/ready/train.npz --dev data/ready/dev.npz \
  --selection local_outputs/sqrt_selection.npz --learner xgb \
  --output local_outputs/sqrt_xgb.joblib
core-shift evaluate --data data/ready/test.npz --model local_outputs/sqrt_xgb.joblib \
  --output local_outputs/sqrt_xgb_metrics.json --losses local_outputs/sqrt_xgb_losses.npz
```

Repeat selection for each seed and replace the config to evaluate the other
methods. A single selection is reused by both learners. `--learner lr` enables
the training-pool one-hot encoding and float64 LR path. Uniform-weight and
matched-quota controls require `--source-selection` from the square-root method;
their cost includes the source selection. Size controls use `--rows 13567` or
`--rows 13569`, corresponding to actual BDIS size and the separate requested-size
comparison. FullTrain-B uses `configs/full_training.json --budget 1`.

For paired inference, align row-level loss archives across all fixed seeds,
stacking the `loss` arrays into seed-by-row matrices. The two methods may have
different numbers of model seeds, as for FullTrain-B. Rows and family/point
metadata must be identical. Bootstrap whole course families jointly across
P1-P4, with 2,000 draws and seed 20261102:

```sh
core-shift bootstrap --a local_outputs/sqrt_all_seeds.npz \
  --b local_outputs/uniform_all_seeds.npz --output local_outputs/contrast.json
```

Use `--margin 0.010` for K5 noninferiority. Apply
`core_shift.statistics.holm_adjust` separately to the five primary XGB p-values
and five EC p-values. LR and other diagnostics remain descriptive. These commands
are reconstruction interfaces; the supplied aggregate results are not rewritten
when they run.

## Method and endpoint codes

| Code or method ID | Name in the paper |
|---|---|
| C01 / `c01_uniform_random` | Uniform random |
| C02 / `c02_stratified_random` | Class-stratified random |
| C03 / `c03_phase_class_random` | Point-class stratified random |
| C03m / `c03_matched_skq_pc` | Matched-quota random |
| `n_gcoreset_benchmark` | GCoreSet |
| `n_bdis_native` | BDIS |
| `b_moderate_ds_adapted` | Moderate-DS |
| `a_coretab_xgb_ova` | CoreTab |
| `b_ccs_oof_xgb_adapted` | CCS |
| `b_dataoob_official` | Data-OOB |
| `b_kernel_thinning_classwise` | Kernel thinning |
| `skq_pc` | SKQ-PC, proportional |
| `skq_pc_lrq_sq` | SKQ-PC, proportional + difficulty |
| sqrt / `skq_pc_sqrt` | SKQ-PC, square-root |
| A2 / `a2_skq_pc_class_only` | Class-only strata |
| A3 / `a3_skq_pc_sqrt_random` | Random within cells |
| A4 / `a4_skq_pc_uniform_weights` | Uniform weights within strata |
| B / `c00_full_train` | FullTrain-B; configuration: [`configs/full_training.json`](configs/full_training.json) |
| UL | Prior-corrected log loss, averaged equally over P1-P4 |
| EC | Course-level absolute quality error, for course runs with at least 30 enrollments |
| K1-K5 | Square-root minus C01, C03m, A2, A4 and FullTrain-B, respectively |

K1-K4 test superiority; K5 tests noninferiority with margin 0.010. A negative
contrast favors square-root selection. A `c` suffix denotes the EC contrast.
For `skill_vs_constant.csv`, the sign is reversed: constant minus FullTrain-B,
so positive skill favors the fitted model. Confidence intervals are 95% family
bootstrap intervals. No inference of equivalence follows from an interval
containing zero.

The noninferiority margin is based on 5% of the dev improvement over the
constant training-prior predictor: `0.05 * (0.6678 - 0.4762)` is approximately
0.0096, rounded to the prespecified margin 0.010. The dev constant-predictor
loss and its aggregate class counts are in `constant_predictor.json`.

S1a restricts enrollments to windows ending no later than the last recorded
exercise timestamp. S1b restricts course runs to openings before the late-start
month (November 2020). They rescore saved predictions without refitting. S2 reports power and
null-centered bootstrap checks. R1 is an exploratory family cross-fitting
analysis within training data; it is not an additional held-out test.

## Results

| File in `results/` | Paper content |
|---|---|
| `benchmark_xgb_0p5.csv` | Table 3: 17 configurations and FullTrain-B, dev/test loss, EC, raw AUC/ECE, selected E rows and median selection time |
| `dev_performance.csv` | Dev/test means for eighteen configurations per learner, including FullTrain-B |
| `confirmatory_contrasts.csv` | Primary and EC K1-K5 contrasts, intervals and Holm p-values |
| `budget_curves.json` | Budget curves and family confidence intervals |
| `component_controls.csv` | Herding/weighting component comparison for both learners |
| `skill_vs_constant.csv`, `constant_predictor.json` | Full test, S1a/S1b and R1 skill; constant prior and course-error reference |
| `power_and_null_bootstrap.csv` | MDE, standard errors, family-specific Holm-adjusted null-centered p-values and diagnostic decisions |
| `course_level_reference.csv` | Oracle and constant course-level references; square-root selection is better than the constant predictor on 56 of 109 eligible runs |
| `course_run_concentration.json` | Largest enrollment share and effective course-run count across all test runs |
| `feature_missingness.csv` | Feature missingness, means and standardized differences before imputation |
| `activity_by_start_month.csv`, `log_events_by_month.csv` | Enrollment and event coverage by month |
| `observed_subset_performance.csv`, `observed_subset_contrasts.csv` | S1a/S1b performance and contrasts for XGB and LR |
| `cross_fitting_performance.csv`, `cross_fitting_contrasts.csv` | Exploratory R1 performance and contrasts for XGB and LR |
| `resource_costs.csv` | Selection, fit, model-load and prediction component timings |
| `size_matched_performance.csv` | Performance at 13,567 and 13,569 rows, including unchanged native BDIS |
| `per_run_endpoints.csv` | Aggregate endpoints per method, learner, selector/model seed and budget |

Loss and EC entries are means across observation points and fixed seeds.
Benchmark AUC and 15-bin ECE use raw test probabilities. Selection seconds are
medians across selector seeds; selected E counts are means. FullTrain-B uses
three XGB model seeds. In the cost file, all four timing fields are seconds.
The timing columns are `selection_seconds`, `fit_seconds`, `model_load_seconds`
and `prediction_seconds`. Measurements use a four-thread Apple M4 CPU setup.
Selection and XGB fitting times come from the same measurement session. The
median square-root selection time is 10.355 seconds; median full-data and
subset XGB fits take 8.209 and 0.518 seconds. The break-even reuse count is
`k* = 10.355 / (8.209 - 0.518) = 1.35 fits`. The float64 LR refit belongs to a
separate measurement session and is not used in this XGB break-even calculation.

The rank correlation between dev and test log loss is 0.38 for XGB and 0.68 for
LR, using all eighteen configurations in `dev_performance.csv` for each learner.
The course-composition oracle has EC 0.0642; it uses true class shares and
training class-conditional quality means, and is not a universal lower bound.

In `power_and_null_bootstrap.csv`, `p_holm_null` applies Holm adjustment to
`p_null` separately within the five UL and five EC hypotheses.
`decision_null_bootstrap` is `reject_null` when this diagnostic adjusted p-value
is below 0.05. For K5 and K5c, the null concerns noninferiority at the stated
margin. For K3, the null-centered diagnostic gives adjusted p = 0.047, compared
with 0.215 under the prespecified procedure. Confirmatory conclusions continue
to use the prespecified procedure in `confirmatory_contrasts.csv`;
`confirmatory_result_changed` therefore remains false. `reproduction_max_diff`
compares the saved and reproduced calculations; it is not a decision flag.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

## Contact

Thu Nguyen, thunta@uit.edu.vn
