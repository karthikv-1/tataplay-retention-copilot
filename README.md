# Tata Play Subscriber Retention & Support Copilot

## Overview

This repository contains the Tata Play Subscriber Retention & Support Copilot across four parts:

- Part A (`part_a.py`, `sql/queries.sql`): audits raw exports, cleans `subscribers.csv` and `recharges.csv` without imputing missing values, stores clean tables in `data/clean/` and SQLite (`data/tataplay.db`), and runs four SQL queries.
- Part B (`features.py`, `part_b.py`): adds point-in-time recharge features as of `2026-03-31`, runs a 60/20/20 stratified split, tests target leakage, tunes `LogisticRegression` and `RandomForestClassifier` with 5-fold CV, selects cost-optimal thresholds on validation, scores the test set once, and saves `outputs/churn_model.joblib` and `outputs/test_scores.csv`.
- Part C (`part_c.py`): runs K-means clustering (`K=2..8`, choosing `K=4`), checks manual centroid assignment against `kmeans.predict`, evaluates viewing collinearity, tunes `Ridge` and `Lasso` spend models with a 5-subsample stability test, and ranks top-15 revenue at risk in `outputs/retention_priority.csv`.
- Part D (`llm_client.py`, `part_d_tickets.py`, `rag_policy.py`, `part_d_rag.py`, `copilot.py`): implements `call_llm` with HTTP 429 retries and an `LLM_MODE=live` toggle, runs ticket classification and Pydantic extraction with retries, evaluates ChromaDB policy RAG and chunk-size sensitivity, and builds 15 validated retention briefs in `outputs/retention_briefs.jsonl`.

Versions used: Python `3.11.18`, `pandas 3.1.1`, `numpy 2.4.6`, `scikit-learn 1.9.1`, `pydantic 2.14.4`, `langchain-core 1.8.4`, `chromadb 1.5.9`, `sentence-transformers 6.3.0`, `joblib 1.6.0`, `requests 2.34.2`, SQLite `3.54.1`. `generate_data.py` and `mock_llm.py` are committed unmodified.

## Reproduce

Run from the repo root on branch `main` (requires Python 3.11 or 3.12):

1. Create and activate the virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
2. Install pinned dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Generate the raw synthetic data and policy files:
   ```bash
   python generate_data.py
   ```
   Last output line: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`
4. Run Part A (audit, clean, SQLite DB, SQL queries):
   ```bash
   python part_a.py
   ```
5. Run Part B (features, leakage test, CV tuning, threshold selection, test scoring):
   ```bash
   python part_b.py
   ```
6. Run Part C (K-means, collinearity, spend regression, stability test, revenue at risk):
   ```bash
   python part_c.py
   ```
7. Run Part D tasks 1-3 (client demos, ticket classification, Pydantic extraction):
   ```bash
   python part_d_tickets.py
   ```
8. Run Part D task 4 (RAG retrieval eval, grounded vs ungrounded, 200/30 chunk ablation):
   ```bash
   python part_d_rag.py
   ```
9. Run Part D task 5 (generate 15 validated retention briefs):
   ```bash
   python copilot.py
   ```

## Part A

### 1. Setup

Created `.venv` (Python 3.11.18), froze dependencies into `requirements.txt` with `pip freeze`, added `.gitignore` (`.env`, `.venv/`, `venv/`, `__pycache__/`, `*.py[cod]`, `*$py.class`, `.DS_Store`, `.pytest_cache/`), and verified `generate_data.py` prints `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. Both supplied files (`generate_data.py` and `mock_llm.py`) are unmodified.

### 2. Raw Data Audit

`data/raw/subscribers.csv`: shape `(2415, 17)`

| Column | Dtype | Missing Count | Missing % |
|---|---|---|---|
| `subscriber_id` | `str` | 0 | 0.00% |
| `city` | `str` | 0 | 0.00% |
| `plan_id` | `str` | 0 | 0.00% |
| `tenure_months` | `int64` | 0 | 0.00% |
| `age` | `float64` | 99 | 4.10% |
| `payment_mode` | `str` | 116 | 4.80% |
| `auto_renew` | `str` | 0 | 0.00% |
| `add_on_count` | `int64` | 0 | 0.00% |
| `monthly_recharge_inr` | `int64` | 0 | 0.00% |
| `hours_watched_per_week` | `float64` | 0 | 0.00% |
| `hd_hours_per_week` | `float64` | 0 | 0.00% |
| `sports_hours_per_week` | `float64` | 0 | 0.00% |
| `channels_watched` | `int64` | 0 | 0.00% |
| `support_calls_90d` | `int64` | 0 | 0.00% |
| `closure_request_logged` | `str` | 0 | 0.00% |
| `next_cycle_recharge_inr` | `float64` | 516 | 21.37% |
| `churned` | `int64` | 0 | 0.00% |

`data/raw/recharges.csv`: shape `(13055, 6)`

| Column | Dtype | Missing Count | Missing % |
|---|---|---|---|
| `recharge_id` | `str` | 0 | 0.00% |
| `subscriber_id` | `str` | 0 | 0.00% |
| `recharge_date` | `str` | 0 | 0.00% |
| `amount_inr` | `str` | 0 | 0.00% |
| `status` | `str` | 0 | 0.00% |
| `channel` | `str` | 0 | 0.00% |

Raw summary counts:
- Subscribers: `2,415` rows, `15` exact duplicate rows, `2,400` distinct `subscriber_id`, `99` blank `age`, `6` `age` values outside `10-100`, `116` blank `payment_mode`, `22` distinct raw `city` spellings, `6` distinct raw `auto_renew` spellings, `516` blank `next_cycle_recharge_inr`.
- Recharges: `13,055` rows, `60` exact duplicate rows, `12,995` distinct `recharge_id`, `366` `amount_inr` values that are not plain numbers, `6` distinct raw `status` spellings, `10` rows whose `subscriber_id` does not exist in `subscribers.csv`.

### 3. Cleaning Rules

No missing value was filled in Part A. Missing-value imputation happens inside the Part B pipeline after the train/validation/test split so test and validation rows never influence training statistics.

| Table | Rule | Changed | Result |
|---|---|---|---|
| `subscribers` | Drop exact duplicates | 15 rows removed | 2,400 rows remain |
| `subscribers` | Trim, lowercase, map city spellings to 7 canonical names | 892 values | Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156 |
| `subscribers` | Map `auto_renew` (`Y`/`yes` -> `Yes`, `N`/`no` -> `No`) | 695 values | No 1,355, Yes 1,045 |
| `subscribers` | Set `age` outside `10-100` to missing | 6 values | 104 missing `age`, 114 missing `payment_mode` remain; 514 churned (21.42%) |
| `recharges` | Drop exact duplicates | 60 rows removed | 12,995 rows remain |
| `recharges` | Drop rows with unknown `subscriber_id` | 10 rows removed | 12,985 rows remain |
| `recharges` | Lowercase and strip `status` | 5,099 values | `success` 11,442, `failed` 1,422, `pending` 121 |
| `recharges` | Convert `amount_inr` to integer; rebuild non-numeric strings from subscriber `monthly_recharge_inr` | 364 amounts rebuilt | Total successful recharge amount: `INR 6,457,573` |
| `recharges` | Parse `recharge_date` as `YYYY-MM-DD` | 12,985 dates | Saved clean CSVs and SQLite tables in `data/tataplay.db` |

### 4. SQL Queries (`sql/queries.sql`)

Q1 (revenue by plan, successful recharges):

| `plan_name` | `total_revenue_inr` | `avg_recharge_inr` | `distinct_subscribers` |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Pandas `groupby` check on `Premium` matched Q1: `total_revenue_inr = 1,471,199`, `avg_recharge_inr = 860.35`, `distinct_subscribers = 339`.

Q2 (subscribers with no successful recharge): `76` subscribers (`68` with `tenure_months = 0`). An `INNER JOIN` requires matching rows in both tables, so any subscriber without a successful recharge would fail the join condition and silently vanish from the result. A `LEFT JOIN` keeps all subscribers with `NULL` in the recharge columns so `WHERE r.recharge_id IS NULL` finds those 76 accounts.

Q3 (ranking within each city):

| City | `RANK() = 1` Count | `ROW_NUMBER() = 1` Count |
|---|---|---|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

First four Kolkata rows:

| `subscriber_id` | `total_amount_inr` | `RANK()` | `DENSE_RANK()` | `ROW_NUMBER()` |
|---|---|---|---|---|
| `TP00074` | 6,876 | 1 | 1 | 1 |
| `TP00917` | 6,876 | 1 | 1 | 2 |
| `TP00143` | 6,582 | 3 | 2 | 3 |
| `TP01355` | 6,582 | 3 | 2 | 4 |

For "the top spender per city", use `RANK()` (at `rank_val = 1`), because `ROW_NUMBER()` breaks ties arbitrarily and drops co-leaders like `TP00917`, while `DENSE_RANK()` ties at 1 like `RANK()` but compresses subsequent rank numbers instead of preserving true position gaps after ties.

Q4 (running total for `TP00010`, 5 rows, ends at `2,490`):

| `recharge_id` | `recharge_date` | `amount_inr` | `running_total_inr` |
|---|---|---|---|
| `R000053` | `2025-10-15` | 498 | 498 |
| `R000055` | `2025-12-15` | 498 | 996 |
| `R000056` | `2026-01-15` | 498 | 1,494 |
| `R000057` | `2026-02-15` | 498 | 1,992 |
| `R000058` | `2026-03-13` | 498 | 2,490 |

## Part B

### 1. Problem Framing

| Question | Answer |
|---|---|
| Decision driven | Which active subscribers receive a proactive retention offer before April 2026. |
| Who acts and how | Retention desk contacts flagged high-risk subscribers with targeted offers instead of doing nothing or blanket discounting. |
| Exact target column | `churned` (`1` if cancelled in April 2026, `0` otherwise). |
| Target type | Binary category (`0` / `1`). |
| Cost of wrong predictions | Missing a churner (FN) costs `INR 1,200`; offering a deal to a stayer (FP) costs `INR 300`. |

Class balance: `514` of `2,400` (`21.42%`).

### 2. Modelling Table, Split & Leakage

Joined `n_success_6m`, `n_failed_6m`, and `recency_days` from clean recharges up to `2026-03-31` (`recency_days` missing for `76` subscribers; subscribers with no recharge rows get `0` for both counts).
- 12 numeric features: `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`.
- 4 categorical features: `city`, `plan_id`, `payment_mode`, `auto_renew`.

Three-way stratified split (`random_state=42`):
- Train: `1,440` rows (`308` churners)
- Validation: `480` rows (`103` churners)
- Test: `480` rows (`103` churners)
- Purpose: training fits transformers and CV models, validation compares models and selects the decision threshold, and test is evaluated once at the end to report final performance.

Leakage columns excluded: `closure_request_logged` (recorded during departure in the label window) and `next_cycle_recharge_inr` (known only after the next cycle completes).

| `RandomForestClassifier(n_estimators=100, random_state=42)` | Val Accuracy | Val F1 (Churn) |
|---|---|---|
| With leakage (`closure_request_logged` + `next_cycle_recharge_inr`) | 0.9833 | 0.9612 |
| Without leakage (pre-cutoff features only) | 0.8229 | 0.5143 |

Neither leaked column exists at prediction time on `2026-03-31`, because closure logs and next-cycle payments happen during or after the churn event. Deploying the leaky model would collapse in production whenever upcoming churners have not yet canceled or skipped renewal.

### 3. Preprocessing Without Leakage

`ColumnTransformer` (fitted on training rows only): median imputation + `StandardScaler` for numeric columns, most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categoricals.
- Output columns: `31` (`0` NaNs remaining in transformed train/val/test).
- Learned training median `age`: `38.0`.
- Learned training scaler mean `tenure_months`: `22.6528` vs full-data mean `22.4600`. They differ because the scaler is fit solely on the `1,440` training rows so validation and test rows do not leak into the scaling statistics.

### 4. Baselines & Depth Sweep (Validation Set)

| Model | Train Accuracy | Val Accuracy | Val Precision | Val Recall | Val F1 |
|---|---|---|---|---|---|
| Majority class (always stays) | - | 0.7854 | 0.0000 | 0.0000 | 0.0000 |
| `LogisticRegression(max_iter=1000)` | - | 0.8333 | 0.6456 | 0.4951 | 0.5604 |
| Unrestricted `DecisionTreeClassifier(random_state=42)` | 1.0000 | 0.7500 | - | - | 0.4595 |
| Default `RandomForestClassifier(n_estimators=100, random_state=42)` | 1.0000 | 0.8229 | 0.6250 | 0.4369 | 0.5143 |

`DecisionTreeClassifier(random_state=42)` `max_depth` sweep:

| `max_depth` | Train Accuracy | Val F1 |
|---|---|---|
| 1 | 0.8146 | 0.4339 |
| 2 | 0.8319 | 0.4129 |
| 3 | 0.8389 | 0.4076 |
| 4 | 0.8438 | 0.4217 |
| 5 | 0.8625 | 0.5288 |
| 6 | 0.8826 | 0.5446 |
| 7 | 0.9076 | 0.4880 |
| 8 | 0.9243 | 0.4893 |
| 9 | 0.9437 | 0.4679 |
| 10 | 0.9569 | 0.4404 |

Beyond depth `6`, training accuracy climbs to `0.9569` while validation F1 peaks at `0.5446` (`depth=6`) and drops to `0.4404`, showing overfitting. A greedy tree keeps partitioning small, noisy pockets of training data that do not generalize to unseen subscribers.

### 5. Cross-Validated Tuning (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `scoring="f1"`)

| Model | Combinations | Fits | Best Parameters | Mean CV F1 | Std CV F1 |
|---|---|---|---|---|---|
| Logistic Regression | 5 | 25 | `C=100` | 0.5073 | 0.0352 |
| Random Forest | 45 | 225 | `max_depth=8, max_features=5, n_estimators=100` | 0.4385 | 0.0614 |

Logistic regression is more consistent across folds (`std = 0.0352` vs `0.0614`), which matters because lower fold-to-fold variance reduces the risk of performance swings on new cohorts.

### 6. Cost-Optimal Thresholds & Test Evaluation

Validation sweep (`0.10` to `0.90` step `0.05`, cost = `1200*FN + 300*FP`):
- Random Forest optimal validation threshold: `0.30` (validation cost `INR 53,100`)
- Logistic Regression optimal validation threshold: `0.20` (validation cost `INR 56,400`)

Test set (`480` rows, `103` churners):

| Model / Policy | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Test Cost (INR) |
|---|---|---|---|---|---|---|---|---|---|
| No action | - | 377 | 0 | 103 | 0 | 0.0000 | 0.0000 | 0.0000 | 123,600 |
| Offer everybody | - | 0 | 377 | 0 | 103 | 0.2146 | 1.0000 | 0.3533 | 113,100 |
| Tuned Random Forest | 0.30 | 310 | 67 | 29 | 74 | 0.5248 | 0.7184 | 0.6066 | 54,900 |
| Tuned Logistic Regression | 0.20 | 275 | 102 | 17 | 86 | 0.4574 | 0.8350 | 0.5911 | 51,000 |

Model choice (decided from validation cost): we selected the tuned Random Forest (`threshold = 0.30`) because it achieved the lower validation cost (`INR 53,100` vs `INR 56,400`) along with higher precision (`0.5248` vs `0.4574`) and higher F1 (`0.6066` vs `0.5911`). While Logistic Regression gives simpler additive coefficients to explain to the retention desk, Random Forest captures non-linear interactions such as frequent support calls paired with disabled auto-renew and keeps outreach volume lower (`141` calls vs `188`). To keep decisions understandable, we inspect top feature importances and pair scores with subscriber facts in Part D briefs.

Acceptance bars passed on test set: cost `INR 54,900` (`44.42%` of no-action `<= INR 74,160`), recall `0.7184` (`>= 0.55`), F1 `0.6066` (`>= 0.50`).

### 7. Feature Explanations, Persistence & Non-Leakage Statement

Top 5 Random Forest `feature_importances_`:

| Feature | Importance | Business Reading |
|---|---|---|
| `num__support_calls_90d` | 0.1961 | Recent support calls strongly signal unresolved issues and churn risk. |
| `num__recency_days` | 0.0906 | Longer gaps since the last successful recharge indicate disengagement. |
| `num__tenure_months` | 0.0818 | Longer-tenured subscribers churn less often. |
| `num__n_success_6m` | 0.0786 | Regular successful payments reflect account stability. |
| `num__hd_hours_per_week` | 0.0668 | Higher HD viewing reflects stronger product engagement. |

Selected Logistic Regression coefficients:
- `num__support_calls_90d`: `+1.0747` (positive; more calls raise churn odds)
- `num__tenure_months`: `-0.5112` (negative; longer tenure lowers churn odds)
- `num__n_failed_6m`: `+0.2111` (positive; failed payments raise churn odds)
- `cat__auto_renew_No`: `+0.2890` (positive; manual renewal raises churn odds)
- `num__hours_watched_per_week`: `-0.0431` (negative; higher viewing lowers churn odds)

Saved selected pipeline to `outputs/churn_model.joblib`, confirmed `joblib.load` matches original test predictions exactly, and wrote `480` rows to `outputs/test_scores.csv` (`subscriber_id, churn_probability, churned`).

No imputer, scaler, encoder, CV search, or threshold search ever saw test rows. Order of use: (1) fit preprocessing and CV grids on `train` (`1,440`), (2) tune models and pick threshold on `val` (`480`), (3) evaluate once on `test` (`480`).

## Part C

### 1. K-Means Clustering (`StandardScaler`, `n_init=10`, `random_state=42`)

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 3,728.22 | 0.4199 |
| 3 | 2,812.96 | 0.3464 |
| 4 | 2,193.93 | 0.3400 |
| 5 | 1,781.09 | 0.3434 |
| 6 | 1,502.48 | 0.3440 |
| 7 | 1,292.83 | 0.3638 |
| 8 | 1,191.42 | 0.3355 |

Chosen `K = 4` from `{3, 4, 5}`: inertia drops sharply through `K=4` (`3,728.22 -> 2,812.96 -> 2,193.93`) before flattening (`1,781.09` at `K=5`), and `4` clusters separate `Premium` and `At-Risk` accounts cleanly. `K=8` always has lower inertia than `K=2` because adding centroids monotonically reduces within-cluster squared distance, while `K=2` scores highest on silhouette (`0.4199`) simply by dividing high-usage veterans from everyone else. Neither metric alone selects `K`, because inertia always rewards more clusters while silhouette favors coarse two-way splits over useful retention segments.

### 2. Segment Profiles & Manual Assignment (`outputs/segments.csv`)

Cluster IDs (`0-3`) are arbitrary unordered labels assigned by clustering; `churned` is used only to profile finished segments.

| `segment_id` | `segment_name` | Size | Mean Tenure | Mean Hours/Wk | Mean Recharge (INR) | Churn Rate | Action |
|---|---|---|---|---|---|---|---|
| 0 | `Budget Light` | 593 | 23.58 | 7.08 | 301.33 | 22.43% | Low-cost retention nudges and trial add-ons |
| 1 | `Loyal Family` | 543 | 34.16 | 22.24 | 559.73 | 13.44% | Cross-sell HD and sports packs |
| 2 | `Premium` | 480 | 34.20 | 33.64 | 942.32 | 10.62% | Priority support and loyalty perks |
| 3 | `At-Risk` | 784 | 6.32 | 14.85 | 513.51 | 32.78% | Onboarding calls, auto-renew setup, early save offers |

Hand assignment for `(tenure=4, hours=15, monthly_recharge=520)`:
- Scaler mean `[22.4600, 18.3592, 557.3012]`, scale `[15.3034, 10.4135, 261.0459]`
- Scaled vector: `[(4 - 22.4600)/15.3034, (15 - 18.3592)/10.4135, (520 - 557.3012)/261.0459] = [-1.2063, -0.3226, -0.1429]`
- Euclidean distances to centroids: Segment `3` (`At-Risk`) = `0.1529`, Segment `0` (`Budget Light`) = `1.7083`, Segment `1` (`Loyal Family`) = `2.0937`, Segment `2` (`Premium`) = `3.1170`.
- Nearest centroid is Segment `3` (`At-Risk`, distance `0.1529`), matching `kmeans.predict(...) -> [3]`.

### 3. Collinearity, Spend Regression & Stability

(a) Viewing correlation matrix (`2,400` rows):

| Feature | `hours_watched_per_week` | `hd_hours_per_week` | `sports_hours_per_week` | `channels_watched` |
|---|---|---|---|---|
| `hours_watched_per_week` | 1.0000 | 0.9788 | 0.9469 | 0.9378 |
| `hd_hours_per_week` | 0.9788 | 1.0000 | 0.9267 | 0.9208 |
| `sports_hours_per_week` | 0.9469 | 0.9267 | 1.0000 | 0.8914 |
| `channels_watched` | 0.9378 | 0.9208 | 0.8914 | 1.0000 |

Pairs with `|r| > 0.9`: `hours-hd` (`0.9788`), `hours-sports` (`0.9469`), `hours-channels` (`0.9378`), `hd-sports` (`0.9267`), `hd-channels` (`0.9208`). (`sports-channels` is `0.8914`.)

(b) Spend regression (`churned=0`, `1,508` train / `378` test rows):

| Model | Best Alpha | CV R² | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|---|
| `LinearRegression` | - | - | 0.9930 | 20.1567 | 24.7015 |
| `Ridge` | 0.01 | 0.9941 | 0.9930 | 20.1564 | 24.7010 |
| `Lasso(max_iter=10000)` | 0.10 | 0.9941 | 0.9930 | 20.1135 | 24.6488 |

(c) Lasso standardized coefficients: `monthly_recharge_inr = 269.6000`, `hd_hours_per_week = 30.9803`, `sports_hours_per_week = 23.8672`, `support_calls_90d = -0.9309`, and exact zeros on `tenure_months`, `hours_watched_per_week`, and `channels_watched`. Because `hours_watched_per_week` and `channels_watched` correlate above `0.92` with `hd_hours_per_week` and `sports_hours_per_week`, they add almost no unique signal beyond what those two predictors already carry. Under an L1 penalty, Lasso keeps the stronger predictive variables and shrinks the redundant correlated features (along with non-predictive `tenure_months`) cleanly to zero without losing R².

(d) 5-subsample stability experiment (`k=0..4`, 80% of `X_train`, standardized coefficient of `hours_watched_per_week`):
- OLS coefficients: `[-5.7315, -1.7122, -4.8386, -7.7364, -4.7335]`, population std (`ddof=0`) = `1.9451` (sample std `ddof=1` = `2.1747`)
- Ridge (`alpha=30`) coefficients: `[13.2598, 15.5537, 13.5812, 13.0237, 13.7861]`, population std (`ddof=0`) = `0.8955` (sample std `ddof=1` = `1.0012`)
- Takeaway: when predictors are strongly collinear, unregularized OLS weights swing wildly across subsamples (even flipping sign), so individual OLS coefficients cannot be trusted as causal feature effects.

### 4. Revenue at Risk (`outputs/retention_priority.csv`)

Top 15 test subscribers ranked by `revenue_at_risk_inr`:

| `subscriber_id` | `churn_probability` | `predicted_next_recharge_inr` | `revenue_at_risk_inr` | `segment_name` | `churned` |
|---|---|---|---|---|---|
| `TP00798` | 0.817617 | 973.55 | 795.99 | Premium | 1 |
| `TP02346` | 0.727023 | 1012.06 | 735.79 | Premium | 1 |
| `TP02228` | 0.582773 | 1194.10 | 695.89 | Premium | 1 |
| `TP00923` | 0.531902 | 1298.76 | 690.81 | Premium | 1 |
| `TP00986` | 0.704551 | 908.66 | 640.20 | At-Risk | 1 |
| `TP00453` | 0.575806 | 1037.07 | 597.15 | At-Risk | 1 |
| `TP00061` | 0.688686 | 866.39 | 596.67 | At-Risk | 1 |
| `TP01620` | 0.653276 | 893.39 | 583.63 | At-Risk | 1 |
| `TP00188` | 0.657227 | 784.09 | 515.33 | Loyal Family | 1 |
| `TP02317` | 0.442878 | 1116.04 | 494.27 | Premium | 1 |
| `TP01548` | 0.366243 | 1320.75 | 483.72 | Premium | 0 |
| `TP01015` | 0.402137 | 1195.13 | 480.61 | Premium | 0 |
| `TP00834` | 0.651290 | 726.82 | 473.37 | At-Risk | 1 |
| `TP00447` | 0.443485 | 1059.25 | 469.76 | At-Risk | 0 |
| `TP02113` | 0.745417 | 621.59 | 463.34 | Loyal Family | 1 |

Total revenue at risk (top 15): `INR 8,716.53`; `12` of `15` actually churned (passes `>= 9` bar). This list is built from held-out test subscribers whose outcome is already known, so it illustrates the ranking method rather than serving as a forward-looking evaluation.

## Part D

### 1. Chat API Client (`llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` sets `Authorization: Bearer ...` and `Content-Type: application/json`, sends `model="openai/gpt-4o-mini"`, retries only HTTP `429` up to 3 times (`0.05 * 2**n` seconds), raises immediately on `400`, `401`, and `404`, and warns when `finish_reason == "length"`. Setting `LLM_MODE=live` and `OPENROUTER_API_KEY` in the environment (kept in `.env`, never committed) switches `call_llm` from `mock_llm.post` to `requests.post` against the real endpoint (`LLM_API_URL` optional).

Demonstrations (`mock_llm.reset()` before each):
- (a) Missing `Authorization` header raised `401`; wrong URL raised `404`.
- (b) `max_tokens=3` returned `"I am"` with `finish_reason="length"`.
- (c) Asking `"What is my name?"` alone returned `"I do not know your name."`; including `"My name is Asha."` plus an assistant reply returned `"Your name is Asha."`.
- (d) `30` calls in a loop hit `3` rate limits (`429`) and recovered across `33` total `post()` calls.

### 2. Ticket Classification (`outputs/ticket_classification.csv`)

Run on `146` readable tickets (4 `"..."` tickets dropped), `mock_llm.reset()` before each prompt:

| Prompt | Valid Labels | Correct | Accuracy | Recovered 429s |
|---|---|---|---|---|
| Weak | 0 / 146 | 0 / 146 | 0.00% | 18 |
| Strong zero-shot | 146 / 146 | 123 / 146 | 84.25% | 18 |
| Few-shot (13 examples) | 146 / 146 | 142 / 146 | 97.26% | 18 |

Remaining 4 few-shot errors (each contains two competing intents or a negated intent):

| `ticket_id` | Ticket Text | `true_category` | `few_shot` |
|---|---|---|---|
| `T0041` | `Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan.` | `plan_change` | `billing` |
| `T0094` | `I want to cancel my subscription because the picture keeps freezing.` | `cancellation` | `signal` |
| `T0110` | `Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night.` | `signal` | `cancellation` |
| `T0136` | `Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help.` | `signal` | `cancellation` |

Fix: add few-shot examples covering mixed-intent and negated clauses (`"do not want to cancel"` -> `signal`, `"recharge went through fine, now move to..."` -> `plan_change`), and instruct the model to classify the actionable primary request rather than negated topics or background symptoms. Chain-of-thought prompting is worth its extra token cost on multi-step reasoning or complex policy logic, but it is unnecessary here because single-label triage on short tickets adds latency and token cost without helping accuracy when only a bare label is needed.

### 3. Validated Extraction (`outputs/ticket_extractions.jsonl`)

Pydantic `TicketRecord` checks:
- `urgency="3"` -> coerced to integer `3` (`int`).
- `urgency=9` -> `ValidationError` on field `['urgency']`, type `less_than_equal`.
- `category="refund"` -> `ValidationError` on field `['category']`, type `literal_error`.

Extraction across all `150` tickets (`max 2` retries):
- Outcomes: `118` valid on attempt 1, `28` valid after 1 retry, `4` `manual_review` (`T0018`, `T0059`, `T0104`, `T0141`, the four `"..."` tickets).
- `32` first-attempt failures: `16` non-valid JSON (`12` chatty prose + `4` unreadable `"..."`) and `16` schema violations (`6` with `urgency=7`, `10` with invalid `category="Billing Issue"`).
- `23` `429` responses recovered (`209` total `post` calls); among the `146` valid records, `31` have `wants_refund=true` and `75` have `subscriber_id=null`.
- In production, `manual_review` tickets go to a human support queue with their raw text so an agent can handle them without crashing the batch job.

### 4. Policy RAG Assistant (`outputs/rag_eval.csv`)

- (a) `chunk_text(400, 60)` produced `13` chunks: cancellation `2`, plan change `3`, recharge and refund `3`, retention offers `3`, technical support `2`.
- (b) Stored in `chromadb.Client()` with `hnsw:space="cosine"` (`similarity = 1 - distance`) using `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`.
- (c) Retrieval on `16` questions (`policy_eval.csv`):
  - Answerable (`12`): top-3 hits `12 of 12`, top-1 hits `12 of 12`, top-1 similarity range `0.3340` to `0.6366` (mean `0.5135`).
  - Unanswerable (`4`): `0.0694` (cricket), `-0.0466` (paneer), `0.2954` (student discount), `0.3037` (`"Is international roaming available on the mobile app?"`).
  - Keyword baseline (`mock_llm.STOP` removed): `9 of 12` top-1 correct.
  - Dense embeddings outperform keyword overlap because they match paraphrases (`"top-up"`/`"money"` to `"recharge"`/`"amount"`, `"cheaper"` to `"downgrade"`) that exact token matching misses. The closest unanswerable query is `"Is international roaming available on the mobile app?"` (`0.3037`) because words like `"mobile app"` and `"available"` sit near plan/app support text in embedding space even though roaming is absent.
- (d) Threshold and grounding:
  - Threshold: `0.3188` (midpoint between `0.3037` and `0.3340`), with a narrow `0.0303` margin where small embedding shifts could flip borderline out-of-scope queries.
  - Grounded (`0.3188` gate + `only` + `context`): `12 of 12` answerable answers contain the expected fact; `4 of 4` unanswerable queries return `"I don't have enough information to answer that."` without calling the LLM.
  - Ungrounded (`POLICY ASSISTANT. Answer the question.`, no threshold): all `16` questions return the same invented answer (`"As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."`).
- (e) `size=200, overlap=30`: `25` chunks; expected fact appears in top-3 for `11 of 12` questions (`400/60`: `12/12`), and `8 of 12` grounded answers contain it (`400/60`: `12/12`). Smaller chunks split sentences across boundaries, separating numeric facts from query keywords and leaving incomplete fragments that miss the expected answer.

### 5. Retention Copilot (`copilot.py`, `outputs/retention_briefs.jsonl`)

- `15 of 15` briefs valid and consistent (`subscriber_id`, `risk_band`, `retention_offers_policy.txt` source, and SQLite re-score agreement within `1e-4` all passed; `1` `429` recovered across `16` `post` calls).
- Counts by `risk_band`: `14` `High`, `1` `Medium` (`TP01015` scored `0.402137`, right on the `0.40` cutoff, placing `14 / 1` on this build).
- Counts by `recommended_action`: `4` auto-renew setup call + 7 day grace, `4` loyalty discount of 15 percent, `6` free add-on pack for 2 months, `1` no retention offer applies. All `15` cite `retention_offers_policy.txt`.

| `subscriber_id` | Churn Prob | `risk_band` | Tenure | Failed (6m) | Segment | Rule Applied | `policy_source` |
|---|---|---|---|---|---|---|---|
| `TP00798` | 0.817617 | High | 13 | 3 | Premium | `High & failed >= 3` -> setup call + grace | `retention_offers_policy.txt` |
| `TP02346` | 0.727023 | High | 52 | 4 | Premium | `High & failed >= 3` -> setup call + grace | `retention_offers_policy.txt` |
| `TP02228` | 0.582773 | High | 22 | 1 | Premium | `High & tenure >= 12` -> 15% discount | `retention_offers_policy.txt` |
| `TP00923` | 0.531902 | High | 46 | 1 | Premium | `High & tenure >= 12` -> 15% discount | `retention_offers_policy.txt` |
| `TP00986` | 0.704551 | High | 0 | 0 | At-Risk | `High & tenure < 12` -> 2m free add-on | `retention_offers_policy.txt` |
| `TP00453` | 0.575806 | High | 6 | 1 | At-Risk | `High & tenure < 12` -> 2m free add-on | `retention_offers_policy.txt` |
| `TP00061` | 0.688686 | High | 0 | 0 | At-Risk | `High & tenure < 12` -> 2m free add-on | `retention_offers_policy.txt` |
| `TP01620` | 0.653276 | High | 5 | 1 | At-Risk | `High & tenure < 12` -> 2m free add-on | `retention_offers_policy.txt` |
| `TP00188` | 0.657227 | High | 38 | 3 | Loyal Family | `High & failed >= 3` -> setup call + grace | `retention_offers_policy.txt` |
| `TP02317` | 0.442878 | High | 34 | 2 | Premium | `High & tenure >= 12` -> 15% discount | `retention_offers_policy.txt` |
| `TP01548` | 0.366243 | Medium | 34 | 2 | Premium | `Medium` -> no offer | `retention_offers_policy.txt` |
| `TP01015` | 0.402137 | High | 16 | 2 | Premium | `High & tenure >= 12` -> 15% discount | `retention_offers_policy.txt` |
| `TP00834` | 0.651290 | High | 10 | 2 | At-Risk | `High & tenure < 12` -> 2m free add-on | `retention_offers_policy.txt` |
| `TP00447` | 0.443485 | High | 1 | 0 | At-Risk | `High & tenure < 12` -> 2m free add-on | `retention_offers_policy.txt` |
| `TP02113` | 0.745417 | High | 50 | 3 | Loyal Family | `High & failed >= 3` -> setup call + grace | `retention_offers_policy.txt` |

## Limitations and Next Steps

1. Synthetic single-window dataset: fixed generation distributions over one 6-month window ending `2026-03-31` miss seasonality and real cohort drift; backtest across rolling historical windows before production use.
2. Offline mock LLM (`mock_llm.py`): rule-based mock responses do not exercise slang, regional phrasing, or real model formatting drift; validate prompts with `LLM_MODE=live` on historical agent-labeled tickets.
3. Retrospective test-set priority list: `outputs/retention_priority.csv` ranks held-out test subscribers whose churn labels are known; score live active accounts and run a randomized holdout test to measure real uplift.
4. Thin RAG rejection margin (`0.0303`): the `0.3188` cutoff leaves very little gap between near-domain unanswerable questions and valid ones; expand `policy_eval.csv` with hard negatives and add reranking or a borderline review band.
5. Uncalibrated boundary probabilities: subscribers right on `0.40` (like `TP01015`) can flip risk bands on small model shifts; add Platt or isotonic probability calibration (`CalibratedClassifierCV`) on out-of-fold validation predictions.
