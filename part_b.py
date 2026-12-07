from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import ALL_MODEL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_feature_table

CLEAN_DIR = Path("data/clean")
OUTPUTS_DIR = Path("outputs")

FN_COST_INR = 1200
FP_COST_INR = 300


def make_preprocessor(numeric_cols, categorical_cols):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric_cols),
        ("cat", cat_pipe, categorical_cols),
    ])


def eval_binary(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "cost_inr": int(FN_COST_INR * fn + FP_COST_INR * fp),
    }


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    subs = pd.read_csv(CLEAN_DIR / "subscribers.csv", keep_default_na=True)
    rech = pd.read_csv(CLEAN_DIR / "recharges.csv", keep_default_na=True)
    df = build_feature_table(subs, rech)

    print(
        f"Class balance: {int(df['churned'].sum())} of {len(df)} ({100.0 * df['churned'].mean():.2f}%), "
        f"recency_days missing={int(df['recency_days'].isna().sum())}"
    )

    y = df["churned"].astype(int)
    idx_all = df.index.to_numpy()
    idx_train_val, idx_test, y_train_val, y_test = train_test_split(
        idx_all, y, test_size=0.2, stratify=y, random_state=42
    )
    idx_train, idx_val, y_train, y_val = train_test_split(
        idx_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=42
    )
    print(
        f"Split sizes: train={len(idx_train)} ({int(y_train.sum())} churn), "
        f"val={len(idx_val)} ({int(y_val.sum())} churn), "
        f"test={len(idx_test)} ({int(y_test.sum())} churn)"
    )

    # Leakage experiment: closure_request_logged + next_cycle_recharge_inr
    leaky_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leaky_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    df_leaky = df.copy()
    df_leaky["next_cycle_recharge_inr"] = pd.to_numeric(df_leaky["next_cycle_recharge_inr"], errors="coerce")

    rf_leaky = Pipeline([
        ("prep", make_preprocessor(leaky_num, leaky_cat)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    rf_leaky.fit(df_leaky.loc[idx_train, leaky_num + leaky_cat], y_train)
    leaky_val = eval_binary(y_val, rf_leaky.predict(df_leaky.loc[idx_val, leaky_num + leaky_cat]))

    X_train = df.loc[idx_train, ALL_MODEL_FEATURES]
    X_val = df.loc[idx_val, ALL_MODEL_FEATURES]
    X_test = df.loc[idx_test, ALL_MODEL_FEATURES]

    rf_clean = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    rf_clean.fit(X_train, y_train)
    clean_val = eval_binary(y_val, rf_clean.predict(X_val))
    print(f"Leakage val: acc={leaky_val['accuracy']}, f1={leaky_val['f1']} | Clean val: acc={clean_val['accuracy']}, f1={clean_val['f1']}")

    # Verify preprocessing on training rows only
    prep_only = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_tr_t = prep_only.fit_transform(X_train)
    X_va_t = prep_only.transform(X_val)
    X_te_t = prep_only.transform(X_test)
    for split_name, arr in [("train", X_tr_t), ("val", X_va_t), ("test", X_te_t)]:
        dense = arr.toarray() if hasattr(arr, "toarray") else arr
        if np.isnan(dense).sum() != 0:
            raise ValueError(f"NaNs remain in {split_name} after preprocessing")

    num_prep = prep_only.named_transformers_["num"]
    learned_age = float(num_prep.named_steps["imputer"].statistics_[NUMERIC_FEATURES.index("age")])
    train_tenure_mean = float(num_prep.named_steps["scaler"].mean_[NUMERIC_FEATURES.index("tenure_months")])
    print(
        f"Preprocess: output_cols={X_tr_t.shape[1]}, learned_median_age={learned_age:.1f}, "
        f"train_mean_tenure={train_tenure_mean:.4f}, full_mean_tenure={df['tenure_months'].mean():.4f}"
    )

    maj_val = eval_binary(y_val, np.zeros(len(y_val), dtype=int))
    lr_base = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    lr_base.fit(X_train, y_train)
    lr_val = eval_binary(y_val, lr_base.predict(X_val))

    dt_full = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])
    dt_full.fit(X_train, y_train)
    print(f"Majority val: acc={maj_val['accuracy']}, f1={maj_val['f1']}")
    print(f"LR default val: acc={lr_val['accuracy']}, p={lr_val['precision']}, r={lr_val['recall']}, f1={lr_val['f1']}")
    print(
        f"Unrestricted DT: train_acc={accuracy_score(y_train, dt_full.predict(X_train)):.4f}, "
        f"val_f1={f1_score(y_val, dt_full.predict(X_val)):.4f}"
    )
    print(
        f"Default RF: train_acc={accuracy_score(y_train, rf_clean.predict(X_train)):.4f}, "
        f"val_f1={clean_val['f1']:.4f}"
    )

    print("DecisionTree max_depth sweep:")
    for d in range(1, 11):
        dt = Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", DecisionTreeClassifier(max_depth=d, random_state=42)),
        ])
        dt.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, dt.predict(X_train))
        va_f1 = f1_score(y_val, dt.predict(X_val))
        print(f"  depth={d}: train_acc={tr_acc:.4f}, val_f1={va_f1:.4f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_grid = GridSearchCV(
        Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)

    rf_grid = GridSearchCV(
        Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", RandomForestClassifier(random_state=42)),
        ]),
        param_grid={
            "clf__n_estimators": [50, 100, 150],
            "clf__max_depth": [3, 4, 5, 6, 8],
            "clf__max_features": [3, 4, 5],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)

    lr_std = lr_grid.cv_results_["std_test_score"][lr_grid.best_index_]
    rf_std = rf_grid.cv_results_["std_test_score"][rf_grid.best_index_]
    print(f"CV LR ({len(lr_grid.cv_results_['params'])} combos, {len(lr_grid.cv_results_['params']) * 5} fits): best={lr_grid.best_params_}, f1={lr_grid.best_score_:.4f} +/- {lr_std:.4f}")
    print(f"CV RF ({len(rf_grid.cv_results_['params'])} combos, {len(rf_grid.cv_results_['params']) * 5} fits): best={rf_grid.best_params_}, f1={rf_grid.best_score_:.4f} +/- {rf_std:.4f}")

    best_lr = lr_grid.best_estimator_
    best_rf = rf_grid.best_estimator_

    lr_val_probs = best_lr.predict_proba(X_val)[:, 1]
    rf_val_probs = best_rf.predict_proba(X_val)[:, 1]

    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(17)]
    lr_curve = [dict(eval_binary(y_val, (lr_val_probs >= t).astype(int)), threshold=t) for t in thresholds]
    rf_curve = [dict(eval_binary(y_val, (rf_val_probs >= t).astype(int)), threshold=t) for t in thresholds]

    lr_best_val = min(lr_curve, key=lambda r: (r["cost_inr"], r["threshold"]))
    rf_best_val = min(rf_curve, key=lambda r: (r["cost_inr"], r["threshold"]))
    print(f"Val best threshold LR: {lr_best_val['threshold']} (cost INR {lr_best_val['cost_inr']})")
    print(f"Val best threshold RF: {rf_best_val['threshold']} (cost INR {rf_best_val['cost_inr']})")

    lr_test_probs = best_lr.predict_proba(X_test)[:, 1]
    rf_test_probs = best_rf.predict_proba(X_test)[:, 1]
    lr_test = eval_binary(y_test, (lr_test_probs >= lr_best_val["threshold"]).astype(int))
    rf_test = eval_binary(y_test, (rf_test_probs >= rf_best_val["threshold"]).astype(int))

    no_action_cost = int(FN_COST_INR * y_test.sum())
    offer_all_cost = int(FP_COST_INR * (y_test == 0).sum())
    print(f"Test baselines: no_action=INR {no_action_cost}, offer_all=INR {offer_all_cost}")
    print("Test LR:", lr_test)
    print("Test RF:", rf_test)

    if rf_best_val["cost_inr"] <= lr_best_val["cost_inr"]:
        selected_name, selected_model, selected_test_probs, selected_test = (
            "random_forest",
            best_rf,
            rf_test_probs,
            rf_test,
        )
    else:
        selected_name, selected_model, selected_test_probs, selected_test = (
            "logistic_regression",
            best_lr,
            lr_test_probs,
            lr_test,
        )

    assert selected_test["cost_inr"] <= 0.60 * no_action_cost
    assert selected_test["recall"] >= 0.55
    assert selected_test["f1"] >= 0.50
    print(f"Selected model ({selected_name}): cost={selected_test['cost_inr']} ({100.0 * selected_test['cost_inr'] / no_action_cost:.2f}% of no-action)")

    rf_names = best_rf.named_steps["prep"].get_feature_names_out()
    rf_imps = sorted(zip(rf_names, best_rf.named_steps["clf"].feature_importances_), key=lambda x: x[1], reverse=True)[:5]
    print("Top 5 RF importances:", [(str(n), round(float(v), 4)) for n, v in rf_imps])

    lr_names = best_lr.named_steps["prep"].get_feature_names_out()
    lr_coefs = {str(n): round(float(c), 4) for n, c in zip(lr_names, best_lr.named_steps["clf"].coef_[0])}
    print(
        "Selected LR coefs:",
        {k: lr_coefs[k] for k in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__hours_watched_per_week", "cat__auto_renew_No"]},
    )

    model_path = OUTPUTS_DIR / "churn_model.joblib"
    joblib.dump(selected_model, model_path)
    reloaded = joblib.load(model_path)
    if not np.allclose(selected_test_probs, reloaded.predict_proba(X_test)[:, 1], atol=0.0, rtol=0.0):
        raise ValueError("Reloaded model predictions do not match")

    pd.DataFrame({
        "subscriber_id": df.loc[idx_test, "subscriber_id"].values,
        "churn_probability": np.round(selected_test_probs, 6),
        "churned": y_test.values,
    }).to_csv(OUTPUTS_DIR / "test_scores.csv", index=False)


if __name__ == "__main__":
    main()
