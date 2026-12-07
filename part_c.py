from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLEAN_DIR = Path("data/clean")
OUTPUTS_DIR = Path("outputs")

CLUSTER_FEATURES = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
WATCH_COLS = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def reg_metrics(model, X_tr, y_tr, X_te, y_te):
    pred_te = model.predict(X_te)
    return {
        "train_r2": round(float(r2_score(y_tr, model.predict(X_tr))), 4),
        "test_r2": round(float(r2_score(y_te, pred_te)), 4),
        "test_mae": round(float(mean_absolute_error(y_te, pred_te)), 4),
        "test_rmse": round(float(root_mean_squared_error(y_te, pred_te)), 4),
    }


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    subs = pd.read_csv(CLEAN_DIR / "subscribers.csv", keep_default_na=True)
    test_scores = pd.read_csv(OUTPUTS_DIR / "test_scores.csv", keep_default_na=True)

    scaler_k = StandardScaler()
    X_cluster = scaler_k.fit_transform(subs[CLUSTER_FEATURES])

    print("K-means sweep:")
    kmeans_models = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_cluster)
        kmeans_models[k] = km
        print(f"  K={k}: inertia={km.inertia_:.2f}, silhouette={silhouette_score(X_cluster, labels):.4f}")

    chosen_k = 4
    chosen_km = kmeans_models[chosen_k]
    subs["segment_id"] = chosen_km.labels_.astype(int)

    profile = subs.groupby("segment_id", as_index=False).agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("hours_watched_per_week", "mean"),
        mean_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )

    name_map = {}
    premium_cid = int(profile.loc[profile["mean_recharge"].idxmax(), "segment_id"])
    name_map[premium_cid] = "Premium"
    remaining = profile.loc[profile["segment_id"] != premium_cid]
    at_risk_cid = int(remaining.loc[remaining["churn_rate"].idxmax(), "segment_id"])
    name_map[at_risk_cid] = "At-Risk"
    others = remaining.loc[remaining["segment_id"] != at_risk_cid].sort_values("mean_hours", ascending=False)
    for cid, label in zip(others["segment_id"].tolist(), ["Loyal Family", "Budget Light"]):
        name_map[int(cid)] = label

    profile["segment_name"] = profile["segment_id"].map(name_map)
    profile["churn_pct"] = (profile["churn_rate"] * 100.0).round(2)
    print("\nSegment profiles (K=4):")
    print(profile.sort_values("segment_id").to_string(index=False))

    subs["segment_name"] = subs["segment_id"].map(name_map)
    subs[["subscriber_id", "segment_id", "segment_name"]].to_csv(OUTPUTS_DIR / "segments.csv", index=False)

    # Hand assignment for new subscriber (tenure=4, hours=15, monthly_recharge=520)
    new_raw = np.array([[4.0, 15.0, 520.0]])
    new_scaled = (new_raw[0] - scaler_k.mean_) / scaler_k.scale_
    dists = sorted(
        (float(np.sqrt(np.sum((new_scaled - chosen_km.cluster_centers_[cid]) ** 2))), cid, name_map[cid])
        for cid in range(chosen_k)
    )
    sklearn_pred = int(chosen_km.predict(scaler_k.transform(pd.DataFrame(new_raw, columns=CLUSTER_FEATURES)))[0])
    if dists[0][1] != sklearn_pred:
        raise ValueError(f"Manual centroid {dists[0][1]} != kmeans.predict {sklearn_pred}")
    print("\nManual assignment distances:", [(cid, name, round(d, 4)) for d, cid, name in dists])
    print(f"Agrees with kmeans.predict: {dists[0][1]} ({dists[0][2]})")

    corr = subs[WATCH_COLS].corr()
    print("\nViewing correlation matrix:")
    print(corr.round(4).to_string())
    high_pairs = [
        (WATCH_COLS[i], WATCH_COLS[j], round(float(corr.iloc[i, j]), 4))
        for i in range(len(WATCH_COLS))
        for j in range(i + 1, len(WATCH_COLS))
        if abs(corr.iloc[i, j]) > 0.9
    ]
    print("Pairs with |r| > 0.9:", high_pairs)

    active = subs.loc[subs["churned"] == 0].copy()
    X_sp = active[SPEND_FEATURES]
    y_sp = active["next_cycle_recharge_inr"].astype(float)
    X_sp_train, X_sp_test, y_sp_train, y_sp_test = train_test_split(X_sp, y_sp, test_size=0.2, random_state=42)
    print(f"\nSpend split: train={len(X_sp_train)}, test={len(X_sp_test)}")

    lr_pipe = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    lr_pipe.fit(X_sp_train, y_sp_train)

    ridge_cv = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
        param_grid={"reg__alpha": ALPHAS},
        cv=5,
        scoring="r2",
    )
    ridge_cv.fit(X_sp_train, y_sp_train)

    lasso_cv = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
        param_grid={"reg__alpha": ALPHAS},
        cv=5,
        scoring="r2",
    )
    lasso_cv.fit(X_sp_train, y_sp_train)

    print("LinearRegression:", reg_metrics(lr_pipe, X_sp_train, y_sp_train, X_sp_test, y_sp_test))
    print(f"Ridge (alpha={ridge_cv.best_params_['reg__alpha']}, cv_r2={ridge_cv.best_score_:.4f}):", reg_metrics(ridge_cv.best_estimator_, X_sp_train, y_sp_train, X_sp_test, y_sp_test))
    print(f"Lasso (alpha={lasso_cv.best_params_['reg__alpha']}, cv_r2={lasso_cv.best_score_:.4f}):", reg_metrics(lasso_cv.best_estimator_, X_sp_train, y_sp_train, X_sp_test, y_sp_test))

    lasso_coefs = {f: round(float(c), 4) for f, c in zip(SPEND_FEATURES, lasso_cv.best_estimator_.named_steps["reg"].coef_)}
    print("Lasso coefficients:", lasso_coefs)
    print("Lasso zero features:", [f for f, c in lasso_coefs.items() if c == 0.0])

    hours_idx = SPEND_FEATURES.index("hours_watched_per_week")
    ols_coefs, ridge30_coefs = [], []
    for k in range(5):
        X_sub = X_sp_train.sample(frac=0.8, random_state=k)
        y_sub = y_sp_train.loc[X_sub.index]

        p_ols = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]).fit(X_sub, y_sub)
        ols_coefs.append(float(p_ols.named_steps["reg"].coef_[hours_idx]))

        p_ridge = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=30))]).fit(X_sub, y_sub)
        ridge30_coefs.append(float(p_ridge.named_steps["reg"].coef_[hours_idx]))

    print(
        f"Stability std (ddof=0): OLS={np.std(ols_coefs, ddof=0):.4f}, Ridge(30)={np.std(ridge30_coefs, ddof=0):.4f} "
        f"| (ddof=1): OLS={np.std(ols_coefs, ddof=1):.4f}, Ridge(30)={np.std(ridge30_coefs, ddof=1):.4f}"
    )

    test_merged = test_scores.merge(subs[["subscriber_id", "segment_name"] + SPEND_FEATURES], on="subscriber_id", how="left")
    if len(test_merged) != 480:
        raise ValueError(f"Expected 480 test rows, got {len(test_merged)}")

    pred_next = ridge_cv.best_estimator_.predict(test_merged[SPEND_FEATURES])
    test_merged["predicted_next_recharge_inr"] = np.round(pred_next, 2)
    test_merged["revenue_at_risk_inr"] = np.round(
        test_merged["churn_probability"] * test_merged["predicted_next_recharge_inr"], 2
    )

    priority_cols = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]
    top15 = test_merged.sort_values("revenue_at_risk_inr", ascending=False).head(15)[priority_cols].reset_index(drop=True)
    top15.to_csv(OUTPUTS_DIR / "retention_priority.csv", index=False)

    churned_top15 = int(top15["churned"].sum())
    if churned_top15 < 9:
        raise ValueError(f"Expected >= 9 churners in top 15 priority list, got {churned_top15}")

    print(f"\nTop 15 revenue at risk sum=INR {top15['revenue_at_risk_inr'].sum():.2f}, churned={churned_top15} of 15")
    print(top15.to_string(index=False))


if __name__ == "__main__":
    main()
