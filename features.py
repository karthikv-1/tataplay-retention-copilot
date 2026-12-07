import numpy as np
import pandas as pd

SNAPSHOT_DATE = "2026-03-31"

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_feature_table(subscribers_df, recharges_df, snapshot_date=SNAPSHOT_DATE):
    # SQLite returns Python None for NULLs; convert to np.nan so sklearn handles missing values cleanly
    subs = subscribers_df.copy().replace({None: np.nan})
    rech = recharges_df.copy().replace({None: np.nan})

    rech["recharge_dt"] = pd.to_datetime(rech["recharge_date"], format="%Y-%m-%d")
    snap_dt = pd.Timestamp(snapshot_date)
    rech = rech.loc[rech["recharge_dt"] <= snap_dt].copy()

    rech["is_success"] = (rech["status"] == "success").astype(int)
    rech["is_failed"] = (rech["status"] == "failed").astype(int)

    counts = rech.groupby("subscriber_id", as_index=False).agg(
        n_success_6m=("is_success", "sum"),
        n_failed_6m=("is_failed", "sum"),
    )

    last_success = (
        rech.loc[rech["status"] == "success"]
        .groupby("subscriber_id", as_index=False)["recharge_dt"]
        .max()
        .rename(columns={"recharge_dt": "last_success_dt"})
    )
    last_success["recency_days"] = (snap_dt - last_success["last_success_dt"]).dt.days.astype(float)

    merged = subs.merge(counts, on="subscriber_id", how="left").merge(
        last_success[["subscriber_id", "recency_days"]],
        on="subscriber_id",
        how="left",
    )

    merged["n_success_6m"] = merged["n_success_6m"].fillna(0).astype(int)
    merged["n_failed_6m"] = merged["n_failed_6m"].fillna(0).astype(int)

    for col in NUMERIC_FEATURES:
        merged[col] = pd.to_numeric(merged[col], errors="coerce").astype(float)

    for col in CATEGORICAL_FEATURES:
        merged[col] = merged[col].where(merged[col].notna(), np.nan)

    return merged
