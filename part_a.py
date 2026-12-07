import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")
DB_PATH = Path("data/tataplay.db")
SQL_PATH = Path("sql/queries.sql")

CITY_MAP = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
}

AUTO_RENEW_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def print_audit(df, name):
    print(f"\nAudit: {name} shape={df.shape}")
    for col in df.columns:
        miss = int(df[col].isna().sum())
        pct = 100.0 * miss / len(df)
        print(f"  {col}: dtype={df[col].dtype}, missing={miss} ({pct:.2f}%)")


def main():
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    subs_raw = pd.read_csv(RAW_DIR / "subscribers.csv", keep_default_na=True)
    rech_raw = pd.read_csv(RAW_DIR / "recharges.csv", keep_default_na=True)
    plans_raw = pd.read_csv(RAW_DIR / "plans.csv", keep_default_na=True)

    print_audit(subs_raw, "subscribers.csv")
    print_audit(rech_raw, "recharges.csv")

    subs_age_num = pd.to_numeric(subs_raw["age"], errors="coerce")
    age_outside = int(((subs_age_num < 10) | (subs_age_num > 100)).sum())
    rech_amt_num = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
    valid_raw_subs = set(subs_raw["subscriber_id"].dropna())
    orphan_count = int((~rech_raw["subscriber_id"].isin(valid_raw_subs)).sum())

    print("\nRaw metrics:")
    print(
        f"  subscribers: rows={len(subs_raw)}, exact_dups={int(subs_raw.duplicated().sum())}, "
        f"distinct_ids={subs_raw['subscriber_id'].nunique()}, blank_age={int(subs_raw['age'].isna().sum())}, "
        f"age_outside_10_100={age_outside}, blank_payment_mode={int(subs_raw['payment_mode'].isna().sum())}, "
        f"raw_cities={subs_raw['city'].nunique(dropna=True)}, raw_auto_renew={subs_raw['auto_renew'].nunique(dropna=True)}, "
        f"blank_next_cycle={int(subs_raw['next_cycle_recharge_inr'].isna().sum())}"
    )
    print(
        f"  recharges: rows={len(rech_raw)}, exact_dups={int(rech_raw.duplicated().sum())}, "
        f"distinct_ids={rech_raw['recharge_id'].nunique()}, non_numeric_amt={int(rech_amt_num.isna().sum())}, "
        f"raw_statuses={rech_raw['status'].nunique(dropna=True)}, orphan_rows={orphan_count}"
    )

    # Clean subscribers without filling missing values (imputation happens in Part B after splitting)
    subs = subs_raw.drop_duplicates().copy()
    sub_dups_removed = len(subs_raw) - len(subs)

    raw_city = subs["city"].astype(str)
    subs["city"] = raw_city.str.strip().str.lower().map(CITY_MAP)
    if subs["city"].isna().any():
        raise ValueError("Found unmapped city values")
    cities_changed = int((raw_city != subs["city"]).sum())

    raw_auto = subs["auto_renew"].astype(str)
    subs["auto_renew"] = raw_auto.str.strip().str.lower().map(AUTO_RENEW_MAP)
    if subs["auto_renew"].isna().any():
        raise ValueError("Found unmapped auto_renew values")
    auto_changed = int((raw_auto != subs["auto_renew"]).sum())

    age_num = pd.to_numeric(subs["age"], errors="coerce")
    bad_age = age_num.notna() & ((age_num < 10) | (age_num > 100))
    ages_nulled = int(bad_age.sum())
    subs["age"] = age_num.mask(bad_age, np.nan).astype("Int64")

    print("\nClean subscribers:")
    print(
        f"  rows={len(subs)} (removed {sub_dups_removed} dups), cities_changed={cities_changed}, "
        f"auto_renew_changed={auto_changed}, ages_nulled={ages_nulled}"
    )
    print("  city_counts:", subs["city"].value_counts().to_dict())
    print("  auto_renew_counts:", subs["auto_renew"].value_counts().to_dict())
    print(
        f"  remaining_missing: age={int(subs['age'].isna().sum())}, "
        f"payment_mode={int(subs['payment_mode'].isna().sum())}"
    )
    print(f"  churned: {int(subs['churned'].sum())} ({100.0 * subs['churned'].mean():.2f}%)")

    # Clean recharges
    rech = rech_raw.drop_duplicates().copy()
    rech_dups_removed = len(rech_raw) - len(rech)

    valid_subs = set(subs["subscriber_id"])
    orphan_mask = ~rech["subscriber_id"].isin(valid_subs)
    orphans_removed = int(orphan_mask.sum())
    rech = rech.loc[~orphan_mask].copy()

    raw_status = rech["status"].astype(str)
    rech["status"] = raw_status.str.strip().str.lower()
    statuses_changed = int((raw_status != rech["status"]).sum())

    amt_num = pd.to_numeric(rech["amount_inr"], errors="coerce")
    rebuild_mask = amt_num.isna()
    amounts_rebuilt = int(rebuild_mask.sum())
    monthly_lookup = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    amt_num = amt_num.copy()
    amt_num.loc[rebuild_mask] = rech.loc[rebuild_mask, "subscriber_id"].map(monthly_lookup).astype(float)
    rech["amount_inr"] = amt_num.round().astype(int)

    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")

    print("\nClean recharges:")
    print(
        f"  rows={len(rech)} (removed {rech_dups_removed} dups, {orphans_removed} orphans), "
        f"statuses_lowercased={statuses_changed}, amounts_rebuilt={amounts_rebuilt}"
    )
    print("  status_counts:", rech["status"].value_counts().to_dict())
    print(f"  total_successful_amount_inr: {int(rech.loc[rech['status'] == 'success', 'amount_inr'].sum())}")

    subs.to_csv(CLEAN_DIR / "subscribers.csv", index=False)
    rech.to_csv(CLEAN_DIR / "recharges.csv", index=False)
    shutil.copyfile(RAW_DIR / "plans.csv", CLEAN_DIR / "plans.csv")

    queries = [s.strip() for s in SQL_PATH.read_text(encoding="utf-8").split(";") if s.strip()]
    if len(queries) != 4:
        raise ValueError(f"Expected 4 queries in {SQL_PATH}, found {len(queries)}")

    with sqlite3.connect(DB_PATH) as conn:
        subs.to_sql("subscribers", conn, if_exists="replace", index=False)
        rech.to_sql("recharges", conn, if_exists="replace", index=False)
        plans_raw.to_sql("plans", conn, if_exists="replace", index=False)

        q1 = pd.read_sql_query(queries[0], conn)
        q2 = pd.read_sql_query(queries[1], conn)
        q3 = pd.read_sql_query(queries[2], conn)
        q4 = pd.read_sql_query(queries[3], conn)

    succ = (
        rech.loc[rech["status"] == "success"]
        .merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id", how="inner")
        .merge(plans_raw[["plan_id", "plan_name"]], on="plan_id", how="inner")
    )
    gb = succ.groupby("plan_name", as_index=False).agg(
        total_revenue_inr=("amount_inr", "sum"),
        avg_recharge_inr=("amount_inr", "mean"),
        distinct_subscribers=("subscriber_id", "nunique"),
    )
    gb["avg_recharge_inr"] = gb["avg_recharge_inr"].round(2)
    premium_row = gb.loc[gb["plan_name"] == "Premium"].iloc[0].to_dict()

    print("\nSQL Q1 (revenue by plan):")
    print(q1.to_string(index=False))
    print("Pandas groupby check (Premium):", premium_row)

    print(f"\nSQL Q2: never_recharged={len(q2)}, tenure_zero={int((q2['tenure_months'] == 0).sum())}")

    rank1_counts = q3.loc[q3["rank_val"] == 1].groupby("city")["subscriber_id"].count().to_dict()
    rownum1_counts = q3.loc[q3["row_num_val"] == 1].groupby("city")["subscriber_id"].count().to_dict()
    print("\nSQL Q3 rank=1 per city:", rank1_counts)
    print("SQL Q3 row_number=1 per city:", rownum1_counts)
    print("SQL Q3 Kolkata top 4:")
    print(q3.loc[q3["city"] == "Kolkata"].head(4).to_string(index=False))

    print(f"\nSQL Q4 (TP00010, rows={len(q4)}, final_total={int(q4['running_total_inr'].iloc[-1])}):")
    print(q4.to_string(index=False))


if __name__ == "__main__":
    main()
