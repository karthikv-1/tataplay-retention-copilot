import json
import sqlite3
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import mock_llm
from features import ALL_MODEL_FEATURES, SNAPSHOT_DATE, build_feature_table
from llm_client import call_llm, get_client_stats, reset_client_stats
from rag_policy import POLICIES_DIR, build_policy_collection, retrieve

DB_PATH = Path("data/tataplay.db")
OUTPUTS_DIR = Path("outputs")

_CACHE = {}


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def _get_resources():
    if not _CACHE:
        _CACHE["collection"], _ = build_policy_collection(size=400, overlap=60)
        _CACHE["model"] = joblib.load(OUTPUTS_DIR / "churn_model.joblib")
        _CACHE["priority_df"] = pd.read_csv(OUTPUTS_DIR / "retention_priority.csv")
        _CACHE["segments_df"] = pd.read_csv(OUTPUTS_DIR / "segments.csv")
    return _CACHE["collection"], _CACHE["model"], _CACHE["priority_df"], _CACHE["segments_df"]


def derive_risk_band(churn_probability):
    if churn_probability >= 0.40:
        return "High"
    if churn_probability >= 0.20:
        return "Medium"
    return "Low"


def expected_policy_action(risk_band, tenure_months, failed_recharges_6m):
    if risk_band == "High":
        if failed_recharges_6m >= 3:
            return "auto-renew setup call"
        if tenure_months >= 12:
            return "loyalty discount of 15 percent"
        return "free add-on pack for 2 months"
    return "No retention offer applies"


def build_brief(subscriber_id):
    collection, model, priority_df, segments_df = _get_resources()

    with sqlite3.connect(DB_PATH) as conn:
        sub_df = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?",
            conn,
            params=(subscriber_id,),
        )
        rech_df = pd.read_sql_query(
            "SELECT * FROM recharges WHERE subscriber_id = ? AND recharge_date <= ?",
            conn,
            params=(subscriber_id, SNAPSHOT_DATE),
        )
        summary_df = pd.read_sql_query(
            """
            SELECT
                s.tenure_months,
                COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) AS n_failed_6m
            FROM subscribers AS s
            LEFT JOIN recharges AS r
                ON s.subscriber_id = r.subscriber_id
               AND r.recharge_date <= ?
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
            """,
            conn,
            params=(SNAPSHOT_DATE, subscriber_id),
        )

    if sub_df.empty or summary_df.empty:
        raise ValueError(f"Subscriber {subscriber_id} not found in {DB_PATH}")

    # SQLite returns Python None for NULLs; convert to np.nan before scoring with the sklearn pipeline
    sub_df = sub_df.replace({None: np.nan})
    rech_df = rech_df.replace({None: np.nan})
    tenure_months = int(summary_df.iloc[0]["tenure_months"])
    n_failed_6m = int(summary_df.iloc[0]["n_failed_6m"])

    feat_df = build_feature_table(sub_df, rech_df)
    if int(feat_df.iloc[0]["n_failed_6m"]) != n_failed_6m:
        raise ValueError(f"Mismatch in n_failed_6m for {subscriber_id}")

    rescored_prob = float(model.predict_proba(feat_df[ALL_MODEL_FEATURES])[:, 1][0])
    prio_match = priority_df.loc[priority_df["subscriber_id"] == subscriber_id]
    if prio_match.empty:
        raise ValueError(f"{subscriber_id} not found in retention_priority.csv")
    file_prob = float(prio_match.iloc[0]["churn_probability"])

    if abs(file_prob - rescored_prob) >= 1e-4:
        raise AssertionError(
            f"Probability mismatch for {subscriber_id}: file={file_prob:.6f}, rescored={rescored_prob:.6f}"
        )

    risk_band = derive_risk_band(file_prob)
    seg_match = segments_df.loc[segments_df["subscriber_id"] == subscriber_id]
    if seg_match.empty:
        raise ValueError(f"{subscriber_id} not found in segments.csv")
    segment_name = str(seg_match.iloc[0]["segment_name"])

    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed_6m} failed recharges"
    )
    chunks = retrieve(collection, query, k=3)

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    system_msg = (
        "RETENTION BRIEF. You are Tata Play's retention copilot. "
        "Reply with one JSON object only containing keys subscriber_id, risk_band, "
        "recommended_action, and policy_source. Use only the policy context provided below.\n"
        f"{parser.get_format_instructions()}"
    )
    ctx_block = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)
    # Cast integer fields explicitly so mock_llm.int() never receives float strings
    user_msg = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {int(tenure_months)}\n"
        f"failed_recharges_6m: {int(n_failed_6m)}\n"
        f"segment: {segment_name}\n\n"
        "POLICY CONTEXT:\n"
        f"{ctx_block}"
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    valid_policy_files = {p.name for p in POLICIES_DIR.glob("*.txt")}
    brief = None
    attempts = 0
    for attempt in range(1, 4):
        attempts = attempt
        raw_reply = call_llm(messages)
        try:
            candidate = parser.parse(raw_reply)
            if candidate.subscriber_id != subscriber_id:
                raise ValueError(f"subscriber_id mismatch: {candidate.subscriber_id} != {subscriber_id}")
            if candidate.risk_band != risk_band:
                raise ValueError(f"risk_band mismatch: {candidate.risk_band} != {risk_band}")
            if candidate.policy_source not in valid_policy_files:
                raise ValueError(f"Invalid policy_source: {candidate.policy_source}")
            brief = candidate
            break
        except (OutputParserException, ValueError) as exc:
            if attempt == 3:
                raise RuntimeError(f"Failed to validate retention brief for {subscriber_id}: {exc}") from exc
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    expected_phrase = expected_policy_action(risk_band, tenure_months, n_failed_6m)
    if expected_phrase not in brief.recommended_action:
        raise AssertionError(
            f"Rule check failed for {subscriber_id}: expected '{expected_phrase}' in '{brief.recommended_action}'"
        )

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": round(file_prob, 6),
        "rescored_probability": round(rescored_prob, 6),
        "risk_band": risk_band,
        "tenure_months": int(tenure_months),
        "failed_recharges_6m": int(n_failed_6m),
        "segment": segment_name,
        "predicted_next_recharge_inr": float(prio_match.iloc[0]["predicted_next_recharge_inr"]),
        "revenue_at_risk_inr": float(prio_match.iloc[0]["revenue_at_risk_inr"]),
        "retrieved_sources": [c["source"] for c in chunks],
    }
    return {
        "subscriber_id": subscriber_id,
        "status": "valid",
        "attempts": attempts,
        "facts": facts,
        "brief": json.loads(brief.model_dump_json()),
    }


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    _, _, priority_df, _ = _get_resources()

    mock_llm.reset()
    reset_client_stats()

    briefs = [build_brief(sid) for sid in priority_df["subscriber_id"]]
    (OUTPUTS_DIR / "retention_briefs.jsonl").write_text(
        "\n".join(json.dumps(b) for b in briefs) + "\n",
        encoding="utf-8",
    )

    band_counts, action_counts, source_counts = {}, {}, {}
    for entry in briefs:
        b = entry["brief"]
        band_counts[b["risk_band"]] = band_counts.get(b["risk_band"], 0) + 1
        action_counts[b["recommended_action"]] = action_counts.get(b["recommended_action"], 0) + 1
        source_counts[b["policy_source"]] = source_counts.get(b["policy_source"], 0) + 1

    print(f"Valid briefs: {sum(b['status'] == 'valid' for b in briefs)}/{len(briefs)}")
    print("Risk bands:", band_counts)
    print("Actions:", action_counts)
    print("Policy sources:", source_counts)
    print("LLM stats:", get_client_stats())


if __name__ == "__main__":
    main()
