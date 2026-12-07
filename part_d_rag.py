import re
from pathlib import Path

import pandas as pd

import mock_llm
from llm_client import get_client_stats, reset_client_stats
from rag_policy import (
    FALLBACK_ANSWER,
    POLICIES_DIR,
    answer,
    build_policy_collection,
    get_embedding_function,
    retrieve,
)

RAW_DIR = Path("data/raw")
OUTPUTS_DIR = Path("outputs")


def keyword_baseline_predict(question, policy_texts):
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best_file, best_overlap = "", -1
    for fname in sorted(policy_texts):
        doc_words = set(re.findall(r"[a-z]+", policy_texts[fname].lower())) - mock_llm.STOP
        overlap = len(q_words & doc_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_file = fname
    return best_file


def contains_fact(text, fact):
    return " ".join((fact or "").split()).lower() in " ".join((text or "").split()).lower()


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    eval_df = pd.read_csv(RAW_DIR / "policy_eval.csv", keep_default_na=False)
    policy_texts = {p.name: p.read_text(encoding="utf-8") for p in sorted(POLICIES_DIR.glob("*.txt"))}

    ef = get_embedding_function()
    col_400, chunk_counts_400 = build_policy_collection(size=400, overlap=60, embedding_fn=ef)
    print(f"400/60 chunks (total={sum(chunk_counts_400.values())}): {chunk_counts_400}")

    retrieval_rows = []
    answerable_sims, unanswerable_sims = [], []
    kw_correct = 0

    for _, row in eval_df.iterrows():
        q, exp_file = row["question"], row["expected_file"]
        hits = retrieve(col_400, q, k=3)
        top1_src, top1_sim = hits[0]["source"], hits[0]["similarity"]
        top3_srcs = [h["source"] for h in hits]
        hit3 = bool(exp_file and exp_file in top3_srcs)
        hit1 = bool(exp_file and exp_file == top1_src)

        if exp_file:
            answerable_sims.append(top1_sim)
            if keyword_baseline_predict(q, policy_texts) == exp_file:
                kw_correct += 1
        else:
            unanswerable_sims.append(top1_sim)

        retrieval_rows.append({
            "question": q,
            "expected_file": exp_file,
            "expected_fact": row["expected_fact"],
            "top1_source": top1_src,
            "top1_similarity": round(top1_sim, 4),
            "hit_at_3": hit3,
            "hit_at_1": hit1,
        })

    min_ans, max_unans = min(answerable_sims), max(unanswerable_sims)
    threshold = round((min_ans + max_unans) / 2.0, 4)

    print(
        f"Retrieval: top3={sum(r['hit_at_3'] for r in retrieval_rows if r['expected_file'])}/12, "
        f"top1={sum(r['hit_at_1'] for r in retrieval_rows if r['expected_file'])}/12, "
        f"keyword_baseline={kw_correct}/12"
    )
    print(
        f"Answerable sim: {min_ans:.4f}..{max(answerable_sims):.4f} "
        f"(mean {sum(answerable_sims) / len(answerable_sims):.4f})"
    )
    print(
        "Unanswerable sims:",
        [(r["question"], r["top1_similarity"], r["top1_source"]) for r in retrieval_rows if not r["expected_file"]],
    )
    print(f"Calibrated threshold={threshold:.4f}, margin={min_ans - max_unans:.4f}")

    mock_llm.reset()
    reset_client_stats()
    rag_eval_records = []
    grounded_hits = 0
    fallbacks = 0
    ungrounded_set = set()

    for r in retrieval_rows:
        g_ans, _, _ = answer(r["question"], col_400, threshold=threshold, k=3, grounded=True)
        u_ans, _, _ = answer(r["question"], col_400, threshold=threshold, k=3, grounded=False)
        ungrounded_set.add(u_ans)
        if r["expected_file"]:
            if contains_fact(g_ans, r["expected_fact"]):
                grounded_hits += 1
        elif g_ans == FALLBACK_ANSWER:
            fallbacks += 1

        rag_eval_records.append({
            "question": r["question"],
            "expected_file": r["expected_file"],
            "top1_source": r["top1_source"],
            "top1_similarity": r["top1_similarity"],
            "hit_at_3": r["hit_at_3"],
            "grounded_answer": g_ans,
            "ungrounded_answer": u_ans,
        })

    pd.DataFrame(rag_eval_records).to_csv(OUTPUTS_DIR / "rag_eval.csv", index=False)
    print(f"Grounded eval: facts={grounded_hits}/12, fallbacks={fallbacks}/4, unique_ungrounded={len(ungrounded_set)}")
    print("400/60 LLM stats:", get_client_stats())

    col_200, chunk_counts_200 = build_policy_collection(size=200, overlap=30, embedding_fn=ef)
    mock_llm.reset()
    reset_client_stats()
    fact_in_top3, grounded_hits_200 = 0, 0
    for _, row in eval_df.iterrows():
        if not row["expected_file"]:
            continue
        g_ans_200, _, hits_200 = answer(row["question"], col_200, threshold=threshold, k=3, grounded=True)
        if contains_fact(" ".join(h["text"] for h in hits_200), row["expected_fact"]):
            fact_in_top3 += 1
        if contains_fact(g_ans_200, row["expected_fact"]):
            grounded_hits_200 += 1

    print(
        f"200/30 chunk ablation: total_chunks={sum(chunk_counts_200.values())}, "
        f"fact_in_top3={fact_in_top3}/12, grounded_facts={grounded_hits_200}/12"
    )


if __name__ == "__main__":
    main()
