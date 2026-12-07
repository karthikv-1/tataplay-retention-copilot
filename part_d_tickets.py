import json
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import LLMClientError, call_llm, get_client_stats, reset_client_stats

RAW_DIR = Path("data/raw")
OUTPUTS_DIR = Path("outputs")
ALLOWED_LABELS = ["billing", "signal", "plan_change", "cancellation"]


class TicketRecord(BaseModel):
    subscriber_id: Optional[str]
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def prompt_value_to_openai_messages(prompt_value):
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    return [
        {"role": role_map.get(msg.type, msg.type), "content": msg.content}
        for msg in prompt_value.to_messages()
    ]


def invoke_prompt_value(prompt_value):
    return call_llm(prompt_value_to_openai_messages(prompt_value))


def run_client_demos():
    print("=== Task 1: llm_client demonstrations ===")

    mock_llm.reset()
    reset_client_stats()
    try:
        call_llm([{"role": "user", "content": "Hello"}], headers={"Content-Type": "application/json"})
    except LLMClientError as exc:
        print(f"(a1) missing auth -> {exc}")

    mock_llm.reset()
    reset_client_stats()
    try:
        call_llm([{"role": "user", "content": "Hello"}], url="https://openrouter.ai/api/v1/wrong")
    except LLMClientError as exc:
        print(f"(a2) wrong URL -> {exc}")

    mock_llm.reset()
    reset_client_stats()
    trunc_text = call_llm([{"role": "user", "content": "Hello"}], max_tokens=3)
    print(f"(b) max_tokens=3 -> text={trunc_text!r}, finish_reason={get_client_stats()['last_finish_reason']}")

    mock_llm.reset()
    reset_client_stats()
    no_mem = call_llm([{"role": "user", "content": "What is my name?"}])
    mock_llm.reset()
    reset_client_stats()
    with_mem = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"(c) without history={no_mem!r} | with history={with_mem!r}")

    mock_llm.reset()
    reset_client_stats()
    for i in range(30):
        call_llm([{"role": "user", "content": f"Ping {i}"}])
    print(f"(d) 30 calls -> {get_client_stats()}")


def run_classification():
    print("\n=== Task 2: Ticket classification ===")
    tickets_df = pd.read_csv(RAW_DIR / "tickets.csv")
    examples_df = pd.read_csv(RAW_DIR / "few_shot_examples.csv")
    readable = tickets_df.loc[tickets_df["text"].str.strip() != "..."].copy().reset_index(drop=True)

    weak_system = "TICKET CLASSIFIER. Classify the ticket."
    zero_shot_system = (
        "TICKET CLASSIFIER. You are a Tata Play customer support triage assistant. "
        "Classify the subscriber's primary intent into exactly one of these four allowed labels: "
        "billing, signal, plan_change, cancellation. "
        "Respond with only the label and do not create or invent any new labels."
    )
    examples_block = "\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}" for _, row in examples_df.iterrows()
    )
    few_shot_system = zero_shot_system + "\n\nReference examples:\n{examples}"

    def eval_prompt(system_template, partial_vars=None):
        mock_llm.reset()
        reset_client_stats()
        prompt = ChatPromptTemplate.from_messages([("system", system_template), ("human", "{ticket}")])
        if partial_vars:
            prompt = prompt.partial(**partial_vars)
        chain = prompt | invoke_prompt_value | StrOutputParser()
        preds = [chain.invoke({"ticket": txt}).strip() for txt in readable["text"]]
        valid = sum(p in ALLOWED_LABELS for p in preds)
        correct = sum(p == y for p, y in zip(preds, readable["true_category"]))
        stats = get_client_stats()
        return preds, valid, correct, stats

    weak_preds, weak_valid, weak_corr, weak_stats = eval_prompt(weak_system)
    zero_preds, zero_valid, zero_corr, zero_stats = eval_prompt(zero_shot_system)
    few_preds, few_valid, few_corr, few_stats = eval_prompt(few_shot_system, {"examples": examples_block})

    print(f"Readable tickets: {len(readable)} (dropped {len(tickets_df) - len(readable)} unreadable)")
    print(f"  weak:      valid={weak_valid}/{len(readable)}, correct={weak_corr}, 429_retries={weak_stats['retries_429']}")
    print(f"  zero-shot: valid={zero_valid}/{len(readable)}, correct={zero_corr} ({100.0 * zero_corr / len(readable):.2f}%), 429_retries={zero_stats['retries_429']}")
    print(f"  few-shot:  valid={few_valid}/{len(readable)}, correct={few_corr} ({100.0 * few_corr / len(readable):.2f}%), 429_retries={few_stats['retries_429']}")

    out_df = pd.DataFrame({
        "ticket_id": readable["ticket_id"],
        "true_category": readable["true_category"],
        "zero_shot": zero_preds,
        "few_shot": few_preds,
    })
    out_df.to_csv(OUTPUTS_DIR / "ticket_classification.csv", index=False)

    err_mask = out_df["few_shot"] != out_df["true_category"]
    err_df = readable.loc[err_mask, ["ticket_id", "true_category", "text"]].copy()
    err_df["few_shot"] = out_df.loc[err_mask, "few_shot"].values
    print("Few-shot errors:")
    print(err_df.to_string(index=False))


def run_extraction():
    print("\n=== Task 3: Pydantic demos & validated extraction ===")
    coerced = TicketRecord(subscriber_id=None, category="billing", urgency="3", wants_refund=False)
    print(f"Coerced urgency='3' -> {coerced.urgency} ({type(coerced.urgency).__name__})")

    for label, kwargs in [
        ("urgency=9", {"subscriber_id": None, "category": "billing", "urgency": 9, "wants_refund": False}),
        ("category='refund'", {"subscriber_id": None, "category": "refund", "urgency": 3, "wants_refund": True}),
    ]:
        try:
            TicketRecord(**kwargs)
        except ValidationError as exc:
            err = exc.errors()[0]
            print(f"{label} -> field={list(err['loc'])}, type={err['type']}, msg={err['msg']}")

    tickets_df = pd.read_csv(RAW_DIR / "tickets.csv")
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR. Extract the structured ticket record matching these instructions:\n{format_instructions}",
        ),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | invoke_prompt_value | parser

    mock_llm.reset()
    reset_client_stats()

    results = []
    fail_counts = {
        "total": 0,
        "not_valid_json": 0,
        "chatty_prose": 0,
        "unreadable": 0,
        "schema_violation": 0,
        "urgency_7": 0,
        "invalid_category": 0,
    }
    jsonl_lines = []

    for _, row in tickets_df.iterrows():
        tid = row["ticket_id"]
        ticket_text = row["text"]
        messages = prompt_value_to_openai_messages(prompt.format_prompt(ticket_text=ticket_text))

        record = None
        status = "manual_review"
        attempts = 0

        for attempt in range(1, 4):
            attempts = attempt
            try:
                if attempt == 1:
                    record = chain.invoke({"ticket_text": ticket_text})
                else:
                    record = parser.parse(call_llm(messages))
                status = "valid" if attempt == 1 else "valid_after_retry"
                break
            except OutputParserException as exc:
                raw_reply = exc.llm_output or ""
                if attempt == 1:
                    fail_counts["total"] += 1
                    try:
                        parsed_json = json.loads(raw_reply)
                        fail_counts["schema_violation"] += 1
                        if parsed_json.get("urgency") == 7:
                            fail_counts["urgency_7"] += 1
                        if parsed_json.get("category") not in ALLOWED_LABELS + ["other"]:
                            fail_counts["invalid_category"] += 1
                    except json.JSONDecodeError:
                        fail_counts["not_valid_json"] += 1
                        if ticket_text.strip() == "...":
                            fail_counts["unreadable"] += 1
                        else:
                            fail_counts["chatty_prose"] += 1

                if attempt < 3:
                    # mock_llm checks for "VALIDATION ERROR" prefix in follow-up user messages
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

        record_obj = json.loads(record.model_dump_json()) if record is not None else None
        entry = {"ticket_id": tid, "status": status, "attempts": attempts, "record": record_obj}
        results.append(entry)
        jsonl_lines.append(json.dumps(entry))

    (OUTPUTS_DIR / "ticket_extractions.jsonl").write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

    stats = get_client_stats()
    valid_records = [r["record"] for r in results if r["record"] is not None]
    print(
        f"Extraction outcomes: valid={sum(r['status'] == 'valid' for r in results)}, "
        f"valid_after_retry={sum(r['status'] == 'valid_after_retry' for r in results)}, "
        f"manual_review={sum(r['status'] == 'manual_review' for r in results)}"
    )
    print("First-attempt failures:", fail_counts)
    print(
        f"429 retries={stats['retries_429']} (total_posts={stats['post_calls']}), "
        f"wants_refund_true={sum(r['wants_refund'] is True for r in valid_records)}, "
        f"subscriber_id_null={sum(r['subscriber_id'] is None for r in valid_records)}"
    )


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    run_client_demos()
    run_classification()
    run_extraction()


if __name__ == "__main__":
    main()
