"""Watch a recorded agent session and ask an LLM for advice before a limit is hit.

The script reads from top to bottom:
    1. load one session from ClickHouse
    2. forecast the next turns with Timestral
    3. check how close the budget and context limits are
    4. ask an LLM for advice (Claude, Mistral... through LiteLLM)
    5. let a human approve or reject it

Every step is traced in Langfuse.
"""
import json
import os

import numpy as np
from dotenv import load_dotenv
from langfuse import get_client as get_langfuse
from langfuse import observe
from litellm import completion
from timestral import TimestralForecaster

from db import get_client
from fuel import BUDGET_EUR, CONTEXT_LIMIT, turns_until

load_dotenv()

# Any LiteLLM model name, written "provider/model". Override it with LLM_MODEL in .env.
# The matching key must be in .env (ANTHROPIC_API_KEY, MISTRAL_API_KEY...).
LLM_MODEL = os.getenv("LLM_MODEL", "anthropic/claude-opus-5-5")
TIMESTRAL_MODEL = "mistralai/Timestral-123M"
HORIZON = 20
WATCH_FROM = 0.8  # start watching once 80% of the budget is spent
ACTIONS = ["continue", "summarize", "switch_model", "stop"]

SYSTEM_PROMPT = """You monitor the cost and context size of an AI coding agent.
You receive a forecast. Do not compute new numbers, only use the ones given.
"turns_before_..." set to null means the limit is not reached within the horizon.
Choose one action:
- continue: no limit is close
- summarize: compress the conversation to shrink the context
- switch_model: use a cheaper model to slow down spending
- stop: the budget is about to be exceeded
Answer in JSON with two keys: "action" and "reason" (two short sentences)."""


@observe()
def load_session():
    """Return all the turns of the longest session."""
    db = get_client()
    session = db.query_df("""
        SELECT session_id, turn, tokens_in, cost_eur FROM turns
        WHERE session_id = (
            SELECT session_id FROM turns
            GROUP BY session_id
            ORDER BY count() DESC, session_id
            LIMIT 1
        )
        ORDER BY turn
    """)
    return session


@observe()
def make_report(past):
    """Forecast the next turns, using only the past turns.

    Return the report (for the LLM) and the cost curves (for the chart).
    """
    model = TimestralForecaster.from_pretrained(TIMESTRAL_MODEL)

    turn_cost = past["cost_eur"].to_numpy().copy()
    total_cost = np.cumsum(turn_cost)
    tokens = past["tokens_in"].to_numpy().astype(float)
    spent = total_cost[-1]

    # Central cost estimate: forecast the cost of each turn, then add them up.
    per_turn = model.forecast(turn_cost, prediction_length=HORIZON)
    expected_cost = spent + np.cumsum(per_turn.median[0, 0].numpy())

    # Pessimistic cost estimate: 90% quantile of the cumulative cost.
    cumulative = model.forecast(total_cost, prediction_length=HORIZON)
    high_cost = cumulative.quantile(0.9)[0, 0].numpy()

    # Context size.
    context = model.forecast(tokens, prediction_length=HORIZON)
    expected_tokens = context.median[0, 0].numpy()
    high_tokens = context.quantile(0.9)[0, 0].numpy()

    report = {
        "current_turn": len(past),
        "horizon_turns": HORIZON,
        "spent_eur": round(float(spent), 2),
        "budget_eur": BUDGET_EUR,
        "expected_cost_at_horizon_eur": round(float(expected_cost[-1]), 2),
        "turns_before_budget_expected": turns_until(expected_cost, BUDGET_EUR),
        "turns_before_budget_pessimistic": turns_until(high_cost, BUDGET_EUR),
        "context_tokens": int(tokens[-1]),
        "context_limit_tokens": CONTEXT_LIMIT,
        "context_limit_already_reached": bool(tokens[-1] >= CONTEXT_LIMIT),
        "turns_before_context_expected": turns_until(expected_tokens, CONTEXT_LIMIT),
        "turns_before_context_pessimistic": turns_until(high_tokens, CONTEXT_LIMIT),
    }
    curves = {"expected": expected_cost.tolist(), "pessimistic": high_cost.tolist()}
    return report, curves


@observe(as_type="generation")
def ask_llm(report):
    """Send the forecast to the LLM and return its advice."""
    options = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(report)},
        ],
        "max_tokens": 16000,
    }
    # Mistral has a JSON mode. Other models follow the instruction in the prompt.
    if LLM_MODEL.startswith("mistral/"):
        options["response_format"] = {"type": "json_object"}

    response = completion(**options)

    # Record the model and its token usage in the trace.
    get_langfuse().update_current_generation(
        model=LLM_MODEL,
        usage_details={
            "input": response.usage.prompt_tokens,
            "output": response.usage.completion_tokens,
        },
    )

    # Keep only the JSON object, in case the model adds text around it.
    text = response.choices[0].message.content or ""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON in the answer: {text!r}")
    advice = json.loads(text[start:end + 1])

    # Never trust the model blindly: only known actions are accepted.
    if advice.get("action") not in ACTIONS:
        raise ValueError(f"Unknown action: {advice}")

    return advice


@observe()
def ask_human(advice):
    """Nothing happens without a human approval."""
    answer = input(f"Approve '{advice['action']}'? [y/N] ")
    approved = answer.strip().lower() == "y"
    return {"action": advice["action"], "approved": approved}


@observe()
def watch():
    session = load_session()

    # Find the first turn where 80% of the budget is spent.
    # A live monitor would know this at that moment: no future data is used.
    total_cost = session["cost_eur"].cumsum().to_numpy()
    cut = turns_until(total_cost, BUDGET_EUR * WATCH_FROM)
    if cut is None:
        print("This session never gets close to the budget.")
        return

    past = session.iloc[:cut]
    report, _ = make_report(past)
    print(json.dumps(report, indent=2))

    print("Model:", LLM_MODEL)
    advice = ask_llm(report)
    print("\nAdvice:", advice["action"])
    print("Reason:", advice.get("reason"))

    decision = ask_human(advice)
    print("Decision:", "approved" if decision["approved"] else "rejected")


if __name__ == "__main__":
    watch()
    get_langfuse().flush()  # send the trace before the script exits
