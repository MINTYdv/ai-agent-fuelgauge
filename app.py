"""Web interface for the agent fuel gauge.

Run it with: streamlit run app.py
"""
import pandas as pd
import streamlit as st
from langfuse import get_client as get_langfuse
from langfuse import observe

from agent import WATCH_FROM, ask_llm, load_session, make_report
from fuel import BUDGET_EUR, turns_until


@observe()
def analyze():
    """Load the session, forecast it and ask for advice, in a single trace."""
    session = load_session()
    total_cost = session["cost_eur"].cumsum().to_numpy()

    # Look at the session when 80% of the budget is spent: the rest is still unknown.
    cut = turns_until(total_cost, BUDGET_EUR * WATCH_FROM)
    if cut is None:
        return None

    report, curves = make_report(session.iloc[:cut])
    advice = ask_llm(report)

    return {
        "cut": cut,
        "total_cost": total_cost.tolist(),
        "report": report,
        "curves": curves,
        "advice": advice,
        "trace_id": get_langfuse().get_current_trace_id(),
    }


def build_chart(result, show_actual):
    """One row per turn, one column per line of the chart."""
    cut = result["cut"]
    horizon = result["report"]["horizon_turns"]
    chart = pd.DataFrame(index=range(1, cut + horizon + 1))

    chart.loc[1:cut, "Spent"] = result["total_cost"][:cut]
    chart.loc[cut + 1:, "Expected"] = result["curves"]["expected"]
    chart.loc[cut + 1:, "Worst case"] = result["curves"]["pessimistic"]
    chart["Budget"] = BUDGET_EUR

    if show_actual:
        actual = result["total_cost"][cut:cut + horizon]
        chart.loc[cut + 1:cut + len(actual), "What happened"] = actual

    return chart


def turns_label(turns, already_reached=False):
    """Text shown in a counter."""
    if already_reached:
        return "Reached"
    if turns is None:
        return "Not soon"
    if turns == 1:
        return "1 turn"
    return f"{turns} turns"


def save_decision(approved):
    """Attach the human decision to the trace of the analysis."""
    result = st.session_state.result
    langfuse = get_langfuse()
    langfuse.create_score(
        trace_id=result["trace_id"],
        name="human_approval",
        value=1.0 if approved else 0.0,
        data_type="BOOLEAN",
        comment=result["advice"]["action"],
    )
    langfuse.flush()
    st.session_state.decision = "Approved" if approved else "Rejected"


st.set_page_config(page_title="Agent Fuel Gauge", page_icon="⛽")
st.title("Agent Fuel Gauge")
st.caption("Know when your AI agent will run out of budget or memory.")

if st.button("Analyze", type="primary"):
    with st.spinner("Looking ahead..."):
        st.session_state.result = analyze()
        st.session_state.decision = None
        get_langfuse().flush()
    if st.session_state.result is None:
        st.info("This session stays well within budget.")

result = st.session_state.get("result")

if result:
    report = result["report"]

    left, middle, right = st.columns(3)
    left.metric("Spent", f"{report['spent_eur']:.2f} €", f"of {BUDGET_EUR} €", delta_color="off")
    middle.metric("Budget runs out in", turns_label(report["turns_before_budget_expected"]))
    right.metric(
        "Memory fills up in",
        turns_label(report["turns_before_context_expected"], report["context_limit_already_reached"]),
    )

    show_actual = st.toggle("Show what really happened")
    st.line_chart(build_chart(result, show_actual), x_label="Turn", y_label="Cost (€)")

    advice = result["advice"]
    st.subheader(advice["action"].replace("_", " ").capitalize())
    st.write(advice.get("reason", ""))

    if st.session_state.decision is None:
        approve, reject, _ = st.columns([1, 1, 3])
        approve.button("Approve", on_click=save_decision, args=[True])
        reject.button("Reject", on_click=save_decision, args=[False])
    else:
        st.success(st.session_state.decision)
