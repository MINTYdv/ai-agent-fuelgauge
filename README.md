<div align="center">

# ⛽ Agent Fuel Gauge

**Know when your AI agent will run out of budget or memory, before it happens.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Timestral](https://img.shields.io/badge/Forecasting-Timestral-FA520F)
![ClickHouse](https://img.shields.io/badge/Storage-ClickHouse-FFCC01?logo=clickhouse&logoColor=black)
![Langfuse](https://img.shields.io/badge/Tracing-Langfuse-111111)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

<img src="docs/demo.gif" alt="Analyzing an agent session, revealing what really happened and approving the advice" width="720">

</div>

> **Training project.** I built it to prepare for the **Mistral Vibe hackathon** and get hands-on with its tools before the event. It is a learning prototype, not a production service.

## The problem

A coding agent sends a growing context to the model at every turn. Cost piles up quietly, the context window fills up, and you usually find out too late.

Agent Fuel Gauge watches a session, forecasts the next 20 turns and suggests what to do: **continue**, **summarize**, **switch model** or **stop**. Nothing happens without a human approval.

## How it works

```mermaid
flowchart LR
    A[Claude Code traces] -->|load.py| B[(ClickHouse)]
    B --> C[Timestral<br/>quantile forecast]
    C --> D[Limit checks<br/>budget and context]
    D --> E[LLM advice<br/>through LiteLLM]
    E --> F{Human<br/>approval}
    C -.-> G[Langfuse traces]
    E -.-> G
    F -.-> G
```

**The model never does the math.** Timestral forecasts, plain Python counts the turns left, and the LLM only chooses and explains an action. Its answer is rejected if the action is not in the allowed list.

## Forecast against reality

The monitor looks at a real session once 80% of a 10 € budget is spent. Everything after that point is hidden from the forecast, then revealed.

<div align="center">
<img src="docs/reality-check.png" alt="Dashboard comparing the expected cost, the worst case and what really happened" width="720">
</div>

| Budget reached | Turns from the alert |
|---|---|
| Worst case (90% quantile) | 8 |
| **What really happened** | **11** |
| Expected (central forecast) | 15 |

Reality landed between the central forecast and the worst case. This is one session; the backtest below is the fair measure.

## Backtest

91 forecasts over 50 sessions, 20 turns ahead, each one using only past turns. The opponent is a straight line that repeats the average cost of the last 20 turns.

| Method | Median absolute error | Beats the straight line |
|---|---|---|
| Straight line (baseline) | 0.315 € | n/a |
| Timestral on cumulative cost | 0.344 € | 35% of tests |
| **Timestral on cost per turn** | **0.288 €** | 38% of tests |

**What I take from it**

- Forecasting the cost of each turn, then adding them up, gives the lowest median error.
- The straight line still wins most individual tests. Cumulative cost is close to linear, so it is a strong baseline.
- Timestral's real addition is an uncertainty range. Its 80% interval held the true value 70% of the time, so it is slightly overconfident.

## Every run is traced

<div align="center">
<img src="docs/langfuse-trace.png" alt="Langfuse trace showing data loading, forecast, LLM call and human approval" width="720">
</div>

## The data

Real [Claude Code traces published by SemiAnalysis](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k) (Apache 2.0): token counts and block hashes, no conversation text. Nothing is simulated.

| | |
|---|---|
| Sessions with at least 60 turns | 159 |
| Sessions loaded (fixed random seed) | 50 |
| Turns loaded | 7,699 |
| Share of input tokens read from cache | 97% |

## Getting started

You need Python 3.11, a [ClickHouse Cloud](https://clickhouse.cloud) service, a [Langfuse](https://langfuse.com) project and an API key for your LLM.

```bash
git clone https://github.com/MINTYdv/ai-agent-fuelgauge.git
cd ai-agent-fuelgauge

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # then fill in your keys
```

Download the traces (about 570 MB). The Timestral weights (about 490 MB) are fetched on first use.

```bash
mkdir -p data
curl -L -o data/traces.jsonl https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/resolve/main/traces.jsonl
```

Then run:

```bash
python load.py          # load the sessions into ClickHouse
python backtest.py      # compare Timestral with the baseline
streamlit run app.py    # open the dashboard
python agent.py         # same analysis in the terminal
```

### Choosing the model

The advisor goes through [LiteLLM](https://github.com/BerriAI/litellm), so switching provider is one line in `.env`:

```bash
LLM_MODEL=anthropic/claude-opus-5-5
LLM_MODEL=mistral/mistral-large-latest
```

The screenshots above were produced with Claude.

## Project layout

| File | Role |
|---|---|
| `load.py` | Reads the traces, estimates the cost of each turn, fills ClickHouse |
| `db.py` | Shared ClickHouse connection |
| `forecast.py` | First Timestral experiment on a single session |
| `backtest.py` | Backtest against the straight-line baseline |
| `fuel.py` | Limits and "turns left" computation |
| `agent.py` | Forecast, LLM advice, human approval, tracing |
| `app.py` | Streamlit dashboard |
| `test.py` | Quick ClickHouse connection check |

## Limitations

- **Costs are estimates.** Prices and the exchange rate are assumptions set in `load.py`, and cache hits are inferred from block hashes.
- **The context limit is hard to test.** The dataset drops requests above 256,000 tokens, which is also the limit used here, so these traces cannot confirm a "context full" prediction.
- **Sessions are replayed**, not monitored live.
- **Sudden jumps are hard to forecast**, such as an agent reading a very large file.

## Next steps

- Live monitoring, turn by turn, on sessions kept out of the backtest
- Better calibrated uncertainty ranges
- Applying the approved action to the running agent

## Credits

[Timestral](https://github.com/mistralai/timestral) by Mistral AI (weights under a modified MIT license, with a revenue restriction) · Traces by [SemiAnalysis](https://huggingface.co/semianalysisai)
