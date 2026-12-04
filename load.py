"""Load 50 real Claude Code sessions into ClickHouse.

The script reads from top to bottom:
    1. settings
    2. read the file and compute the cost of each turn
    3. pick 50 sessions
    4. send the rows to ClickHouse
    5. print a summary
"""
import json
import os
import random

import clickhouse_connect
from dotenv import load_dotenv


# 1. SETTINGS

# Price in US dollars per million tokens: (input, output).
# These are assumptions: check them against the official price list.
PRICES = {
    "opus": (5, 25),
    "sonnet": (3, 15),
    "haiku": (1, 5),
    "fable": (10, 50),
}
USD_TO_EUR = 0.92

# A token read from the cache costs 10% of the input price.
# A new token, written to the cache, costs 125%.
CACHE_READ = 0.1
CACHE_WRITE = 1.25

MIN_TURNS = 60      # skip sessions that are too short
NB_SESSIONS = 50    # number of sessions to load


# 2. READ THE FILE AND COMPUTE THE COST OF EACH TURN
long_sessions = []

file = open("data/traces.jsonl")

for line in file: #1 line = 1 session
    session = json.loads(line)

    rows = []              # the rows of this session
    previous_hashes = {}   # for each model: the hashes of its previous request
    turn = 0

    for request in session["requests"]:

        # Keep only the main agent.
        if request.get("type") == "subagent":
            continue

        model = request["model"]
        hashes = request["hash_ids"]  # one hash per block of tokens sent

        # a) How many leading blocks are identical to the previous request?
        #    Those are read from the cache.
        old_hashes = previous_hashes.get(model, [])
        same_blocks = 0
        for old, new in zip(old_hashes, hashes):
            if old != new:
                break
            same_blocks += 1
        previous_hashes[model] = hashes

        # b) Split the input tokens into "cached" and "new".
        tokens_in = request["in"]
        tokens_out = request["out"]
        tokens_cached = min(same_blocks * session["block_size"], tokens_in)
        tokens_new = tokens_in - tokens_cached

        # c) Find the model price: "claude-opus-4-8" contains "opus".
        for name in PRICES:
            if name in model:
                price_in, price_out = PRICES[name]
                break
        else:
            raise ValueError(f"Unknown price for model {model}")

        # Compute the cost of this turn.
        cost_cached = tokens_cached * price_in * CACHE_READ
        cost_new = tokens_new * price_in * CACHE_WRITE
        cost_out = tokens_out * price_out
        cost_usd = (cost_cached + cost_new + cost_out) / 1_000_000
        cost_eur = cost_usd * USD_TO_EUR

        rows.append([
            session["id"], turn, request["t"], model,
            tokens_in, tokens_cached, tokens_out, cost_eur,
        ])
        turn += 1

    if len(rows) >= MIN_TURNS:
        long_sessions.append(rows)

file.close()
print(f"{len(long_sessions)} sessions found with at least {MIN_TURNS} turns")

random.seed(42)  # same seed = same sessions on every run
picked_sessions = random.sample(long_sessions, min(NB_SESSIONS, len(long_sessions)))

all_rows = []
for rows in picked_sessions:
    all_rows.extend(rows)

load_dotenv()
host = os.environ["CLICKHOUSE_HOST"].replace("https://", "").split(":")[0]

db = clickhouse_connect.get_client(
    host=host,
    username=os.environ["CLICKHOUSE_USER"],
    password=os.environ["CLICKHOUSE_PASSWORD"],
    secure=True,
)

# Create the table if it does not exist yet.
db.command("""
    CREATE TABLE IF NOT EXISTS turns (
        session_id    String,
        turn          UInt32,
        t             Float64,
        model         String,
        tokens_in     UInt32,
        tokens_cached UInt32,
        tokens_out    UInt32,
        cost_eur      Float64
    )
    ENGINE = MergeTree
    ORDER BY (session_id, turn)
""")

# Empty the table to avoid duplicates when the script is run again.
db.command("TRUNCATE TABLE turns")

columns = [
    "session_id", "turn", "t", "model",
    "tokens_in", "tokens_cached", "tokens_out", "cost_eur",
]
db.insert("turns", all_rows, column_names=columns)

result = db.query("""
    SELECT
        uniqExact(session_id),
        count(),
        round(sum(cost_eur), 2),
        max(tokens_in),
        round(sum(tokens_cached) / sum(tokens_in), 2)
    FROM turns
""")
nb_sessions, nb_turns, total_eur, max_context, cache_share = result.result_rows[0]

print("Sessions:", nb_sessions)
print("Turns:", nb_turns)
print("Total cost (EUR):", total_eur)
print("Largest context (tokens):", max_context)
print("Share read from cache:", cache_share)

# Cost per session: quartiles.
result = db.query("""
    SELECT quantiles(0.25, 0.5, 0.75)(session_cost)
    FROM (
        SELECT sum(cost_eur) AS session_cost
        FROM turns
        GROUP BY session_id
    )
""")
low, median, high = result.result_rows[0][0]
print("Cost per session in EUR (q25 / median / q75):", round(low, 2), "/", round(median, 2), "/", round(high, 2))