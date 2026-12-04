"""Compare Timestral with a straight-line baseline on many sessions."""
import numpy as np
from timestral import TimestralForecaster

from db import get_client

HORIZON = 20
CUTS = [40, 70, 100]

db = get_client()
data = db.query_df("SELECT session_id, turn, cost_eur FROM turns ORDER BY session_id, turn")
model = TimestralForecaster.from_pretrained("mistralai/Timestral-123M")

timestral_errors = []
baseline_errors = []
inside_range = []
per_turn_errors = []

for session_id, session in data.groupby("session_id"):
    #session = dataframe with all the turns of the session

    total_cost = session["cost_eur"].cumsum().to_numpy()
    turn_cost = session["cost_eur"].to_numpy()

    for cut in CUTS:
        # Skip cuts that do not leave enough turns to check
        if len(session) - cut < HORIZON:
            continue

        past = total_cost[:cut].copy()
        actual = total_cost[cut:cut + HORIZON]

        output = model.forecast(past, prediction_length=HORIZON)
        predicted = output.median[0, 0].numpy()

        slope = turn_cost[cut - 20:cut].mean()
        baseline = past[-1] + slope * np.arange(1, HORIZON + 1)

        timestral_errors.append(np.abs(predicted - actual).mean())
        baseline_errors.append(np.abs(baseline - actual).mean())

        past_turns = turn_cost[:cut].copy()
        turn_output = model.forecast(past_turns, prediction_length=HORIZON)
        turn_median = turn_output.median[0, 0].numpy()
        predicted_from_turns = past[-1] + np.cumsum(turn_median)

        per_turn_errors.append(np.abs(predicted_from_turns - actual).mean())

        low = output.quantile(0.1)[0, 0, -1].item()
        high = output.quantile(0.9)[0, 0, -1].item()
        
        inside_range.append(low <= actual[-1] <= high)

wins = np.array(timestral_errors) < np.array(baseline_errors)

print("Tests:", len(wins))
print("Timestral median error (EUR):", np.median(timestral_errors).round(3))
print("Baseline median error (EUR): ", np.median(baseline_errors).round(3))
print("Timestral wins:", f"{wins.mean():.0%}")
print("Actual cost inside the 80% range:", f"{np.mean(inside_range):.0%}")

per_turn_wins = np.array(per_turn_errors) < np.array(baseline_errors)
print("Per-turn median error (EUR):", np.median(per_turn_errors).round(3))
print("Per-turn wins:", f"{per_turn_wins.mean():.0%}")