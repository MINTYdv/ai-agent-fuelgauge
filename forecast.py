from db import get_client
from timestral import TimestralForecaster
import numpy as np

db = get_client()
result = db.query_df("""
    SELECT turn, tokens_in, cost_eur FROM turns
    WHERE session_id = (SELECT session_id FROM turns GROUP BY session_id ORDER BY count() DESC LIMIT 1)
    ORDER BY turn
""")
result["total_cost_eur"] = result["cost_eur"].cumsum()

cut, horizon = 100, 20
past, future = result[:cut], result[cut:cut+horizon]

print(len(past), len(future))

model = TimestralForecaster.from_pretrained("mistralai/Timestral-123M")

#We want to forecast the total cost in euros & the tokens usage

#switch from (tokens_in, total_cost) (100, 2) to two rows for tokens_in and second for total_cost : shape is (2, 100)
context = past[["tokens_in", "total_cost_eur"]].to_numpy().T
output = model.forecast(context, prediction_length=horizon)

print(output.quantile_levels)
print(output.quantiles.shape)

# Index: [series, variate, step, quantile]
median_tokens = output.median[0, 0].numpy()
median_cost = output.median[1, 0].numpy()

print("Predicted cost:", median_cost.round(2))
print("Actual cost:   ", future["total_cost_eur"].to_numpy().round(2))

actual_cost = future["total_cost_eur"].to_numpy()

# Baseline: keep the average cost per turn of the last 20 turns
last_total = past["total_cost_eur"].iloc[-1]
slope = past["cost_eur"].tail(20).mean()
baseline_cost = last_total + slope * np.arange(1, horizon + 1)

# Mean absolute error in euros
timestral_error = np.abs(median_cost - actual_cost).mean()
baseline_error = np.abs(baseline_cost - actual_cost).mean()

print("Timestral error (EUR):", timestral_error.round(3))
print("Baseline error (EUR): ", baseline_error.round(3))

# Uncertainty range at the last step
low = output.quantile(0.1)[1, 0, -1].item()
high = output.quantile(0.9)[1, 0, -1].item()

print(f"80% range at turn +20: {low:.2f} to {high:.2f} EUR")