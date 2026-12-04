"""Turn a forecast into a warning: how many turns before a limit is reached."""
BUDGET_EUR = 10
CONTEXT_LIMIT = 256_000  # largest request size kept in the dataset


def turns_until(forecast_values, limit):
    """Return the number of turns before the limit is reached, or None."""
    # Start at 1: the first forecast value is one turn from now.
    for step, value in enumerate(forecast_values, start=1):
        if value >= limit:
            return step

    # The limit is not reached within the forecast horizon.
    return None