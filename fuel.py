"""Turn a forecast into a warning: how many turns before a limit is reached."""

def turns_until(forecast_values, limit):
    """Return the number of turns before the limit is reached, or None."""
    # Start at 1: the first forecast value is one turn from now.
    for step, value in enumerate(forecast_values, start=1):
        if value >= limit:
            return step

    # The limit is not reached within the forecast horizon.
    return None