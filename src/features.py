"""Build the day-ahead forecasting dataset. Shared by all forecasting models.

Set-up: every day at 00:00 UTC (the 'issue time') we forecast each of the next 24 hours.
Every feature must be known at the issue time; this is what prevents data leakage.
"""
import numpy as np
import pandas as pd

TARGETS = ("co2_intensity", "snsp")              # the two things we forecast
ID_COLS = ("issue_time", "timestamp", "actual")  # columns that are NOT model inputs
LAG_HOURS = range(1, 24)   # values 1..23 hours before the issue time ("now" is lag 0)


def history_at_issue(values, rolling_24h, rolling_7d, issue_time):
    """Recent history known at the issue time. The same for all 24 forecast hours of one issue.

    Gives the simpler models roughly the same look-back as the transformer (which sees 7 days),
    so the comparison between models is about the method, not about how much history each one sees.
    """
    history = {}
    for k in LAG_HOURS:
        history[f"lag_{k}h"] = values.get(issue_time - pd.Timedelta(hours=k), np.nan)
    history["mean_last_24h"] = rolling_24h.get(issue_time, np.nan)   # average of the last day
    history["mean_last_7d"] = rolling_7d.get(issue_time, np.nan)     # average of the last week
    return history


def make_rows(h, target):
    """One row per forecast: issued at 00:00 UTC, for each of the next 24 hours."""
    rows = []
    hours_we_have = set(h.index)   # a set makes "is this hour in the data?" quick to check

    # Prepared once, used for every issue time (rolling means only count complete windows)
    values = h[target]
    rolling_24h = values.rolling(24, min_periods=24).mean()
    rolling_7d = values.rolling(168, min_periods=168).mean()

    issue_times = h.index[h.index.hour == 0]   # every midnight (UTC)
    for issue_time in issue_times:
        history = history_at_issue(values, rolling_24h, rolling_7d, issue_time)
        for horizon in range(1, 25):           # 1 to 24 hours ahead
            target_hour = issue_time + pd.Timedelta(hours=horizon)
            same_hour_yesterday = target_hour - pd.Timedelta(hours=24)

            # Skip this forecast if either hour is missing from the data
            if target_hour not in hours_we_have or same_hour_yesterday not in hours_we_have:
                continue

            hour_of_day = h.at[target_hour, "hour"]
            row = {
                "issue_time": issue_time,
                "timestamp": target_hour,
                "horizon_h": horizon,
                "persist": h.at[same_hour_yesterday, target],      # same hour yesterday (already known at issue time)
                "now": h.at[issue_time, target],                   # latest value known at issue time
                "hour_sin": np.sin(2 * np.pi * hour_of_day / 24),  # hour of day as a point on a circle,
                "hour_cos": np.cos(2 * np.pi * hour_of_day / 24),  # so 23:00 and 00:00 end up close together
                "dow": h.at[target_hour, "dow"],                   # day of week, 0 = Monday
                "month": h.at[target_hour, "month"],
                "actual": h.at[target_hour, target],               # the true value we are trying to predict
            }
            # Same hour 2 and 7 days earlier (weekly pattern), both already known at issue time
            row["same_hour_2d_ago"] = values.get(target_hour - pd.Timedelta(hours=48), np.nan)
            row["same_hour_7d_ago"] = values.get(target_hour - pd.Timedelta(hours=168), np.nan)
            row.update(history)

            # EirGrid's own forecasts for the target hour, if they were downloaded (see README limitations)
            if "wind_forecast" in h.columns:
                row["wind_forecast"] = h.at[target_hour, "wind_forecast"]
            if "demand_forecast" in h.columns:
                row["demand_forecast"] = h.at[target_hour, "demand_forecast"]

            rows.append(row)

    table = pd.DataFrame(rows)
    table = table.dropna()   # drop any row with a missing value
    return table


def feature_cols(D):
    """The model inputs: every column except the ID columns."""
    inputs = []
    for column in D.columns:
        if column not in ID_COLS:
            inputs.append(column)
    return inputs
