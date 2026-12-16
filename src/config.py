"""Shared settings for the whole pipeline. Change values here, not inside scripts or notebooks."""
from datetime import date
from pathlib import Path

import pandas as pd

# ---- Folders
ROOT = Path(__file__).resolve().parents[1]   # the repo folder (one level above src/)
RAW = ROOT / "data" / "raw"                  # raw API chunks (git-ignored, re-downloadable)
PROC = ROOT / "data" / "processed"           # clean hourly dataset (committed: handoff 1)
RES = ROOT / "results"                       # figures, scores, forecasts, codecarbon logs

# Create the folders if they don't exist yet
RAW.mkdir(parents=True, exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

# ---- Study period and train/test split
# Five most recent years of data. The test set is the final 12 months, so it covers every season.
START = date(2021, 11, 1)
END = date(2026, 10, 31)
SPLIT = pd.Timestamp("2025-11-01", tz="UTC")   # train on data before this, test on data after

# ---- What to download from EirGrid's Smart Grid Dashboard
# Chart types and the series ("areas") requested from each.
# If the probe shows a series comes back empty (e.g. windforecast), remove it here.
SERIES = {
    "co2": "co2emission,co2intensity",
    "default": "windactual,windforecast,demandactual,solaractual",   # demand forecast not returned by the API
    "interconnection": "interconnection",
    "snsp": "SnspAll",
}
# Days per API request. Set a chart to 1 if the probe's month test fails.
CHUNK_DAYS = {"co2": 31, "default": 31, "interconnection": 31, "snsp": 1}

# ---- The clean dataset
HOURLY_CSV = PROC / "eirgrid_hourly.csv"
number_of_days = (pd.Timestamp(END) - pd.Timestamp(START)).days + 1
EXPECTED_HOURS = int(number_of_days) * 24
TIMEZONE = "Europe/Dublin"
