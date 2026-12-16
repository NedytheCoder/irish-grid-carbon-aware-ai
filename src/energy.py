"""Small helper so every model's energy is measured the same way with codecarbon.

How to use it:
    result, stats = measure("gbm_co2_intensity_train_0", train, seed)

This runs train(seed) while codecarbon measures the energy, and gives back:
    result: whatever train(seed) returned (for example the trained model)
    stats:  a dict with the run name, how long it took, the energy used and the CO2 emitted
"""
import pandas as pd
from codecarbon import EmissionsTracker

from config import RES


def measure(name, fn, *args, **kwargs):
    """Run fn while codecarbon measures it. Returns (fn's result, energy stats).

    *args and **kwargs are simply the inputs passed on to fn:
    measure("x", train, seed) runs train(seed).
    codecarbon also adds a row for this run to results/emissions.csv by itself.
    """
    # 1. Start measuring (a power reading every second)
    tracker = EmissionsTracker(project_name=name, output_dir=str(RES), log_level="error",
                               measure_power_secs=1)
    tracker.start()

    # 2. Run the function. "finally" makes sure we stop measuring even if fn crashes.
    try:
        result = fn(*args, **kwargs)
    finally:
        tracker.stop()

    # 3. Read back the row codecarbon just wrote for this run (the last row with this name)
    log = pd.read_csv(RES / "emissions.csv")
    rows_for_this_run = log[log["project_name"] == name]
    row = rows_for_this_run.iloc[-1]

    # 4. Keep the four numbers we need
    stats = {
        "run": name,
        "duration_s": float(row["duration"]),          # seconds
        "energy_kwh": float(row["energy_consumed"]),   # kWh
        "emissions_kg": float(row["emissions"]),       # kg CO2
    }
    return result, stats
