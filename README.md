# irish-grid-carbon-aware-ai

Wind-following AI training under grid-stability ramp limits on the All-Island (Ireland and Northern Ireland) grid.
NCI MSc AI, Emerging AI Technologies and Sustainability (H9ETS), group CA with my fellow engineer Oluwanifemi Oyeleye Oyewole; @https://github.com/nifoyewole

## Setup (Windows)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.cuda.is_available())"   # should print True on a CUDA GPU
```

## Reproduce (in this order; notebooks run from their own folder, which Jupyter and VS Code do by default)

| Step | Command | Output |
|---|---|---|
| 1. Check the API and field names | open `src/fetch_eirgrid.ipynb`, set `PROBE_ONLY = True`, run all cells | printed summary |
| 2. Download Nov 2021 to Oct 2026 (resumable) | open `src/fetch_eirgrid.ipynb`, set `PROBE_ONLY = False`, run all cells | `data/raw/*.csv` (git-ignored) |
| 3. List raw fields (optional) | in `src/clean.ipynb`, run cells up to the optional "list the raw field names" cell (section 5) | printed list |
| 4. Build the hourly dataset | open `src/clean.ipynb` and run all cells | `data/processed/eirgrid_hourly.csv` |
| 5. Exploratory figure | open `src/explore.ipynb` and run all cells | `results/fig_co2_vs_snsp.png` |
| 6. Baseline forecasts | open `src/baselines.ipynb` and run all cells | `results/forecasts_baselines.csv`, `results/baseline_scores.csv`, `results/emissions.csv` |
| 7. Gradient boosting (LightGBM) | open `src/model_gbm.ipynb` and run all cells | `results/forecasts_gbm.csv`, `gbm_scores.csv`, `gbm_energy.csv` |
| 8. Transformer (GPU) | open `src/model_transformer.ipynb` and run all cells | `results/forecasts_transformer.csv`, `transformer_scores.csv`, `transformer_energy.csv` |
| 9. Simulation: baseline and oracle | open `simulation/baseline_oracle.ipynb` and run all cells (needs `pip install notebook`, or VS Code) | `results/sim_baseline_oracle_hourly.csv`, `sim_baseline_oracle_summary.csv` |
| 10. Simulation: oracle with ramp rules | open `simulation/oracle_rules.ipynb` and run all cells | `results/sim_oracle_rules_hourly.csv`, `sim_oracle_rules_summary.csv` |
| 11. Simulation: forecast case (needs steps 6, 7, 8 and 10; about 30 minutes) | open `simulation/forecast_rules.ipynb` and run all cells | `results/sim_forecast_rules_hourly.csv`, `sim_forecast_rules_summary.csv` |

| 12. Simulation: sensitivity checks (needs step 10; about 2 minutes) | open `simulation/sensitivity.ipynb` and run all cells | `results/sim_sensitivity_summary.csv` |

| 13. Figures for SQ1/SQ2 (needs steps 10-12; seconds) | open `simulation/figures.ipynb` and run all cells | `results/fig_sq1_safe_ramp.png`, `fig_sq2_tradeoff.png`, `fig_results_chain.png`, `fig_sensitivity.png`, `fig_overshoot.png` |

The sensitivity checks re-run the oracle with the four ramp rules for six other fleet settings, changing one thing at a time: capacity 1.25x, 1.5x and 2x the 795 MW average (24 h window), and windows of 4, 12 and 48 h (2,280 MW).

The forecast case plans one day at a time from the midnight forecasts (perfect day-ahead, persistence, linear regression, gradient boosting, transformer) under five ramp rules: none, fixed 600 MW, fixed 300 MW, flexible, and flexible with a 30 MW safety margin. Each day must end at or below 795 MW so the next day always has a valid plan. Missing forecast hours: SNSP is planned at the inertia floor; CO2 falls back to persistence. Plans are scored against the real CO2 and the real flexible cap.

All settings (dates, train/test split, series) live in `src/config.py`.

## Data

Source: EirGrid Smart Grid Dashboard (All-Island), via the JSON endpoint the dashboard uses.
15-minute CO2 intensity and emissions, wind, demand, solar, interconnector flows; 30-minute SNSP; resampled to hourly means.
Period: 1 Nov 2021 to 31 Oct 2026 (five years). Train/test split: before / from 1 Nov 2025, so the test set is the final 12 months (all seasons). Gradient boosting and the transformer use the last 90 days of the training period for early stopping.

Solar (published from mid-2025) and interconnector flows (from mid-2024) are not used as features because they do not cover the full period. SNSP has 11 days EirGrid does not publish (about 0.65%); the simulation treats missing SNSP hours as being at the inertia floor of 23,000 MW·s (strictest ramp limit; 42 hours in the test year).

Known caveats: the repeated hour at each October clock change is dropped; gaps of 3 hours or less are interpolated;
it is not yet confirmed whether the dashboard wind forecast is the day-ahead version or updated intraday.

## Forecast file format (handoff to the simulation)

`timestamp, issue_time, model, target, horizon_h, forecast, actual` (UTC timestamps; one forecast issued daily at 00:00 UTC for the next 24 hours).

## Energy measurement

All model energy is measured with codecarbon on the same machine: Google Colab with an NVIDIA Tesla T4 GPU (Linux).
Compare models by energy (kWh), not by codecarbon's kg CO2: Colab runs in US data centres, so the kg uses a US grid, not the Irish one.
