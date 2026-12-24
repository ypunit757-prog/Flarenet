# Forward test: FlareNet vs NOAA on days that had not happened when the forecast was made

**Too early to read: need at least 120 resolved days with at least 30 flare days; have 49 and 6.**

- Forecast days logged: 62; resolved (outcome known): 49; unresolved: 2; written up to 6 h after their day began (counted): 39; written later than that (excluded): 11; calendar days with no forecast logged: 0.
- Model fingerprints in the log: 2e0f2e52aa.
- Period: 2026-10-25 to 2026-12-23; flare days: 6.

## Days with both forecasts (49 days)

| forecaster | AUC | Brier | Brier skill | TSS (own threshold) |
|---|---|---|---|---|
| FlareNet | 0.864 | 0.088 | 0.181 | 0.504 |
| NOAA as published (TSS at 0.5) | 0.882 | 0.085 | 0.207 | 0.287 |
| NOAA recalibrated (frozen mapping) | 0.882 | 0.086 | 0.195 | 0.578 |

Paired intervals need at least 60 days with both forecasts.

## Notes

- Outcomes come from the live X-ray feed (preliminary data), with the same flare detection as training.
- A day is resolved only if enough X-ray data covers it; gaps are left empty, never guessed.
- Do not retrain or change the model during the test. If you do, start a new log.
