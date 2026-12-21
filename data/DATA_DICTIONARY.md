# Data dictionary

Every file in `data/` is either copied unchanged from the original project's final run
or derived from those copies by a script in this repository. Original code that
produced each file is kept as evidence in `analysis/src/` (not re-run here).

Headline numbers (episode counts, AUCs and so on) are **not** stated here. They are
computed and checked against the run logs by `make_numbers.py` and stored in
`data/headline_numbers.json`.

## Files

| File | Rows | Made by | What it is |
|---|---|---|---|
| `haze_daily.csv` | 4,593 | `make_haze_daily.py` (this repo) | Slim public daily table: one row per day, 2014-04-01 to 2026-10-27 |
| `panel_national_ext.parquet` | 4,593 | `analysis/src/build_panel.py`, extended to 27 Oct 2026 by `analysis/audit/recheck/oct_build.py` | Full modelling panel, 97 columns |
| `fires_daily_2013_2025.parquet` | 4,475 | `analysis/src/fetch_fires.py` | NASA FIRMS daily fire counts per corridor box, 2013-10-01 to 2025-12-31 |
| `fires_daily_2026.parquet` | 300 | `analysis/src/fetch_fires_2026.py` (+ October extension) | Same, 2026-01-01 to 2026-10-27; see the 2026 caveat below |
| `predictions_h2.parquet` | 3,361 | `analysis/src/step8_decision.py` | Rolling-origin (out-of-sample) two-day-ahead probabilities, training years |
| `holdout_predictions_h2.parquet` | 239 | `analysis/src/step9_holdout.py` | Sealed 2026 holdout probabilities |
| `october_predictions_h2.parquet` | 260 | `analysis/audit/recheck/oct_score.py` | Holdout predictions extended into October 2026 |
| `decision_curves.csv` | 15 | `analysis/src/step8_decision.py` | Net benefit of a cancel rule by cost ratio r |
| `regime_probabilities.parquet` | 4,193 | `analysis/src/step7_run.py` (Bayesian, PyMC) | Daily probability the day is in the smoke regime |
| `ccf_results.npy` | n/a | `analysis/src/step5_eda.py` | Fire-to-PM2.5 cross-correlation by lag, with bootstrap bands |
| `step6b_summary.csv` | 3 | `analysis/src/step6b_classifier.py` | AUC, Brier score and log loss by forecast horizon (1 to 3 days) |
| `headline_numbers.json` | n/a | `make_numbers.py` (Stage 2) | Every number quoted in the report, slides and dashboard |

## `haze_daily.csv` columns

| Column | Type | Unit | Meaning | Source |
|---|---|---|---|---|
| `date` | date | YYYY-MM-DD | Calendar day, Singapore | panel index |
| `split` | text | n/a | `train`, `embargo` or `holdout`, assigned by **target** date. `holdout` = on or after 2026-01-01. `embargo` = the 3 issue days whose 2- or 3-day-ahead target crosses into the holdout, so they belong to neither side | `build_panel.add_split` |
| `psi_t` | number | PSI | Highest of the five regions' daily maxima of the rolling 24-hour PSI | NEA via data.gov.sg; `build_nea_daily.py` (`psi_max_regional`) |
| `pm25_t` | number | µg/m³ | Five-region average of daily mean PM2.5 | NEA via data.gov.sg; `build_nea_daily.py` (`pm25_mean_regional`) |
| `exceed_t` | 0/1 | n/a | 1 if `psi_t` > 100 (the band a school acts on) | `build_nea_daily.py` (`exceed_psi100`) |
| `y_exceed100_h2` | 0/1 | n/a | The forecast target: 1 if PSI > 100 **two days later**. Blank on the last 2 days of the record, which have no day+2 | `build_panel.py` |
| `sg_windspeed` | number | m/s | Singapore wind speed at 100 m, daily mean | ERA5 via Open-Meteo archive API (`wind_speed_unit: "ms"`); `fetch_weather.py` |
| `sg_rain` | number | log(1 + mm) | Singapore daily rainfall, log-transformed | ERA5 via Open-Meteo; `build_panel.py` |
| `fire_observed` | True/False | n/a | False if the satellite did not observe the region that day (outage or partial pass) | `fetch_fires*.py` |
| `fire_count_total` | integer | detections/day | Sum of the four boxes below | NASA FIRMS VIIRS S-NPP |
| `fire_count_riau` | integer | detections/day | Riau / north-central Sumatra, lat −1.0 to 3.0, lon 99.5 to 104.0 | `config.SOURCE_BOXES` |
| `fire_count_s_sumatra` | integer | detections/day | Jambi & South Sumatra, lat −5.0 to −1.0, lon 101.0 to 106.5 | `config.SOURCE_BOXES` |
| `fire_count_w_kalimantan` | integer | detections/day | West Kalimantan, lat −3.5 to 2.5, lon 108.5 to 111.5 | `config.SOURCE_BOXES` |
| `fire_count_cs_kalimantan` | integer | detections/day | Central & South Kalimantan, lat −4.5 to 1.0, lon 111.5 to 117.0 | `config.SOURCE_BOXES` |

**Missing fire days.** When `fire_observed` is False the fire counts are left
**blank (missing), never zero**: no detection is not the same as no fire. In
`haze_daily.csv` this affects 91 of 4,593 days. `make_haze_daily.py` asserts it.

**Note on the panel's fire columns.** The `fires_*` columns in `panel_national_ext.parquet`
are not counts. Each is the mean of log(1 + daily count) over a lag window (for example
`w0_3` = same day to 3 days back), as used by the models (`build_panel.py`, `config.FIRE_TRANSFORM`).
Use the `fire_count_*` columns above for plain counts.

## 2026 fire-data caveat (read before comparing 2026 fires with earlier years)

- **Two products.** Up to **30 Jun 2026** the fire data is NASA's standard-processing
  (SP) product with NASA's own `type` filter (vegetation fires only; 181 days in the file).
  From **1 Jul 2026** it is the near-real-time (NRT) product, which has no `type`
  column, so non-vegetation detections (gas flares, industrial heat) are removed with a
  **static mask** instead (119 days). Columns `fire_product` and `type_filter` in
  `fires_daily_2026.parquet` record which applies to each day.
- **How good the mask is.** Tested on labelled SP data never used to build it, the mask
  removes about **58% of non-vegetation detections** (recall 0.576); of the detections it
  removes, **90% really are non-vegetation** (precision 0.903). Counts after the mask are
  about **3.4% above** a type-filtered count (count bias +0.0335).
  Source: `analysis/src/fetch_fires_2026.py` (`validate_mask` defines these measures) and
  `data/fires_2026_mask_meta.json` (the stored values, copied from the original project),
  printed in `analysis/audit/runlogs/10_oct_build.txt` line 27.
- **The seam cannot be tested.** Every 2026 holdout event falls in the NRT half (Jul to Sep),
  and the SP half (Jan to Jun) has none, so model performance cannot be compared across
  the product switch. Source: `analysis/audit/runlogs/09_step9.txt`, section 6.

## Prediction files

| Column | File(s) | Meaning |
|---|---|---|
| `y` | all three | Actual outcome: 1 if PSI > 100 two days after the issue date |
| `p_model` | all three | The model's probability (logistic regression; features in `step6b_classifier.CANDIDATES`) |
| `p_persist` | `predictions_h2` | **Strong persistence** baseline: logistic regression on recent PM2.5 (`logpm25_w0_2`) and today's exceedance (`exceed_t`) only (`step8_decision.PERSIST_FEATURES`) |
| `p_strong` | holdout, october | The same strong persistence baseline, refit for the holdout (`step9_holdout.PERSIST_FEATURES`) |
| `p_clim` | holdout, october | Seasonal climatology: smoothed P(exceed given day of year), from training years only |
| `onset` | predictions_h2, holdout | True on the first exceedance day of an episode. Exceedance days separated by gaps of 3 days or fewer form one episode (`config.EPISODE_GAP_DAYS = 3`) |
| `continuation` | predictions_h2 | True on exceedance days that are not onsets |

Note: `auc_persist` in `step6b_summary.csv` is **plain** persistence, P(exceed at t+h given exceed today),
a weaker baseline than `p_persist` / `p_strong` above. Don't mix the two up.

## `decision_curves.csv` columns
Five cost ratios (r = 5, 10, 20, 50, 100) for each of three `kind`s.
`kind` (onset, continuation or pooled), `r` (cost ratio: how many cancelled days one
missed haze day is worth; **hypothetical**, a value judgement, not data), `threshold`
(= 1/(1+r), cancel when the probability is above it), `nb_model`, `nb_persist`,
`nb_all` (net benefit of the model, strong persistence, and cancelling every day),
`nb_lo`, `nb_hi` (block-bootstrap interval for `nb_model`).

## `regime_probabilities.parquet`
`p_smoke`: posterior probability that the day belongs to the smoke regime, from the
Bayesian regime model in `step7_run.py`. Not re-run in this repository (30 to 40 minutes in PyMC).
