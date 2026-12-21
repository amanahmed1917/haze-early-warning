# Validation log

Every external check the pipeline has been held to, with the result. Checks
are recorded whether they passed or not; a check that was run and failed is
more informative than one that was never run.

---

## Step 1 — NEA air quality

**Source decision.** The real-time API (`api.data.gov.sg/v1/environment/*`)
returns HTTP 500 for every date before late May 2016 and is patchy after it
(some 2016 days return 0 of 24 hours). Using it would have silently dropped
2015 — 46 of 91 exceedance days and all six days above PSI 200. We use the
curated historical datasets instead, served via the datastore API.

| Dataset | ID | Coverage | Rows |
|---|---|---|---|
| Historical 24-hr PSI | `d_b4cf557f8750260d229c49fd768e11ed` | 2014-04-01 → 2026-09-30 | 109,584 |
| Historical 1-hr PM2.5 | `d_6c0d5fc34838b12472475fdb73c0af29` | 2014-04-01 → 2026-09-30 | 109,584 |

**Timestamp convention — hour-ENDING.** Record runs `2014-04-01 01:00` →
`2026-10-01 00:00`, i.e. 4,566 × 24. Under hour-beginning a record covering
1 Apr 2014 – 30 Sep 2026 would start at 00:00 and end at 23:00. It does not.
A midnight stamp is hour 24 of the *previous* day, so the calendar day is the
day of `stamp − 1 hour`. Using `stamp.date()` misfiles 1/24 of every day.

**Source defects repaired** (keyed by `_id`, never by raw string — three of
the four malformed strings are also legitimate stamps elsewhere in the file):

| `_id` | Reads | Repaired to | Evidence |
|---|---|---|---|
| 16956 | `7/3/2016 0:00` | `7/3/2016 12:00` | sits between 11:00 and 13:00 |
| 17616 | `2016-04-04 010:00:00` | `4/4/2016 0:00` | between 3 Apr 23:00 and 4 Apr 1:00 |
| 35640 | `24/4/2018 0:00` | `25/4/2018 0:00` | between 24 Apr 23:00 and 25 Apr 1:00 |
| 38355 | `16/8/2018 2:00` | `16/8/2018 3:00` | between 2:00 and 4:00 |

`_id` 38355 is invisible to a row count: its duplicate and its gap fall on the
same day, so the day still totals 24. Only a per-day check that the hour set is
exactly {1..24} catches it.

**Gap-filling check (red flag 13).** Zero missing values across twelve years
is suspicious, so we looked for the fingerprints of a fill:

| | 24-hr PSI | 1-hr PM2.5 |
|---|---|---|
| hours in flat runs ≥6h | ~21% | 0.03–0.08% |
| longest flat run | 42h | 11h |
| longest linear (constant-slope) run | 17h | 5h |
| all five regions identical | — | 37 hours (0.03%), none in runs |

PSI is a 24-hour rolling mean and is *inherently* smooth, so flat runs there
are innocent; the contrast with unsmoothed hourly PM2.5 is the argument. The
longest PM2.5 flat runs all sit at very low concentrations (2–13 µg/m³), which
is integer rounding on clean days.
**Verdict:** no evidence of large-scale filling. Short 1–2 hour interpolations
cannot be ruled out and are stated as a limitation.

**Anchors — all pass.**

| Check | Expected | Got |
|---|---|---|
| west PM2.5, 2015-10-19 23:00 | 471 µg/m³ | 471 (unique in 547,920 values) |
| central peak 24-hr PSI, 2026-09-29 | 167 | 167 |
| days max regional PSI > 100 | 91 | 91 |
| days max regional PSI > 200 | 6, all 2015 | 6, all 2015 |
| by year | 2015:46, 2026:15, 2019:11, 2014:9 | identical |
| non-haze exceedance days | 4 listed dates | identical 4 |
| episodes | 17 | 17 (see note) |

**Episode-count note.** First attempt gave 19. The cause is definitional, not
a data error: "gaps of up to three days" can mean `date_diff ≤ 3` (two clear
days between) or three *clear days* between (`date_diff ≤ 4`). The readings
differ on exactly two September 2026 pairs. We use "clear days between", the
plain meaning, which reconciles to 17. Written into `build_nea_daily.episodes`.

**Target audit (red flag 2).** 4 of 91 exceedance days are not PM2.5-driven
(4.4%), under the 10% switch rule, so the PSI target stands. Flagged and
retained, not deleted. 20 further days have moderate PM2.5; 19 sit inside
known multi-day episodes (genuine haze tails). Only **2014-10-12** is isolated
and still wants an hourly look.

**Leakage magnitude.** Exceedances counted by daily max of the rolling 24-hr
PSI: **91**. By end-of-day PSI only (window entirely inside the day): **57**.
A 37% difference, which is the target-leakage problem made concrete.

---

## Step 2 — NASA FIRMS fire detections

**Source decision.** Country-level yearly archive (`viirs-snpp_{year}_
Indonesia.csv`), VIIRS S-NPP only, 2013–2025. It is the reprocessed standard
product and — unlike the near-real-time feed — carries the `type` column.

**Why `type` matters.** Industrial/static detections (`type 2`) grow from
5,399 in 2013 to 11,812 in 2023. That is infrastructure, not burning; left in,
it masquerades as a rising fire trend.

**Box geometry bug, caught before use.** The first `config.py` defined
overlapping source boxes — the two Kalimantan boxes overlapped over
lat [−3.1, 0.9] × lon [110.9, 114.2]. Every detection there would have been
counted twice with nothing in the output to reveal it. Boxes are now half-open
intervals and `assign_box` asserts non-overlap on every run.

**Outage detection — data-driven, not declared.** A day is an outage when
*nothing reported anywhere in Indonesia*; a day is partial when only one of
the two daily satellite passes reported.

The detection domain matters enormously:

| domain | outage days | partial | total blanked |
|---|---|---|---|
| Indonesia-wide | 38 | 33 | **71 (1.6%)** |
| our four corridors only | 90 | 394 | 484 (10.8%) |

Restricted to the corridors, quiet wet-season days masquerade as outages. The
first 2026 run made exactly this mistake (blanked 12% of 273 days) and was
redone Indonesia-wide.

**Detector validation:** without being given it, the detector independently
found the documented S-NPP outage of 2022-07-27 → 2022-08-10.

**Newly found outages**, absent from the prior build: 2024-07-11→16 (6 days),
2024-07-25→29 (5), 2024-05-31→06-03 (4), 2024-11-04→06 (3), and single days
2021-08-04, 2023-07-27, 2023-11-02, 2024-09-27, 2025-11-12.

**Cost of blanking:** of the 71 affected days, **none is an exceedance day**;
the lag windows touch only 2 exceedance days (8–14 day window).

**Sanity checks.** Mean daily detections peak Sep (1,603) > Oct (1,071) >
Aug (733). Worst years 2015 > 2014 > 2019. Both as expected.

**Count vs FRP:** r = 0.974 raw, 0.981 on log1p (prior audit: 0.975).
Redundant — FRP dropped, count kept on a log1p scale.

---

## Step 2b — the 2026 holdout and the SP/NRT seam (red flag 8)

**The seam is unavoidable.** The key's availability endpoint pins it:
`VIIRS_SNPP_SP` ends **2026-06-30**; `VIIRS_SNPP_NRT` begins 2026-07-01. The
September holdout episode lies entirely in NRT, and NRT does not carry `type`.

**Substitute for `type`: a static non-vegetation mask.** Volcanoes and gas
flares do not move, so their locations are learned from 1.87 M labelled
in-box SP detections (2013–2025) and applied to NRT. Validated on 2026 H1,
which is SP (labelled) and was never used to build the mask.

Tuned over cell size × minimum detections × non-vegetation fraction, selected
by **F0.5** (precision weighted double).

> Selecting on |count bias| instead — the obvious choice — is a trap: it
> rewards settings that over-delete real fires because those deletions offset
> the flares missed. The first run did this and ranked the *worst*-precision
> option best.

> A first attempt also trained on the corridor area but validated
> Indonesia-wide, dragging in Java/Sulawesi/Papua volcanoes the mask had never
> seen. Recall collapsed to 6.9% and apparent bias blew out to +31%. Fixed by
> training and validating on the same footprint.

**Result:** cell 0.02°, min 2 detections, >50% non-vegetation.
Precision **90.3%**, recall **57.6%**, residual count bias **+3.35%**.

**What the residual means in model units.** The predictor is
`log1p(daily count)`, so the same absolute contamination is large on a quiet
day and invisible on a burning one. Non-vegetation load inside the boxes is a
near-constant **4.4 detections/day**; **1.9/day** survive the mask. Against an
SD of log1p(daily count) of 1.901:

| daily detections | bias (log units) | as % of one SD |
|---|---|---|
| 10 | +0.1577 | 8.30% |
| 100 | +0.0184 | 0.97% |
| 1,000 | +0.0019 | 0.10% |
| 5,000 | +0.0004 | 0.02% |

The contamination is material only on quiet days and negligible during the
September episode, when counts run in the thousands.

**Route consistency — API vs yearly archive, September 2025 (both SP):**

| | |
|---|---|
| correlation | **0.999990** |
| total, API | 10,592 |
| total, archive | 10,505 |
| difference | **+0.83%** |
| days identical | 13 / 30 |
| largest daily difference | 27, on a 2,282-detection day (1.2%) |

The API is consistently *slightly higher*. The likely cause is footprint: our
API request is a rectangle, while the archive is clipped to NASA's Indonesia
country polygon, so the rectangle picks up a little non-Indonesian land near
the Riau box. Direction and magnitude are both stable. **Stated as a known
+0.8% level difference between the 2013–2025 and 2026 fire series**, which is
smaller than the mask residual and far smaller than one SD of the predictor.

**Holdout integrity — the check that matters most:**

```
2026 exceedance days : 15  (2026-09-04 .. 2026-09-30)
2026 blanked days    : 20
direct overlap       : 0
lag window 0-3       : 0 exceedance days lose any fire day
lag window 4-7       : 0
lag window 8-14      : 0
```

**No blanked day touches the September 2026 episode in any lag window.** The
holdout has complete fire coverage.

---

## Step 3 — ERA5 weather

**Source decision.** Singapore's open data has no usable historical
wind-direction series (NEA daily weather stops in 2017, direction column
empty, real-time API keeps no archive). ERA5 via Open-Meteo fills it. Five
points: Singapore plus the four source-corridor centroids. Both 10 m and
100 m wind — the prior pull recorded that only 10 m was available, which is
wrong.

**Timezone verified independently.** Mean temperature and mean
boundary-layer height both peak at **05:00 on returned stamps = 13:00 SGT**.
Had the API silently returned local time, the peak would sit at 05:00 in the
morning. Stamps are GMT as requested.

**Completeness.** 570,000 point-hours, 4,748 days, **zero days without 24
hours at every point**.

**One gap.** `boundary_layer_height` absent **2024-01-02 → 2024-06-30** (181
days) at all five points, every other variable complete — an ERA5 product
gap. Zero exceedance days inside it. Not imputed.

**Monsoon climatology — passes.** Jan–Apr from NNE (12–28°), May–Sep from
S/SSE (162–171°), Nov–Dec from NNW/N. Textbook reversal.

**Red flag 4 quantified.** Singapore's wind is a poor proxy for wind at the
sources:

| corridor | r(u) | r(v) | mean abs alignment error |
|---|---|---|---|
| riau | 0.787 | 0.834 | 0.350 |
| s_sumatra | 0.225 | 0.876 | 0.426 |
| w_kalimantan | 0.328 | 0.631 | 0.517 |
| cs_kalimantan | 0.263 | 0.385 | 0.597 |

On a −1..+1 scale, a mean error of 0.6 means Singapore's wind says almost
nothing about whether Kalimantan's smoke is inbound.

**Design finding.** On 2015-10-19 (the 471 µg/m³ night) Riau's 10 m and 100 m
alignments disagreed completely (+0.92 vs −0.93) — both winds were 0.1–0.2 m/s.
**Direction is meaningless when the air is still.** Justifies speed-weighting
empirically rather than by assumption.

**The wind episode.** A hand-built transport index lost to raw fire counts at
every lag (see SPEC §5a), and that failure was wrongly reported as evidence
against the wind hypothesis. The pre-registered re-test (SPEC §5b,
`audit/PREREGISTRATION_wind.md`) overturned it: R² 0.3857 → 0.4766, three of
four families surviving Holm correction, and the AQ2 interaction significant
at p = 1.2e-06 with a crossover stable at 14.6–16.4 Sumatra fires/day across
all four mandatory subsets. Two coefficients came out against prediction
(boundary-layer height, Kalimantan) and are reported as such.

---

## Step 3b — climate indices

**Sources, authoritative:**
- ONI — `cpc.ncep.noaa.gov/data/indices/oni.ascii.txt`, 920 values, 1950-01 to
  centred 2026-08
- DMI — `psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data`, 1,877
  values, 1870-01 to 2026-05

**Red flag 7 confirmed at source.**

| ONI season | centred | value |
|---|---|---|
| JJA 2026 | Jul 2026 | **+1.80** ← the value the prior build carried forward |
| JAS 2026 | Aug 2026 | **+2.16** ← the review's figure |
| ASO 2026 | Sep 2026 | **not yet published** — needs October SST |

**Red flag 6 handled by construction, not by arithmetic.** Instead of a fixed
two-month lag we stamp every index value with the date it first became public
(centre month + 2 months, day 8 — NOAA publishes in the first week; the 8th
is a margin) and `merge_asof` each analysis day to the most recent
already-published value.

Look-ahead then becomes structurally impossible rather than arithmetically
avoided, and the ragged edge handles itself. **Assertion passes: no index
value is ever used before its publication date.**

What the model actually sees during the holdout episode:

| day | ONI | centred | published | age |
|---|---|---|---|---|
| 2026-09-04 | +1.39 | 2026-06 | 2026-08-08 | 27 d |
| 2026-09-20 | +1.80 | 2026-07 | 2026-09-08 | 12 d |
| 2026-09-30 | +1.80 | 2026-07 | 2026-09-08 | 22 d |

The newest ONI a forecaster could have held in September 2026 is the one
centred on July. The prior build's August value of 1.80 was look-ahead: on
2026-08-15 the latest published value was **+1.39**, centred June.

**Staleness, stated.** ONI centre runs 1.9–3.0 months behind; DMI 1.9–4.0
months (DMI publishes more slowly, and its latest value is 2026-05). DMI is
therefore a weak, stale predictor by construction — reported, not hidden.

**Red flag 12 handled.** Full index history is fetched (1950 / 1870) and
joined across the whole fetch window, so there are **0 missing days** at
either end. The prior build trimmed before building lags and manufactured
blanks in April 2014.

---

## Step 4 — the modelling panel

**Structure.** One row = one **issue time** (end of day *t*). Predictors are
built by shifting backward only; targets and Setup-B oracles by shifting
forward only, and the two never share a code path. Leakage therefore requires
a deliberate mistake rather than an oversight.

National panel **4,566 × 82**. Region panel **22,830 × 84**, for the Bayesian
hierarchical model only (flag 1).

**Leakage unit test.** Every numeric value in every source frame is corrupted
at dates strictly after 2019-09-14, the predictors are rebuilt, and all 47
predictor values on or before that date are compared. **PASS — not one
changed.** Written as a test rather than a comment because "predictors only
look backward" stays true until someone adds a centred rolling mean.

**Train / embargo / holdout.** 4,290 / 3 / 273. Splitting on issue date alone
leaks: issue date 2025-12-30 with h=3 targets 2026-01-02, inside the holdout.
Issue dates whose furthest target crosses the boundary are embargoed and used
by neither side. Verified: furthest training target is 2025-12-31.

### Round 1 — thirteen internal checks, all pass

Event targets reconcile exactly (91 at every horizon). Setup A / Setup B /
target column sets are provably disjoint (45 / 9 / 21). Every missing value is
traced to a **computationally verified** cause, not an assumed one:

| cause | columns | verification |
|---|---|---|
| ERA5 blh product gap | 1 | known window |
| fire outage windows | 11 | coverage < 60% |
| `nofire_*` indicators | 2 | NaN set **equals** outage set exactly |
| `align_*` windows | 2 | NaN only where window fully unobserved |
| `fxa_*` products | 4 | NaN **equals** union of its two inputs |
| first-row difference | 1 | single row, predates NEA's record |

**Collinearity recorded:** `fires_total_*` regressed on the two corridor
columns gives R² = 0.984–0.988, **VIF ≈ 63–85**. Total and corridor columns are
alternatives, never to be used together.

### Two check failures that were CHECK errors, not data errors

Both verified independently before any check was touched — amending a check
because it failed is how a real fault gets hidden.

1. *"Unexplained missingness in `fxa_*`, `logpm25_delta`."* `fxa` NaN pattern
   is byte-identical to its fire input (83 = 83); `logpm25_delta` has exactly
   one NaN, on the first row, because the previous day predates NEA's record.
   The classifier was too narrow.
2. *"Season terms fail to separate January from July."* Both months sit near a
   **zero-crossing of sine**, so `sin1` alone cannot separate them — a property
   of the sine, not a defect. The (sin, cos) **pair** separates them at
   **1.976 of a maximum 2.0**. The check tested one leg of a two-leg encoding.

### Round 2 — five external checks, all pass

**End-to-end reconciliation.** Six random days recomputed by hand from the raw
hourly files; `pm25_t` and `y_psi_h2` match the panel to 1e-9. **0 mismatches.**

**SP/NRT fire seam (flag 8 residual).** Jul–Sep mean `fires_total_w0_3` by
year holds season fixed. 2026 sits at **+1.55 SD** of the 2014–2025 mean —
inside the historical range, second only to 2015. The Jun→Jul rise in 2026
(+1.435) exceeds the 2014–25 norm (+0.990), consistent with 2026 being a large
fire year; **not conclusive either way, and stated as such.**

**No extrapolation.** Across seven key predictors, **0.0%** of holdout values
fall outside the training range.

**Holdout event density.** train 1.77% vs holdout 5.54% — **3.1×**. The
single-episode problem quantified: holdout skill is not comparable to a
cross-validated estimate.

**Persistence baseline — the bar every model must clear:**

| horizon | logPM2.5 RMSE | R² | exceedance precision = recall |
|---|---|---|---|
| t+1 | 0.2795 | +0.559 | 72.4% |
| t+2 | 0.3498 | +0.310 | 60.5% |
| t+3 | 0.3785 | +0.192 | 59.2% |

### A genuine logic flaw, found and fixed

`align_*` was filled with 0.0 in **two different situations**: no fires burning
(undefined) and satellite outage (**unknown**). Telling the model "the wind was
perpendicular" when it means nothing of the sort.

It reached the model: the 0–3 day fire window tolerates one blank day at 60%
coverage, so **only 55 of 89 outage days were dropped by the fire-NaN — 34
carried a fabricated zero into the fit.**

Fixed: outage → NaN (row drops); genuine zero-fire → 0 with a `nofire_*`
indicator so the two stay distinguishable.

**The pre-registered §5b result was re-run from the panel with the fix:**

| | registered | after fix |
|---|---|---|
| n | 4,346 | 4,282 |
| R² controls → full | 0.3857 → 0.4766 | 0.3885 → 0.4804 |
| W1 / W2 / W3 / W4 verdicts | ✓ / ✗ / ✓ / ✓ | **identical** |
| `align_sumatra` | −0.2177 | −0.2165 |
| `fires × align` | +0.0788 | +0.0790 |
| crossover | 14.8 fires/day | **14.5 fires/day** |

A real bug fix that removed 64 contaminated rows moved the crossover by 0.3
fires/day and changed no conclusion. Also fixed: the panel now carries the
pre-registered columns (`*_prereg`, Kalimantan fires at lags 3–7) so the
registered analysis is reproducible from the panel rather than from a separate
script that could drift away from it.

---

## Pre-Step-5 foundation review

Seven questions nothing earlier had asked, chosen because a wrong answer would
invalidate downstream work rather than raise an error.

| # | question | result |
|---|---|---|
| R1 | 24-hr PSI discontinuity at the 2016 reporting change? | **no step** — PSI/PM2.5 ratio spread 25% across five periods, driven by ozone on clean days, not by a definitional break |
| R2 | does the satellite night pass shift our fire dates? | **false alarm — design verified correct** |
| R3 | are we modelling the thing we decide on? | **HIGH — real divergence, architectural remedy** |
| R4 | NRT vs SP confidence mix at the seam? | filter keeps 96.4% (SP) vs 94.8% (NRT), 1.6pt — OK |
| R5 | confidence filter stable across the record? | 94.6–97.7%, spread 3.1pt — OK |
| R6 | are 10 m and 100 m wind distinct fields? | yes; 100 m is 75% faster, direction differs 5.6–12.0° — OK |
| R7 | how much of ERA5 is preliminary? | 66 holdout days (24% of holdout) may be ERA5T — LOW |

### R2 — the night-pass scare, and why the design was already right

46% of in-box detections come from the satellite's night pass, and that share
*rises with fire intensity* (2015: 51%, 2025: 17%) — smouldering peat burns
around the clock, so the bias would have been largest exactly when it mattered
most.

Tested directly against the local-at-source burning date (Sumatra and West
Kalimantan UTC+7, Central/South Kalimantan UTC+8):

| | SGT date (ours) | UTC date |
|---|---|---|
| 2015 day pass | 100.0% | 100.0% |
| 2015 **night pass** | **100.0%** | **0.0%** |
| 2015 overall | **100.0%** | 48.7% |
| 2025 overall | **100.0%** | 83.3% |

Our SGT assignment reconstructs the local burning day **exactly**. Assigning
on the raw UTC date — the obvious thing to do — would have split every local
burning night across two calendar dates, and in 2015 would have misfiled more
than half of all detections. Singapore sits within an hour of Indonesian local
time and the passes fall at ~01:30 and ~13:30 local, far from midnight.

**No change needed. Step 5 lag estimates are not biased by this.**

### R3 — the regression and the classifier answer different questions

| subset | n | corr(log **mean** PM2.5, log max PSI) | corr(log **max** PM2.5, …) |
|---|---|---|---|
| all days | 4,566 | 0.882 | 0.892 |
| PSI > 80 (decision zone) | 194 | **0.782** | 0.778 |
| PSI > 100 (exceedances) | 91 | **0.684** | 0.676 |

The obvious fix — switching the response to the max across regions, matching
the decision target's spatial statistic — makes it **slightly worse**. So the
divergence is not spatial; it is that PSI is the maximum of six sub-indices
and PM2.5 is one pollutant.

**Standing rule, added to ANALYSIS_PROTOCOL:** the distributed-lag regression
answers AQ1/AQ3 (*why* haze happens, on log PM2.5) and the logistic model
answers AQ4 (*will it exceed*, on PSI). **Coefficients from one may not be used
to explain behaviour of the other.** `y_logpm25max_h*` is now carried in the
panel so every headline regression result can be reported as a sensitivity
across both responses instead of being asserted insensitive.

### R7 — ERA5T

66 of 273 holdout days fall inside Open-Meteo's preliminary (ERA5T) window and
could be revised slightly when final ERA5 lands. Effect on daily means is
typically tiny. Stated as a limitation now rather than discovered in Q&A.

---

## Step 6 — the frequentist core

Specification pre-registered in `audit/PREREGISTRATION_step6.md` before any
model was fitted.

### Leakage fix applied first

Step 5's lag discovery ran over the **full record including the 2026 holdout**.
Any window taken from it was contaminated. Re-derived on the train split only
(to 2025-12-28); findings materially unchanged, but the windows now used are
the legitimately-derived ones.

**Windows adopted:** Sumatra lags **0–1**, Kalimantan lags **1–2**. These
replace the geometric windows (0–3 / 4–7 / 8–14), which were set from distance
÷ surface wind speed and were too slow. The 8–14 "smouldering reservoir"
window is dropped — no lag beyond 4 survived the bootstrap band.

### Model E — why haze happens (AQ1, AQ3)

n = 3,992, training split only, **no lagged response by design**, R² = 0.4828.

| term | coef | HAC se | p | expected sign |
|---|---|---|---|---|
| `fires_sumatra` (0–1) | **+0.0878** | 0.0082 | 2.5e-26 | ✓ |
| `fires_kalimantan` (1–2) | **+0.0332** | 0.0070 | 2.3e-06 | ✓ |
| `fires × align` Sumatra | **+0.0703** | 0.0151 | 3.2e-06 | ✓ |
| `fires × align` Kalimantan | +0.0011 | 0.0109 | 0.92 | — null |
| `align_sumatra` | −0.2196 | 0.0461 | 1.9e-06 | n/a (effect at zero fires) |
| `sg_rain` | **−0.0784** | 0.0078 | 3.2e-23 | ✓ |
| `sg_windspeed` | **−0.0951** | 0.0086 | 4.8e-28 | ✓ |
| `sg_blh` | **+0.4915** | 0.1079 | 5.4e-06 | ✗ — predicted in prereg |
| `oni` | **+0.0466** | 0.0163 | 0.0042 | ✓ |
| `doy_cos2` | −0.0789 | 0.0165 | 1.9e-06 | n/a |

**AQ2 answered, and the form is interpretable.** For Sumatra,
d(log PM2.5)/d(alignment) = −0.2196 + 0.0703 × log1p(fires), crossing zero at
**≈22 fires/day**. Kalimantan has a significant *main* effect but **no
alignment interaction** — at 717–1,210 km the smoke appears regionally mixed
and directional specificity is lost. Reported as a corridor-specific null.

### Diagnostics — all mandatory checks run

| check | result |
|---|---|
| VIF | worst **7.32** (`align_sumatra`), all < 10 — acceptable |
| Breusch–Godfrey | LM = 1,533 / 1,624 / 1,645 at lags 1 / 7 / 14, **p ≈ 0** |
| Breusch–Pagan | LM = 276, p = 1.2e-50 — heteroskedasticity present |
| residual ACF | +0.617 at lag 1, decaying to +0.180 at lag 30 |
| Cook's D | 2015 holds 9.1% of rows but **22.7%** of total influence |

**The naive-vs-HAC gap, measured.** HAC standard errors are **1.79×** the
naive ones on average. The sharpest case is the AQ2 interaction:

| | naive p | HAC p |
|---|---|---|
| `fxa_sumatra` | 1.7e-25 | **3.2e-06** |

Nineteen orders of magnitude of overstatement from assuming independence. This
is red flag 10 demonstrated on our own headline result.

### Robustness (SPEC §8, mandatory)

| variant | n | fires_sum | fires_kal | fxa_sum | fxa_kal |
|---|---|---|---|---|---|
| full training record | 3,992 | +0.0878* | +0.0332* | +0.0703* | +0.0011 |
| **excluding 2015** | 3,629 | +0.0776* | +0.0262* | **+0.0500*** | +0.0048 |
| response = MAX regional PM2.5 | 3,992 | +0.0807* | +0.0285* | +0.0578* | −0.0031 |

The AQ2 interaction attenuates ~29% without 2015 but remains significant.
`fxa_kalimantan` is null in every variant.

### Model C — will it exceed (AQ4)

Rolling origin, expanding window, one test year per fold. **Feature selection
by L1 with inner CV, refitted inside every fold.** Baselines estimated in-fold.
Holdout untouched.

**The problem that only shows up because SPEC §8 requires event counts
per fold:**

```
2014:  9 events  | training only, never tested
2015: 46 events  | training only, never tested
2016-2025: 21 events across ten folds, FOUR containing zero
```

The expanding window locks **55 of 76 events** into training. The pooled
rolling-origin AUC rests on 21 events forming only **8 independent episodes**,
one of which (Sept 2019) supplies nine.

| horizon | scheme | events | AUC | 95% CI (block bootstrap) | Brier |
|---|---|---|---|---|---|
| t+1 | rolling origin | 21 | 0.878 | **[0.575, 0.978]** | 0.00399 |
| t+1 | leave-one-season-out | 76 | 0.962 | [0.867, 0.991] | 0.00795 |
| **t+2** | **rolling origin** | 21 | **0.872** | **[0.568, 0.981]** | 0.00467 |
| t+2 | leave-one-season-out | 76 | 0.951 | [0.852, 0.984] | 0.01124 |
| t+3 | rolling origin | 21 | 0.857 | [0.574, 0.968] | 0.00490 |
| t+3 | leave-one-season-out | 76 | 0.946 | [0.828, 0.984] | 0.01100 |

**The rolling-origin interval spans 0.57 to 0.98.** On the primary scheme the
model could be barely better than chance or near-perfect. That is the honest
statement and it must not be buried under the point estimate.

**The result that does survive — paired Brier difference vs persistence**,
same blocks for both, block bootstrap:

| horizon | rolling origin | leave-one-season-out |
|---|---|---|
| t+1 | −0.00094 **[−0.00203, −0.00009]** | −0.00291 [−0.00641, −0.00044] |
| **t+2** | −0.00166 **[−0.00331, −0.00040]** | −0.00480 [−0.00942, −0.00125] |
| t+3 | −0.00178 **[−0.00318, −0.00064]** | −0.00491 [−0.00966, −0.00161]

**Excludes zero at all three horizons under both schemes.** The paired test is
far more powerful than comparing marginal AUCs because it uses identical blocks
for model and baseline. Note t+1's rolling CI nearly touches zero (−0.00009) —
the thinnest margin, exactly where persistence is strongest, as predicted.

**Feature selection is an independent vindication of AQ2.** Across folds, with
the test year never visible:

| feature | rolling (10 folds) | LOSO (12 folds) |
|---|---|---|
| `logpm25_w0_2` | 10/10 | 12/12 |
| `fires_sumatra_s6` | 10/10 | 12/12 |
| `fires_kalimantan_s6` | 10/10 | 12/12 |
| `exceed_t` | 10/10 | 11/12 |
| **`fxa_sumatra_s6`** | **8/10** | **7/12** |

The AQ2 interaction is chosen on predictive merit alone, inside folds, without
being told it is interesting.

**Calibration** is close to the diagonal in the top bin and slightly
**under-predicts** there (0.10 predicted vs 0.14 observed) — the safe direction
for an advisory. At low probabilities calibration is essentially unmeasurable:
with 76 events over ~4,000 days most bins contain 0–2 events.

---

## Step 7 — the Bayesian layer

Three models, priors declared in SPEC §7 before fitting.

### Convergence

| model | n | divergences | worst r̂ | min ESS |
|---|---|---|---|---|
| 7a logistic | 3,998 | **0** / 6,000 | 1.0016 | 3,663 |
| 7b hierarchical | 19,990 region-days | 17 / 6,000 (0.28%) | 1.0018 | 1,511 |
| 7c regime mixture | 4,193 | **0** / 6,000 | 1.0014 | 4,468 |

7b's 17 divergences (0.28%) are reported rather than ignored. They are below
the ~1% level at which posterior geometry is usually considered compromised,
and the non-centred parameterisation is already in place; a further
`target_accept` increase is the remedy if Step 8 depends on 7b's tails.

### 7a — credible vs confidence intervals

Credible intervals average **0.85×** the width of the confidence intervals —
the prior doing the regularising job it was given. Posterior probability of
direction, a statement maximum likelihood cannot make:

| term | P(β > 0) |
|---|---|
| `logpm25_w0_2` | **1.000** |
| `fires_sumatra` | **0.984** |
| `fires_kalimantan` | **0.976** |
| `fxa_sumatra` (AQ2) | 0.864 |
| `oni` | 0.284 |

**Posterior predictive checks.** Count of exceedance days: observed 76,
replicated 77.3 [60, 94], Bayesian p = 0.578 — calibrated. Longest consecutive
run: observed 16, replicated 11.6 [6, 17], p = 0.116 — reproduced, but the
model sits at the low end, mildly understating clustering. That is the honest
check and the mild failure is informative: it is why episode-aware intervals
are used throughout.

### Prior sensitivity — and a finding

| prior | `fires_sumatra` | `fxa_sumatra` | `logpm25_w0_2` |
|---|---|---|---|
| N(0, 0.5) | +0.68 [+0.12, +1.24] | +0.27 [−0.21, +0.76] | +0.86 [+0.46, +1.27] |
| **N(0, 1.0)** | +0.78 [+0.08, +1.51] | +0.43 [−0.35, +1.18] | +0.90 [+0.45, +1.38] |
| N(0, 2.5) | +0.81 [+0.05, +1.60] | +0.62 [−0.39, +1.59] | +0.91 [+0.43, +1.40] |

Fires and persistence are prior-insensitive. **The AQ2 interaction more than
doubles across a fivefold prior widening and its interval includes zero
throughout** — in the *exceedance* model it is weak and partly prior-driven.
See the cross-model summary below.

### 7b — partial pooling, and a reporting bug caught

**Bug found and fixed.** The first shrinkage table compared the hierarchical
model's *conditional* intercept (log-odds at the mean of every standardised
predictor) against the *raw marginal* log-odds of each region's rate. Two
different quantities; shrinkage came out as −6300% and +12650%. Corrected by
fitting a separate per-region logistic with the **same predictors**:

| region | events | no pooling (separate fit) | partial pooling | shrunk |
|---|---|---|---|---|
| central | 48 | −18.77 ± 5.11 | −8.97 [−10.04, −8.07] | 101% |
| east | 53 | **−29.37 ± 7.45** | −8.96 [−10.04, −8.08] | 100% |
| north | 59 | −6.89 ± 0.48 | −8.63 [−9.59, −7.59] | 81% |
| south | 63 | −14.30 ± 3.32 | −8.78 [−9.78, −7.91] | 105% |
| west | 62 | −16.55 ± 3.75 | −8.83 [−9.91, −7.98] | 103% |
| complete pooling | 285 | −9.05 | | |

**This is the concrete answer to red flag 1.** With ~50–60 events and twelve
predictors per region, separate maximum-likelihood fits run toward separation:
east lands at −29.4 ± 7.4, a probability around 1e-13 with an interval
spanning the whole scale. Those are not estimates. Partial pooling returns
stable values with intervals of about ±1 log-odds.

Between-region SD = 0.360, 95% [0.013, 1.243] — wide and consistent with
near-zero, so once predictors are accounted for the five regions behave
similarly.

**Region-varying response to Sumatran fires** (the directional hypothesis):

| region | posterior mean | 95% credible |
|---|---|---|
| **west** | **0.870** | [+0.33, +1.47] |
| south | 0.856 | [+0.31, +1.43] |
| east | 0.805 | [+0.26, +1.39] |
| central | 0.737 | [+0.19, +1.31] |
| **north** | **0.704** | [+0.12, +1.27] |

The ordering is exactly what geography predicts — west and south face Sumatra,
north is furthest. But **west − north = +0.165, 95% [−0.092, +0.800],
P(west > north) = 0.807**: leaning in the predicted direction, **not
established**. Reported as such.

### 7c — the regime mixture

| | mean | → µg/m³ | sd |
|---|---|---|---|
| local baseline regime | 2.475 | **11.9** | 0.298 |
| transboundary smoke regime | 3.223 | **25.1** | 0.512 |

Separation 0.748 log units, 95% [0.674, 0.835] — the smoke regime sits
**2.11× higher**. 9.4% of days assigned to it. The eight highest-probability
smoke days are all in 2015.

**What drives the switch** — mean P(smoke) by Sumatran fire quartile:
0.000 → 0.003 → 0.027 → **0.414**.

| mixing-weight term | mean | 95% credible | P(>0) |
|---|---|---|---|
| `fires_sumatra` | +3.365 | [+2.87, +3.96] | **1.000** |
| **`fxa_sumatra`** | **+0.295** | **[+0.06, +0.54]** | **0.996** |
| `sg_windspeed` | −0.688 | [−1.22, −0.22] | 0.002 |
| `sg_rain` | −0.134 | [−0.45, +0.20] | 0.202 |

### Cross-model summary of AQ2 — three answers, one coherent story

| model | response | AQ2 evidence |
|---|---|---|
| Model E (Step 6) | log PM2.5 | **strong** — HAC p = 3.2e-06 |
| 7a logistic | PSI > 100 | **weak** — P(β>0) = 0.864, prior-sensitive |
| 7c regime mixture | regime membership | **strong** — P(β>0) = 0.996 |

Wind alignment affects **concentration** and **regime membership**. It shows
up weakly against the PSI>100 threshold because that binarisation is coarse and
discards most of the variation the interaction acts on. This is ANALYSIS_PROTOCOL
rule 6 observed in the data rather than asserted, and AQ2 should be reported as
a finding about concentration and regime, not about exceedance probability.

---

## Pre-Step-8 review — two findings that change the headline

### Q1 — the model is much weaker at episode ONSET

91 exceedance days form 17 episodes, the longest 30 days. Predicting day 12 of
a 30-day episode is nearly free. The decision a school actually faces is the
**first** day.

Scored with continuation days removed entirely, so the model cannot win by
recognising it is already inside an episode:

| task | model AUC | persistence AUC |
|---|---|---|
| all event days vs quiet | **0.872** | 0.670 |
| **ONSET days vs quiet** | **0.677** | **0.485** |

Mean predicted probability: quiet 0.0059, **onset 0.0680**, continuation
0.3956. The model does lift onset days 11× above quiet — it is not blind to
them — but it lifts *continuation* days 67×, and that is what the headline AUC
is mostly measuring.

Note persistence scores **0.485 at onset — worse than chance**, which is
structural: "yesterday was fine so tomorrow will be" fails precisely on the
day haze arrives. The model's 0.677 is therefore a real advantage on the
hardest and most decision-relevant case, though it rests on **only 8 onset
days** and is correspondingly noisy.

**Consequence: Step 8 must report onset skill separately and headline it.**

### Q2 — my persistence baseline was a strawman

The ablation exposed it. The baseline used through Step 6 is
P(exceed t+h | exceed t) — a **two-level step function** with only two distinct
scores, so its AUC is structurally capped near 0.67. A logistic fitted on
**recent PM2.5 level alone** scores 0.883, beating the full model.

| scorer | AUC | Brier |
|---|---|---|
| full model (12 features) | 0.872 | **0.00467** |
| **strong persistence** (recent PM2.5 level) | **0.883** | 0.00517 |
| weak persistence (2-level step) | 0.670 | 0.00634 |

Paired block bootstrap against the **strong** baseline:

| comparison | difference | 95% CI | verdict |
|---|---|---|---|
| Brier | −0.00051 | **[−0.00127, −0.00003]** | model better, CI excludes 0 — **barely** |
| AUC | −0.0156 | [−0.0789, +0.0172] | **not distinguishable** |

**The honest claim, restated:**

- The fire, wind and weather data improve **calibration** over recent-PM2.5-
  alone, but the margin is thin — the interval's upper bound is −0.00003.
- They do **not** improve **ranking** at all.
- The decision layer consumes calibrated probabilities, not rankings, so Brier
  is the metric that matters — but this is a far more modest claim than
  "AUC 0.872 vs 0.670" implied, and that comparison must not be used again.
- Where the physical data clearly earns its place is **onset**, where
  persistence fails by construction.

### Q3 — threshold distribution is usable for Step 8

| threshold | flagged | caught | missed | false alarms | precision | recall |
|---|---|---|---|---|---|---|
| 0.02 | 200 | 15 | 6 | 185 | 7.5% | 71.4% |
| 0.05 | 73 | 15 | 6 | 58 | 20.5% | 71.4% |
| 0.10 | 33 | 11 | 10 | 22 | 33.3% | 52.4% |
| 0.20 | 18 | 9 | 12 | 9 | 50.0% | 42.9% |
| 0.40 | 10 | 6 | 15 | 4 | 60.0% | 28.6% |

Smooth trade-off across the range — the decision layer has something to tune.

### Q4 — project-wide multiplicity

98 hypothesis tests across five families; 4.9 false positives expected at
α = 0.05 if all were null. Bonferroni across all 98 sets the bar at 5.1e-04.

| result | p | survives Bonferroni |
|---|---|---|
| `fires_sumatra` | 2.5e-26 | yes |
| `fires_kalimantan` | 2.3e-06 | yes |
| `fxa_sumatra` (HAC) | 3.2e-06 | yes |

The marginal results — Kalimantan's interaction, the isolated high-lag CCF
hits — do not survive, and have been reported as nulls or artefacts throughout.

---

## Step 8 — the decision layer

Pre-registered in `audit/PREREGISTRATION_step8.md` before running. Holdout
untouched; everything below is rolling-origin prediction on training years.

### 8e — calibration gate (run FIRST, could have vetoed the layer)

| probability band | n | mean predicted | observed | ratio |
|---|---|---|---|---|
| [0.000, 0.005) | 2,681 | 0.0011 | 0.0015 | 1.41 |
| [0.005, 0.010) | 294 | 0.0069 | 0.0000 | 0.00 |
| [0.010, 0.050) | 313 | 0.0209 | 0.0064 | 0.31 |
| [0.050, 0.100) | 40 | 0.0682 | 0.1000 | 1.47 |
| [0.100, 0.250) | 16 | 0.1461 | 0.1250 | 0.86 |
| [0.250, 1.010) | 17 | 0.5274 | 0.5294 | 1.00 |

**Decision-relevant band [0.01, 0.25): predicted 0.0314, observed 0.0217,
ratio 0.69 — PASS** (within a factor of two). The model **over-predicts by
~45%** in the band where thresholds live, which is the safe direction for an
advisory but should be stated. Only **8 events** in that band: a thin basis for
any calibration claim.

### Arithmetic verified by hand

`onset, r=20: 3/3348 − (65/3348)×(0.0476/0.9524) = −0.000075`, matching the
function exactly.

### 8b — decision curve analysis: the central negative result

Net benefit, onset subset (8 events, prevalence 0.239%):

| threshold | r | model NB | 95% CI | persistence NB | verdict |
|---|---|---|---|---|---|
| 0.1667 | 5 | −0.00036 | **[−0.00078, −0.00006]** | −0.00030 | **worse than cancelling nothing** |
| 0.0909 | 10 | −0.00051 | **[−0.00111, −0.00007]** | −0.00024 | **worse than cancelling nothing** |
| 0.0476 | 20 | −0.00007 | [−0.00065, +0.00059] | −0.00045 | indistinguishable from zero |
| 0.0099 | 100 | +0.00008 | [−0.00078, +0.00117] | +0.00001 | indistinguishable from zero |

**At episode onset the model's net benefit is significantly NEGATIVE at
r = 5 and r = 10, and indistinguishable from zero everywhere else.** At those
cost ratios a school would do better never cancelling than following the rule.

Pooled (21 events) is positive — +0.00350, 95% [+0.00010, +0.00887] at r = 20 —
but that is carried by continuation days, which are nearly free to predict.

### 8b-2 — paired difference vs strong persistence

| subset | r | mean diff | 95% CI | verdict |
|---|---|---|---|---|
| onset | 10 | −0.00027 | [−0.00075, +0.00009] | not distinguishable |
| onset | 20 | +0.00038 | [−0.00033, +0.00122] | not distinguishable |
| onset | 50 | +0.00034 | [−0.00059, +0.00123] | not distinguishable |
| pooled | 10 | −0.00027 | [−0.00074, +0.00006] | not distinguishable |
| pooled | 20 | +0.00095 | [−0.00030, +0.00263] | not distinguishable |
| pooled | 50 | +0.00034 | [−0.00058, +0.00124] | not distinguishable |

**Six out of six: not distinguishable.** The fire, wind and weather data do not
demonstrably improve the *decision* over knowing current air quality — exactly
the outcome PREREGISTRATION_step8 §"Declared in advance" anticipated and
committed us to reporting.

### Post-hoc seasonal exploration — did NOT rescue it

Restricting to Jul–Oct (labelled exploratory, run after seeing the null):
onset net benefit gets **worse**, −0.00086 [−0.00211, +0.00022], not better.
Reported because a failed rescue attempt is evidence about the robustness of
the null.

### What a school would actually experience (onset, r sweep)

| r | cancellations/year | onsets caught/year | onsets missed/year |
|---|---|---|---|
| 10 | 3.1 | 0.11 | 0.76 |
| **20** | **7.4** | **0.33** | 0.55 |
| 50 | 21.4 | 0.33 | 0.55 |
| 100 | 41.2 | 0.44 | 0.44 |

Record: 9.2 years, 8 onsets (0.87/year). **At r = 20 that is roughly 22
cancelled days per episode onset caught.** This is the number that settles the
question, and it is not an automatable rule.

### 8c — lead-time decay

| horizon | onset NB | pooled NB | onset AUC |
|---|---|---|---|
| t+1 | −0.00027 | +0.00360 | 0.681 |
| t+2 | −0.00007 | +0.00350 | 0.677 |
| t+3 | −0.00027 | +0.00301 | 0.655 |

Onset skill is flat and near-zero across all three horizons — the model is not
losing information with lead time, it never had much at onset to begin with.

### 8d — Bayesian decision uncertainty: a real contribution

| r | threshold | days flagged by plug-in rule | genuinely undecided (0.2 < P(p>t) < 0.8) |
|---|---|---|---|
| 10 | 0.0909 | 145 | **46 (32%)** |
| 20 | 0.0476 | 205 | **80 (39%)** |
| 50 | 0.0196 | 339 | **156 (46%)** |

Between a third and a half of the days a plug-in rule "decides" are days the
posterior does not decide. The eight highest-probability days (all September–
October 2015) have P(p > threshold) = 1.000 — those are genuinely certain.
**Distinguishing the two is the practical value of the Bayesian layer here**,
and it survives even though the automated rule does not.

---

## Step 9 — the holdout, opened once

Pre-registered in `audit/PREREGISTRATION_step9.md` before opening.

### Structural integrity

| | |
|---|---|
| training | 3,998 rows, 2014-04-01 → 2025-12-28, **76 events** |
| holdout | 240 rows of 273, 2026-01-01 → 2026-09-29, **15 events** |
| lost to missing predictors | 33 days (fire outage windows) |

**Final model, fitted on training only** — selected 6 of 12 candidates,
C = 0.1931:

| feature | coefficient |
|---|---|
| `logpm25_w0_2` | +0.833 |
| `fires_sumatra_s6` | +0.641 |
| `fires_kalimantan_s6` | +0.446 |
| `doy_cos1` | +0.329 |
| `exceed_t` | +0.287 |
| **`fxa_sumatra_s6`** (AQ2) | **+0.245** |

**Leakage verified, not asserted.** The scaler's means equal the training means
exactly (max |diff| 0.00e+00) and differ from the train+holdout means
(6.73e-02). Had 2026 touched the fit, the first check would fail.

### What the holdout contains

239 days, 15 exceedance days, **2 episodes** (issue dates 2026-09-02 → 09-18
and 09-24 → 09-28), **2 onset days**. Event rate 6.28% vs training 1.77% —
**3.5× denser**.

### Discrimination

| scorer | AUC | 95% CI | Brier | log loss |
|---|---|---|---|---|
| Model C (final) | 0.961 | [0.899, 0.985] | **0.04262** | **0.12709** |
| strong persistence | 0.954 | [0.846, 0.968] | 0.04432 | 0.14131 |
| **seasonal climatology** | **0.976** | [0.937, 1.000] | 0.05268 | 0.16194 |
| weak persistence | 0.684 | [0.487, 0.658] | 0.05178 | 0.23031 |

**Seasonal climatology beats the model on AUC.** This is the most informative
line in Step 9. Every holdout event is in September, so a day-of-year baseline
discriminates almost perfectly — the AUC is measuring *"can you tell September
from February"*, not *"can you predict haze"*. The model wins on **Brier and
log loss**, i.e. on calibration, which is the metric a decision consumes. The
AUC-vs-Brier distinction, argued since Step 6, is demonstrated here on a real
holdout.

| subset | n | events | model AUC | persistence AUC |
|---|---|---|---|---|
| onset vs quiet | 226 | **2** | 0.908 | 0.866 |
| continuation vs quiet | 237 | 13 | 0.969 | 0.968 |

Onset AUC rests on **2 events** and is descriptive only, exactly as
pre-registered.

### The finding that matters: the rule has no OFF state

| r | threshold | flagged | caught | missed | false alarms | precision | recall |
|---|---|---|---|---|---|---|---|
| 5 | 0.1667 | 19 | 10 | 5 | 9 | 52.6% | 66.7% |
| 20 | 0.0476 | 46 | 15 | 0 | 31 | 32.6% | **100%** |
| 100 | 0.0099 | 57 | 15 | 0 | 42 | 26.3% | 100% |

Across the whole holdout this looks good — 100% recall at r = 20 for 31 false
alarms. **But within September the rule flags 28 of 28 days.** Minimum
predicted probability in September is 0.0668, above both thresholds.

A school following it would cancel **the entire month**, including the 13
September days that were fine. "Both onsets caught" is therefore *not skill* —
it is a rule that never turns off during haze season. Reported this way rather
than as a success.

### Calibration does NOT transfer to a bad year

| band | n | predicted | observed | ratio |
|---|---|---|---|---|
| [0.00, 0.01) | 182 | 0.0021 | 0.0000 | 0.00 |
| [0.01, 0.05) | 11 | 0.0258 | 0.0000 | 0.00 |
| [0.05, 0.15) | 25 | 0.0846 | 0.1600 | **1.89** |
| [0.15, 0.40) | 14 | 0.2435 | 0.5000 | **2.05** |
| [0.40, 1.01) | 7 | 0.5427 | 0.5714 | 1.05 |

Decision-relevant band: predicted 0.0891, observed 0.2045 — **the model
under-predicts by ~2.3×**. In training it *over*-predicted by 45%. The
direction reverses because the holdout year is 3.5× more event-dense than the
years the model calibrated on.

**Consequence:** the calibration claim in `RECOMMENDATION.md` holds for typical
years and fails in the direction that matters during a severe one. This must be
corrected in the recommendation.

### SP/NRT fire seam (red flag 8, finally tested)

| period | n | events | Brier | mean predicted p |
|---|---|---|---|---|
| Jan–Jun (SP product) | 162 | 0 | 0.00001 | 0.00185 |
| Jul–Sep (NRT product) | 77 | 15 | 0.13229 | 0.12588 |

**Every holdout event falls in the NRT half**, so the two periods cannot be
compared on event-based metrics. The SP half shows the model stays correctly
quiet (mean p = 0.0019, zero false alarms at r = 5). No seam artefact is
visible, but this is a weak test and is reported as such.

### A reporting bug caught

The first run printed a bootstrap interval for onset net benefit whose point
estimate lay *outside* it. Cause: with 2 events, **62% of 30-day block
resamples contain zero events**, so the quantiles are degenerate. Fixed — the
code now refuses to print an interval below 5 events and says so.

### All horizons

| h | AUC model | AUC strong | Brier model | Brier strong |
|---|---|---|---|---|
| t+1 | 0.983 | 0.979 | 0.02972 | 0.03084 |
| **t+2** | **0.961** | 0.954 | **0.04262** | 0.04432 |
| t+3 | 0.945 | 0.944 | 0.04543 | 0.04593 |

The model edges persistence at every horizon on both metrics, by margins far
smaller than the holdout's own uncertainty.

### Verdict

The holdout is **consistent with** the rolling-origin picture and adds little
independent information: two episodes, one month, an event rate 3.5× typical.
It confirms the model is calibrated-ish and ranks well; it confirms the Step 8
finding that the decision rule is not usable as an automated cancel trigger;
and it reveals a new limitation — calibration drift in severe years — that the
training-year analysis could not have shown.

**The rolling-origin estimate remains the headline.**
