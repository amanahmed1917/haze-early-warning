# Pre-registration 2 — the frequentist core (Step 6)

**Written 28 Oct 2026, BEFORE any Step 6 model is fitted.**

Required by ANALYSIS_PROTOCOL rule 3 because Step 6 revises a conclusion
(§5b's Kalimantan null) on the strength of a lag search. A result obtained by
searching cannot also be the result that confirms the search.

---

## 0. Leakage fix applied first

Step 5's lag discovery ran over 2014-04-01 to 2026-09-30 — **including the
2026 holdout**. Any window chosen from it was contaminated. The discovery was
re-run on **training data only** (to 2025-12-28). Findings were materially
unchanged, which is reassuring but is not the reason the windows are used: they
are used because the training-only derivation is the legitimate one.

Prewhitened joint model, training only, HAC(14):

| term | coef | HAC se | p | kept |
|---|---|---|---|---|
| Sumatra lag 0 | 0.0388 | 0.0045 | 2.2e-17 | **yes** |
| Sumatra lag 1 | 0.0186 | 0.0044 | 2.4e-05 | **yes** |
| Sumatra lag 2 | 0.0044 | 0.0043 | 0.30 | no |
| Sumatra lag 3 | −0.0013 | 0.0040 | 0.75 | no |
| Kalimantan lag 0 | −0.0001 | 0.0039 | 0.99 | no |
| Kalimantan lag 1 | 0.0106 | 0.0042 | 0.012 | **yes** |
| Kalimantan lag 2 | 0.0109 | 0.0039 | 0.0047 | **yes** |
| Kalimantan lag 3 | 0.0005 | 0.0038 | 0.90 | no |

## 1. Lag windows, fixed here

| corridor | fire window | rationale |
|---|---|---|
| **Sumatra** | lags **0–1** | 233–484 km; responds same-day, decaying by lag 2 |
| **Kalimantan** | lags **1–2** | 717–1,210 km; nothing at lag 0, significant at 1 and 2 |

These replace the geometric windows of SPEC §6 (0–3 / 4–7 / 8–14), which were
set from distance ÷ surface wind speed and were too slow. The 8–14 day
"smouldering reservoir" window is **dropped**: no lag beyond 4 survived the
block-bootstrap band in either corridor, and the isolated hits at lags 13/14/17
are consistent with the 3.3 false positives expected from 66 tests.

**These windows are not re-tuned after seeing Step 6 results.**

---

## 2. Two models, two questions (protocol rule 6)

### Model E — explanatory. Answers AQ1 and AQ3.

```
log PM2.5(t) ~ fires_sumatra(0-1) + fires_kalimantan(1-2)
             + align_sumatra + fires_sumatra x align_sumatra
             + align_kalimantan + fires_kalimantan x align_kalimantan
             + log1p(rain_sg) + sg_windspeed + sg_blh
             + doy_sin1 + doy_cos1 + doy_sin2 + doy_cos2
             + oni
```

**No lagged response.** Including persistence would make the model explain
PM2.5 with yesterday's PM2.5 and reduce every physical coefficient to a
residual. Model E is about mechanism, not fit.

n ≈ 4,200, so the 9-predictor ceiling does **not** apply — that ceiling comes
from the 76 training *events* and binds only the classifier.

### Model P — predictive. Feeds AQ4.

```
log PM2.5(t+h) ~ [all Model E terms, as known at t] + logpm25_w0_2 + exceed_t
```
for h = 1, 2, 3, Setup A only. Setup B (target-day weather oracle) reported
separately as a clearly-labelled upper bound.

---

## 3. Expected signs, declared now

| term | expected | reasoning |
|---|---|---|
| `fires_sumatra` | **+** | more burning upwind |
| `fires_kalimantan` | **+** | same, weaker |
| `fires × align` (both) | **+** | AQ2: fires matter more when wind points here |
| `align` main effects | ambiguous | effect at *zero* fires; not the quantity of interest |
| `rain_sg` | **−** | wet scavenging |
| `sg_windspeed` | **−** | ventilation at the receptor |
| `sg_blh` | **−** *(expected)* | dilution — **but §5b already found +, likely confounded with hot dry days.** A second + is therefore NOT a surprise and must not be reported as one |
| `oni` | **+** | El Niño → drier → more burning |

A coefficient with the wrong sign is a flag even when significant.

---

## 4. Diagnostics — all mandatory, all reported

1. **VIF** on every predictor. Any VIF > 10 is reported and the term dropped
   or justified. `fires_total_*` is never used alongside corridor terms
   (measured VIF 63–85).
2. **Breusch–Godfrey** for residual serial correlation, lags 1–14.
3. **HAC(14) standard errors throughout.** Naive OLS p-values are reported
   alongside *only* to demonstrate the gap, never as inference.
4. **Residual plots**: fitted vs residual, QQ, residual ACF.
5. **Influence**: Cook's distance; the 2015 episode examined explicitly.
6. **With / without 2015** — mandatory, SPEC §8.
7. **Response sensitivity**: every headline coefficient re-reported with
   `y_logpm25max` instead of `y_logpm25` (protocol rule 6).

---

## 5. Classifier rules (Model C, Step 6b)

- Target `y_exceed100_h{h}`; `y_exceed100_eod_h{h}` (leakage-free PSI variant)
  reported alongside at h=1.
- **Max 8 predictors** (76 training events ÷ 10).
- **Feature selection happens INSIDE each CV fold.** Selecting on the full
  training record then cross-validating leaks, and the leak flatters.
- **Validation: rolling origin**, expanding window, one year per fold.
  Leave-one-season-out reported second. **Event counts reported per fold.**
- **Two baselines, every time**: persistence (`exceed_t`) and seasonal
  climatology (day-of-year exceedance rate, computed **in-fold only**).
- **Scoring**: AUC, Brier, log loss, calibration curve, decision curve. AUC
  alone is insufficient — a well-ranked but badly-calibrated model is useless
  for a threshold decision, and the threshold decision is the product.
- **The 2026 holdout is not touched in Step 6.** It is touched once, in Step 9.

---

## 6. What each outcome will mean, declared in advance

**If Model E's fire terms are significant with the expected sign** — AQ1 is
answered and the physical chain is evidenced.

**If the interaction terms survive** — AQ2 is supported, now at the correct
lags, and the §5b null is properly overturned rather than merely contradicted.

**If Model C beats persistence on Brier and calibration but not AUC** — that is
still a success: calibration is what a decision rule consumes.

**If Model C does not beat persistence at h=1** — we report that plainly and
make t+2 the headline, as SPEC §2 already anticipates. Singapore air quality is
strongly autocorrelated (persistence gets 72.4% precision at h=1); failing to
beat it at one day is a real possibility and not a project failure.

**If `sg_blh` is positive again** — we do not reinterpret it as dilution. It is
reported as a confounded predictor, usable in Setup A, inadmissible as an
explanatory claim.
