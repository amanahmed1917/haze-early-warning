# Pre-registration — how wind is allowed to enter the model

**Written 27 Oct 2026, BEFORE running the tests below.**

## Why this document exists

The first wind test failed. The obvious next move is to try another
construction, and if that fails another, until something clears p < 0.05. With
twenty variants, one will — by definition. That is the discrepancy trap: the
analysis would be unfalsifiable, the result unreproducible, and the failure
invisible in the write-up because only the winner gets reported.

So the set of wind hypotheses is fixed **here, now, in advance**, together with
the lag structure, the controls, the inference method and the multiplicity
correction. Everything on this list gets run once and reported — including, and
especially, the ones that fail.

Anything not on this list is exploratory, must be labelled exploratory, and
cannot be used to support a claim in the report.

---

## What the first test got wrong

Two distinct errors, both identifiable a priori:

**1. Conflating transport with ventilation.** The index multiplied by wind
speed. But wind speed has *opposite* signs at the two ends of the journey:
faster wind at the source delivers more smoke per day, faster wind at the
receptor ventilates it away. Multiplying them into one number asks a single
coefficient to carry two opposing effects.

**2. Weighting by fires burning rather than smoke delivered.** The aggregated
alignment scalar weighted each corridor by its fire count. Measured:

| corridor | share of fire weight | distance to Singapore |
|---|---|---|
| riau | 14.2% | 233 km |
| s_sumatra | 27.3% | 484 km |
| w_kalimantan | 18.4% | 717 km |
| cs_kalimantan | 40.1% | 1,210 km |

Kalimantan carries **58.5%** of the weight at 3–5× the distance. The scalar
therefore mostly reports the geometry of the corridor that delivers least.

*A hypothesis I had and which the data rejected:* I expected the two corridors'
alignments to be strongly negatively correlated, so that averaging them would
cancel out the variation. It is **+0.229**, and the aggregate retains 95% of
Sumatra's alignment variation. Averaging did not destroy the variance. Recorded
here because a wrong diagnosis that goes unrecorded becomes folklore.

---

## The physical decomposition

Smoke reaching a Singapore schoolyard requires four separable things. The first
design collapsed them into one term, which is why it could not work.

| Stage | What it is | Variables |
|---|---|---|
| **Emission** | fires burning at source | `log1p(fire count)` per corridor, lagged |
| **Transport** | wind carrying smoke along the source→SG path | alignment at source, over the transit window |
| **Scavenging** | rain removing particles en route and locally | rainfall at source and at Singapore |
| **Ventilation** | dispersal at the receptor | SG wind speed, boundary-layer height |

Transport and ventilation have **opposite expected signs** for wind speed.
They are separate terms from here on.

---

## Transit lags, fixed in advance

Mean 100 m wind over the record is ≈3 m/s ≈ 260 km/day. Hence:

| corridor | distance | implied transit | **alignment window** | **fire window** |
|---|---|---|---|---|
| Sumatra (riau + s_sumatra) | 233–484 km | 0.9–1.9 d | lags **1–2** | lags **0–3** |
| Kalimantan (w + cs) | 717–1,210 km | 2.8–4.7 d | lags **3–5** | lags **3–7** |

These come from geometry and observed wind speed, not from scanning lags for
the best correlation. They are not re-tuned after seeing results.

---

## The four hypothesis families

Each is tested **once**, inside one model, with season and rainfall controls
already present, and HAC(14) standard errors throughout.

**W1 — Receptor ventilation.** Singapore wind speed and boundary-layer height.
*H:* calmer air and a shallower mixing layer → higher PM2.5, irrespective of
source. **Never previously tested.** Expected signs: both negative.

**W2 — Receptor wind direction.** Singapore wind as `sin`/`cos`.
*H:* wind from the S/SW is associated with higher PM2.5.

**W3 — Source alignment, per corridor, main effect.** `align_sumatra`
(lags 1–2) and `align_kalimantan` (lags 3–5), entered **separately** — never
averaged. *H:* alignment toward Singapore → higher PM2.5.

**W4 — Fires × alignment interaction, per corridor.** This is Analytical
Question 2 in its proper form. *H:* fire activity matters **more** when that
corridor's wind points at us. Expected sign: positive.

---

## Inference rules, fixed in advance

- **Controls always present:** `log1p(fires)` per corridor at its own lag
  window, `log1p(rain)` at Singapore, two day-of-year harmonics. No wind claim
  is made without them.
- **Standard errors:** Newey–West HAC, maxlag 14. Never naive OLS p-values.
  The first test showed why: naive F gave p = 7e-07 for terms whose HAC
  p-values were 0.95 and 0.14.
- **Multiplicity:** Holm–Bonferroni across the **four families** (not across
  individual coefficients — the families are the hypotheses).
- **Reporting:** all four families reported with effect size, HAC standard
  error, raw p and Holm-adjusted p, whatever the outcome.
- **Confirmation:** any family that survives must also hold up in the
  distributed-lag model (Step 5) and in the Bayesian treatment, or the
  disagreement is itself reported.

---

## Declared in advance: what each outcome means

**If W1 survives** — wind matters through *dispersal at the receptor*, not
transport. That is a real, reportable mechanism, and it is operationally
useful: SG wind and mixing height are forecastable a day ahead.

**If W3/W4 survive** — AQ2 is supported and the transport story stands.

**If nothing survives** — we report a negative result for AQ2, with the
limitations stated below. We do **not** go looking for a fifth construction.

A null result here is not a broken project. It would say: *with ERA5 point
winds, four corridor boxes, and daily aggregation, we could not detect a
transport-direction effect once season and fire activity are controlled.* That
is a finding about our instruments as much as about the atmosphere, and the
honest statement of it is worth more than a significant coefficient obtained by
trying until something worked.

**Stated limitations on any null**, declared now so they cannot be read as
excuses invented afterwards:
- ERA5 point wind at a box centroid is not the wind along the actual plume
  path; we are explicitly not doing back-trajectory modelling.
- Daily aggregation discards within-day wind reversals.
- Four rectangular corridors are a coarse approximation to the peat belt.
- Fires and favourable wind share a seasonal cycle, so the season control
  removes some genuine signal along with the confound. This biases us
  **toward** a null, and that is the conservative direction.
