# Pre-registration 4 — the holdout (Step 9)

**Written 28 Oct 2026, BEFORE the 2026 holdout is opened.**

This is the one irreversible action in the project. After this, 2026 is spent:
any number computed from it a second time, after seeing the first, is no longer
out-of-sample. So everything that will be computed is fixed here, in advance,
including what we will say if it goes badly.

---

## What is frozen

**The model.** Specification fixed since `PREREGISTRATION_step6.md`:

- candidate pool: the 12 features in `step6b_classifier.CANDIDATES`
- selection: L1 logistic, penalty chosen by inner CV, **fitted on the full
  training split only** (2014-04-01 to 2025-12-28)
- standardisation: means and SDs computed on training only, applied to 2026
- horizons: t+1, t+2, t+3; **t+2 is the headline** (SPEC §2)

**The baselines**, all with parameters estimated on training only:
1. **strong persistence** — logistic on recent PM2.5 level (`logpm25_w0_2`,
   `exceed_t`). This is the fair baseline (ANALYSIS_PROTOCOL rule 7).
2. **weak persistence** — P(exceed | exceeded today), reported only to show
   the gap it created.
3. **seasonal climatology** — smoothed day-of-year exceedance rate.

**No refitting, no threshold tuning, no feature changes after opening.**

---

## What will be computed, in this order

1. **Structural integrity** — holdout rows available, no NaN-driven losses, no
   training data leaking into the standardisation or the fit.
2. **Discrimination** — AUC with block-bootstrap CI, pooled / onset /
   continuation.
3. **Calibration** — predicted vs observed in bands, and specifically in the
   decision-relevant band [0.01, 0.25).
4. **Net benefit** — decision curves against strong persistence, at r = 5, 10,
   20, 50, 100.
5. **The SP/NRT seam** — performance before and after 2026-07-01, where the
   fire product changes. Red flag 8's residual risk, tested at last.
6. **Day-by-day narrative** of the September 2026 episode: what the model said
   each evening, and what happened.

---

## What this holdout CANNOT tell us — stated before seeing it

The 2026 holdout is **273 days containing 15 exceedance days in 2 episodes**
(2026-09-04 → 09-20 and 2026-09-26 → 09-30).

- **It contains 2 onset days.** Onset is the decision that matters and the
  thing Step 8 found the model cannot do. Two events cannot confirm or refute
  that. Any onset number from this holdout is descriptive, not evidence.
- **It is effectively 2 observations, not 15.** The days within an episode are
  not independent.
- **It is 3.1× more event-dense than training** (5.5% vs 1.8%). Scores will
  not be comparable to the cross-validated estimates and must not be
  presented as if they were.
- **Part of its fire data comes from the NRT product**, which lacks the `type`
  column (handled by a validated static mask, precision 90.3%, recall 57.6%).

A good holdout score here is weak evidence. A bad one is also weak evidence.
**The honest headline remains the rolling-origin estimate**; 2026 is a
sanity check on a single weather system.

---

## Declared in advance: what each outcome means

**If pooled AUC is high (> 0.9).** Expected, and largely uninformative: 13 of
the 15 events are continuation days inside a running episode, which Step 8
already showed are nearly free to predict. We will say so rather than
celebrate.

**If pooled AUC is poor (< 0.7).** That would contradict both validation
schemes and would point at the SP/NRT seam or at 2026 being genuinely unlike
the training years. We would investigate the seam first, and report the
discrepancy either way.

**If the two onset days are caught.** Encouraging, worth one sentence, and
**not** evidence against Step 8's finding — n = 2.

**If the two onset days are missed.** Consistent with Step 8, and also not
strong evidence — n = 2.

**If performance differs sharply either side of 2026-07-01.** That implicates
the fire-product seam rather than the model, and would be reported as a data
limitation with the magnitude quantified.

**In every case** the rolling-origin estimate stays the headline, and the
holdout is reported with its interval and its single-episode caveat attached.

---

## Commitment

This file is written before `src/step9_holdout.py` is run. The numbers it
produces will be reported whatever they are, including in the report and the
slides. There is no second run.
