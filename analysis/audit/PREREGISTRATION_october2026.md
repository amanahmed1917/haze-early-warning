# Pre-registration 5 — extending the record through October 2026

**Written 28 Oct 2026, BEFORE any October 2026 data is fetched or examined.**

---

## Why this exists

The frozen record ends **2026-09-30**. That date was chosen when the pipeline
was built. It is not a natural boundary: the September 2026 haze episode was
**still running** on the last day of our data.

The final episode in our table (2026-09-26 → 2026-09-30) is therefore not an
episode. It is a **right-censored fragment**. Our data shows PSI climbing
119 → 132 → 123 → 167 → 134 and then simply stopping because the file ends.

This is a real defect. Every episode-level statistic in the project — 17
episodes, 8 testable onsets, episode length, continuation behaviour — treats
that fragment as a completed event.

## What I already know, declared before fetching

**This is not a blind test, and pretending otherwise would be dishonest.**

External reporting gathered during the verification research already tells me,
in general terms, that October 2026 was *worse* than September:

- NEA haze advisories through October 2026
  (https://www.nea.gov.sg/media/news/advisories/index/haze-situation-update-14-october-2026)
- A 24-hour PSI of 229 in the central region at 3pm on 16 October 2026
  (https://news.theonlinecitizen.com/2026/10/16/singapore-haze-central-region-s-24-hour-psi-hits-229-at-3pm-on-16-october-highest-in-2026)
- A reported run of 12 consecutive unhealthy days from 5 October, described as
  the longest since 2015
- N95 mask distribution beginning 14 October 2026

So I know the *shape* of the answer: October contains many exceedance days and
a more severe peak than September. I do **not** know what our model said on
each of those days, whether it was calibrated, or whether it could rank days
within the month. Those are the questions this extension tests.

Because the outcome's broad shape is known in advance, **this extension is
declared as a confirmatory stress test, not as a second holdout.** It cannot
earn the project a clean out-of-sample claim. The pre-registered Step 9 result
through 30 September stands unchanged as the headline.

## What is frozen

Unchanged from `PREREGISTRATION_step9.md`:

- the model specification and candidate pool
- the fit: training split only, 2014-04-01 → 2025-12-28
- the standardiser: means and SDs from training only
- the baselines: strong persistence, weak persistence, seasonal climatology
- the headline horizon: t+2

**No refitting. No threshold tuning. No feature changes.** The October rows are
built by the same code path as every other row, by extending the source files
and re-running `build_panel.py`.

## Predictions, written before the data exists

Stated so that they can be wrong.

| # | Prediction | Basis |
|---|---|---|
| P1 | The r = 20 rule flags **at least 90%** of October days | Step 9 found 28/28 September days flagged; the rule has no OFF state in haze season |
| P2 | Calibration **under-predicts again**, observed/predicted ≥ 1.5 in the [0.01, 0.25) band | Step 9 found a 2.3× under-prediction on a less severe month |
| P3 | **Within-October AUC is between 0.40 and 0.65** — no useful discrimination inside the month | Within-September AUC was 0.467 |
| P4 | Pooled Jan–Oct AUC **stays above 0.90** and remains uninformative for the same reason | Events remain concentrated in two months |
| P5 | Strong persistence is **not beaten** on within-month ranking | 6/6 non-distinguishable in Step 8; 0.441 vs 0.467 within September |

## What would change my mind

- If **P3 fails upward** (within-October AUC > 0.70), the model has real
  within-episode skill that the September window was too short to show, and
  the continuation recommendation strengthens materially.
- If **P2 fails** (calibration is fine in October), the Step 9 calibration-drift
  finding was a one-month artefact and must be downgraded.
- If **P1 fails** (the rule has meaningful off-days in October), the "switch
  stuck on" criticism is wrong and must be withdrawn.

## Reporting commitment

Whatever comes back is reported, including in the report and the slides, with
the "not blind" caveat attached every time it is cited. The headline remains
the rolling-origin estimate. There is no second run.
