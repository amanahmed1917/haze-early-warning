# Pre-registration 3 — the decision layer (Step 8)

**Written 28 Oct 2026, BEFORE any decision analysis is run.**

Step 8 converts probabilities into a recommendation. That is the point at which
an over-stated result stops being a bad number and becomes bad advice, so the
constraints are fixed here first.

---

## What the review already forces on this step

Three findings from `audit/pre_step8_review.py` bind Step 8:

**1. Onset is the headline (Rule 7 corollary).** 91 exceedance days form 17
episodes, the longest 30 days. Pooled metrics are dominated by continuation
days, which are nearly free to predict. Mean predicted probability: quiet
0.0059, **onset 0.0680**, continuation 0.3956. Every decision metric is
reported **three ways — onset, continuation, pooled — and the onset number is
the headline.**

**2. The baseline is strong persistence, not the step function.** A logistic on
recent PM2.5 level alone scores AUC 0.883. All decision curves compare against
*that*, never against the two-level `P(exceed | exceeded today)`.

**3. The model's edge is calibration, not ranking.** Against strong
persistence: Brier −0.00051, 95% [−0.00127, −0.00003]; AUC not distinguishable.
A decision rule consumes calibrated probabilities, so this is the right kind of
edge — but it is thin, and the decision curves must show that rather than
assert a win.

---

## The decision problem, stated

Each evening a school chooses: **cancel** tomorrow's outdoor activity, or
**proceed**. Tomorrow either exceeds PSI 100 or it does not.

| | exceeds | does not exceed |
|---|---|---|
| **cancel** | 0 (correct) | `C_act` — a cancelled sports day |
| **proceed** | `C_fail` — children exposed | 0 (correct) |

Expected loss of cancelling = (1 − p)·`C_act`;
of proceeding = p·`C_fail`. Cancel when the first is smaller:

```
p  >  C_act / (C_act + C_fail)  =  1 / (1 + r),     r = C_fail / C_act
```

**The threshold is a property of the costs, not of the model.** The model
supplies p; the stakeholder supplies r. We report the whole curve.

### Cost ratios are hypothetical and presented as a curve

We do not have the standing to price a child's exposure, and a project that
asserts one number invites exactly the objection it deserves. `r` is swept
across 2–200 and every result is reported as a function of it. **No single
r is adopted anywhere in the report.**

---

## What gets computed

**8a — threshold curve.** p\* = 1/(1+r) against r, with the operating point
(days flagged, caught, missed, false alarms) at each.

**8b — decision curve analysis.** Net benefit
`NB = TP/n − (FP/n)·(p_t/(1−p_t))` against threshold probability, for: the
model, strong persistence, cancel-always, cancel-never. Separately for onset
and continuation. Block-bootstrap intervals throughout — with 21 test events
(8 at onset), point estimates alone would be misleading.

**8c — lead-time decay.** Net benefit at h = 1, 2, 3, to answer "how far ahead
is this usable?"

**8d — Bayesian decision uncertainty.** The plug-in rule compares a point
probability to a threshold. The posterior gives a *distribution* for each day,
so we report **P(p > p\*)** — the probability that the recommendation itself is
correct. A day at posterior mean 0.15 against a threshold of 0.167 is a
genuinely undecided day, and the plug-in rule hides that.

**8e — calibration in the threshold region.** For rare events the thresholds
sit at low probability, which is exactly where calibration is least well
measured. If the model is miscalibrated there, the rule is wrong *even if*
Brier looks fine overall. This check can veto the whole layer and is run
before any rule is recommended.

---

## Declared in advance

- **The 2026 holdout is NOT touched.** Step 8 uses rolling-origin predictions
  from training years only. The holdout is opened once, in Step 9.
- **Expected signs/shapes:** net benefit must fall as the threshold rises;
  cancel-always must go negative almost immediately at 0.6% prevalence; onset
  net benefit must be lower than continuation.
- **If the model's decision curve does not separate from strong persistence**,
  we report that the physical data does not improve the *decision* even though
  it improves calibration — and the recommendation becomes the persistence rule
  with the model as a documented non-improvement.
- **If calibration in the threshold region fails (8e)**, no decision rule is
  recommended at all; we report the failure and stop. A miscalibrated rule
  applied to children's exposure is worse than no rule.
