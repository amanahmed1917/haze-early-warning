"""
Step 8 — the decision layer.

Specification: audit/PREREGISTRATION_step8.md, written before this ran.

This is where a probability becomes advice. An overstated number here stops
being a bad statistic and becomes a bad recommendation about children's
exposure, so the order of operations matters:

    8e calibration gate   -> runs FIRST and can veto everything below
    8a threshold curve    -> what cost ratio implies what threshold
    8b decision curves    -> is the model better than doing the naive thing?
    8c lead-time decay    -> how far ahead is this usable?
    8d Bayesian decision  -> how sure are we that the recommendation is right?
    8f the advisory rule  -> only if 8e and 8b permit one

THE THRESHOLD IS NOT OURS TO CHOOSE
-----------------------------------
    cancel when   p > 1 / (1 + r),      r = C_fail / C_act

The model supplies p. The stakeholder supplies r. We publish the curve and
decline to pick a point on it, because pricing a child's exposure is not a
statistician's job and a project that asserts one number invites exactly the
objection it deserves.

HOLDOUT: untouched. Everything here is rolling-origin prediction on training
years. 2026 is opened once, in Step 9.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "audit"))
import config as C
from step6b_classifier import CANDIDATES
from pre_step8_review import rolling_predictions

FIG = ROOT / "figures"
OUT = ROOT / "data" / "decision"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)

PERSIST_FEATURES = ["logpm25_w0_2", "exceed_t"]   # the STRONG baseline
COST_RATIOS = [2, 3, 5, 10, 20, 50, 100, 200]
BLOCK = 30
RNG = np.random.default_rng(630)


# ---------------------------------------------------------------------------
def build(h=2):
    """Rolling-origin predictions for model and strong persistence, with
    onset/continuation labels attached."""
    m = rolling_predictions(h, features=CANDIDATES)
    p = rolling_predictions(h, features=PERSIST_FEATURES)
    assert (m.index == p.index).all()
    assert (m.y.values == p.y.values).all()
    d = pd.DataFrame({"y": m.y, "p_model": m.p, "p_persist": p.p},
                     index=m.index)
    ev = d.index[d.y == 1]
    grp = (pd.Series(ev).diff().dt.days > C.EPISODE_GAP_DAYS + 1).cumsum()
    onset = set(pd.Series(ev).groupby(grp).min())
    d["onset"] = [(i in onset) for i in d.index]
    d["continuation"] = (d.y == 1) & ~d.onset
    return d


def subset(d, kind):
    """onset  -> onset events vs quiet days, continuations REMOVED
       cont   -> continuation events vs quiet days, onsets removed
       pooled -> everything"""
    if kind == "onset":
        s = d[~d.continuation].copy(); s["t"] = s.onset.astype(int)
    elif kind == "continuation":
        s = d[~d.onset].copy(); s["t"] = s.continuation.astype(int)
    else:
        s = d.copy(); s["t"] = s.y.astype(int)
    return s


# ---------------------------------------------------------------------------
def net_benefit(y, p, p_t):
    """NB = TP/n - (FP/n) * (p_t / (1 - p_t)).

    Net benefit is in units of 'true positives per patient-equivalent' — here,
    correctly-cancelled days per day — after charging false positives at the
    exchange rate the threshold implies. It is the standard way to compare
    decision rules without pretending to know absolute costs.
    """
    n = len(y)
    f = p >= p_t
    tp = int((f & (y == 1)).sum())
    fp = int((f & (y == 0)).sum())
    return tp / n - (fp / n) * (p_t / (1 - p_t))


def nb_ci(y, p, p_t, n_boot=1500):
    n = len(y); nb_blocks = int(np.ceil(n / BLOCK)); vals = []
    for _ in range(n_boot):
        st = RNG.integers(0, max(n - BLOCK, 1), size=nb_blocks)
        ix = np.concatenate([np.arange(s, s + BLOCK) for s in st])[:n]
        vals.append(net_benefit(y[ix], p[ix], p_t))
    v = np.array(vals)
    return np.quantile(v, 0.025), np.quantile(v, 0.975)


# ---------------------------------------------------------------------------
def step8e_calibration_gate(d):
    """Runs FIRST. Can veto the whole layer.

    Decision thresholds for a rare event sit at LOW probability, which is
    exactly where calibration is least well measured. Brier being fine overall
    says little about whether p = 0.05 means 5%. If it does not, the threshold
    rule is wrong even though the model ranks well.
    """
    print("=" * 78)
    print("8e. CALIBRATION GATE — checked BEFORE any rule is recommended")
    print("=" * 78)
    y = d.y.to_numpy(); p = d.p_model.to_numpy()
    print(f"  Thresholds implied by plausible cost ratios land here:")
    for r in (5, 20, 100):
        print(f"    r = {r:>3}  ->  threshold {1/(1+r):.4f}")
    print(f"\n  Observed frequency within bands around those thresholds:")
    print(f"  {'probability band':<22}{'n':>7}{'mean predicted':>16}"
          f"{'observed':>11}{'ratio':>9}")
    bands = [(0.0, 0.005), (0.005, 0.01), (0.01, 0.05),
             (0.05, 0.10), (0.10, 0.25), (0.25, 1.01)]
    rows = []
    for lo, hi in bands:
        m = (p >= lo) & (p < hi)
        if m.sum() < 5:
            continue
        pred, obs = p[m].mean(), y[m].mean()
        ratio = obs / pred if pred > 0 else np.nan
        rows.append((lo, hi, int(m.sum()), pred, obs, ratio))
        print(f"  [{lo:.3f}, {hi:.3f}){'':<6}{int(m.sum()):>7}{pred:>16.4f}"
              f"{obs:>11.4f}{ratio:>9.2f}")

    # The decision-relevant question: in the band where thresholds live
    # (0.01-0.25), is predicted within a factor of ~2 of observed?
    band = (p >= 0.01) & (p < 0.25)
    pred, obs = p[band].mean(), y[band].mean()
    ratio = obs / pred if pred > 0 else np.nan
    print(f"\n  DECISION-RELEVANT BAND [0.01, 0.25): n = {int(band.sum())}, "
          f"predicted {pred:.4f}, observed {obs:.4f}, ratio {ratio:.2f}")
    ok = 0.5 <= ratio <= 2.0
    print(f"  [{'PASS' if ok else 'FAIL'}] calibration in the threshold region "
          f"is within a factor of 2")
    if not ok:
        print(f"  -> GATE FAILS. No decision rule may be recommended. A")
        print(f"     miscalibrated rule applied to children's exposure is")
        print(f"     worse than no rule.")
    else:
        print(f"  -> gate passes; the layer may proceed, with the caveat that")
        print(f"     n = {int(band.sum())} and {int(y[band].sum())} events in")
        print(f"     this band is a thin basis for any calibration claim.")
    return ok


def step8a_threshold_curve(d):
    print("\n" + "=" * 78)
    print("8a. THRESHOLD CURVE — the cost ratio decides, not us")
    print("=" * 78)
    print("  cancel when  p > 1/(1+r),  r = cost(failure to cancel) / cost(cancelling)")
    print("  r is HYPOTHETICAL throughout. We publish the curve; a school")
    print("  picks its own point on it.\n")
    for kind in ("onset", "pooled"):
        s = subset(d, kind)
        y = s.t.to_numpy(); p = s.p_model.to_numpy()
        print(f"  --- {kind.upper()} ({int(y.sum())} events in "
              f"{len(y):,} days) ---")
        print(f"  {'r':>5}{'threshold':>11}{'flagged':>9}{'caught':>8}"
              f"{'missed':>8}{'false alarms':>14}{'precision':>11}"
              f"{'recall':>9}")
        for r in COST_RATIOS:
            t = 1 / (1 + r)
            f = p >= t
            tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum())
            fn = int((~f & (y == 1)).sum())
            print(f"  {r:>5}{t:>11.4f}{int(f.sum()):>9}{tp:>8}{fn:>8}"
                  f"{fp:>14}{tp/max(tp+fp,1):>11.1%}{tp/max(tp+fn,1):>9.1%}")
        print()


def step8b_decision_curves(d):
    print("=" * 78)
    print("8b. DECISION CURVE ANALYSIS — is the model worth using?")
    print("=" * 78)
    print("  Net benefit = TP/n - (FP/n) x (p_t / (1 - p_t)), in units of")
    print("  correctly-cancelled days per day, charging false alarms at the")
    print("  exchange rate the threshold implies. Compared against the STRONG")
    print("  persistence baseline (recent PM2.5 level), never the step")
    print("  function (ANALYSIS_PROTOCOL rule 7).\n")
    results = {}
    for kind in ("onset", "continuation", "pooled"):
        s = subset(d, kind)
        y = s.t.to_numpy()
        pm_, pp_ = s.p_model.to_numpy(), s.p_persist.to_numpy()
        prev = y.mean()
        print(f"  --- {kind.upper()}  (prevalence {prev:.3%}, "
              f"{int(y.sum())} events) ---")
        print(f"  {'threshold':>10}{'model NB':>26}{'persistence NB':>18}"
              f"{'cancel-all':>13}  verdict")
        rows = []
        for r in (5, 10, 20, 50, 100):
            t = 1 / (1 + r)
            nb_m = net_benefit(y, pm_, t)
            nb_p = net_benefit(y, pp_, t)
            nb_all = prev - (1 - prev) * (t / (1 - t))
            lo, hi = nb_ci(y, pm_, t)
            better = "model ahead" if nb_m > nb_p else (
                "persistence ahead" if nb_p > nb_m else "tied")
            if hi < 0:
                better = "WORSE THAN DOING NOTHING"
            print(f"  {t:>10.4f}{f'{nb_m:+.5f} [{lo:+.5f},{hi:+.5f}]':>26}"
                  f"{nb_p:>18.5f}{nb_all:>13.5f}  {better}")
            rows.append(dict(kind=kind, r=r, threshold=t, nb_model=nb_m,
                             nb_persist=nb_p, nb_all=nb_all,
                             nb_lo=lo, nb_hi=hi))
        results[kind] = pd.DataFrame(rows)
        print()
    allr = pd.concat(results.values(), ignore_index=True)
    allr.to_csv(OUT / "decision_curves.csv", index=False)
    return results


def step8b2_paired(d):
    """Does the model's decision beat persistence's, on the same blocks?"""
    print("=" * 78)
    print("8b-2. PAIRED NET-BENEFIT DIFFERENCE (model - persistence)")
    print("=" * 78)
    print("  Comparing two marginal curves is weak. The paired difference on")
    print("  identical blocks is the test that answers 'should we use this?'\n")
    print(f"  {'subset':<14}{'r':>5}{'threshold':>11}{'mean diff':>12}"
          f"{'95% CI':>26}  verdict")
    for kind in ("onset", "pooled"):
        s = subset(d, kind)
        y = s.t.to_numpy()
        pm_, pp_ = s.p_model.to_numpy(), s.p_persist.to_numpy()
        n = len(y); nbk = int(np.ceil(n / BLOCK))
        for r in (10, 20, 50):
            t = 1 / (1 + r)
            diffs = []
            for _ in range(2000):
                st = RNG.integers(0, max(n - BLOCK, 1), size=nbk)
                ix = np.concatenate([np.arange(q, q + BLOCK)
                                     for q in st])[:n]
                diffs.append(net_benefit(y[ix], pm_[ix], t)
                             - net_benefit(y[ix], pp_[ix], t))
            dd = np.array(diffs)
            lo, hi = np.quantile(dd, [0.025, 0.975])
            v = ("model better" if lo > 0 else
                 "persistence better" if hi < 0 else "not distinguishable")
            print(f"  {kind:<14}{r:>5}{t:>11.4f}{dd.mean():>+12.5f}"
                  f"{f'[{lo:+.5f}, {hi:+.5f}]':>26}  {v}")
        print()


def step8c_leadtime(d2, d1, d3):
    print("=" * 78)
    print("8c. LEAD-TIME DECAY — how far ahead is this usable?")
    print("=" * 78)
    print(f"  Net benefit at r = 20 (threshold {1/21:.4f}), by horizon\n")
    print(f"  {'horizon':<10}{'subset':<14}{'model NB':>12}"
          f"{'persistence NB':>17}{'AUC':>8}")
    t = 1 / 21
    for h, dd in [(1, d1), (2, d2), (3, d3)]:
        for kind in ("onset", "pooled"):
            s = subset(dd, kind)
            y = s.t.to_numpy()
            pm_, pp_ = s.p_model.to_numpy(), s.p_persist.to_numpy()
            auc = (roc_auc_score(y, pm_)
                   if y.sum() and (1 - y).sum() else np.nan)
            print(f"  t+{h:<8}{kind:<14}{net_benefit(y, pm_, t):>12.5f}"
                  f"{net_benefit(y, pp_, t):>17.5f}{auc:>8.3f}")
        print()


def step8d_bayesian(d):
    """Posterior uncertainty in the DECISION, not just the probability."""
    print("=" * 78)
    print("8d. BAYESIAN DECISION UNCERTAINTY")
    print("=" * 78)
    print("  The plug-in rule compares a point probability to a threshold and")
    print("  reports a decision as if it were certain. The posterior gives a")
    print("  DISTRIBUTION per day, so we can report P(p > threshold) — the")
    print("  probability the recommendation itself is right.\n")
    try:
        import arviz as az
        import step7_bayes as B
        idata = az.from_netcdf(str(ROOT / "data" / "bayes" / "idata_7a.nc"))
        X, y, idx = B.load_national()
        Z, _, _ = B.standardise(X)
        a = idata.posterior["alpha"].stack(d=("chain", "draw")).values
        b = idata.posterior["beta"].stack(d=("chain", "draw")).values
        # thin for tractability
        sel = np.linspace(0, a.shape[0] - 1, 600).astype(int)
        eta = a[sel][None, :] + Z @ b[:, sel]
        p_post = 1 / (1 + np.exp(-eta))            # days x draws
        p_mean = p_post.mean(axis=1)
        print(f"  posterior predictive probabilities for {len(p_mean):,} "
              f"training days, {len(sel)} draws each\n")
        for r in (10, 20, 50):
            t = 1 / (1 + r)
            p_above = (p_post > t).mean(axis=1)
            flagged = p_mean > t
            undecided = (p_above > 0.2) & (p_above < 0.8)
            print(f"  r = {r:>3} (threshold {t:.4f}): "
                  f"{int(flagged.sum()):>4} days flagged by the plug-in rule, "
                  f"{int(undecided.sum()):>4} genuinely undecided "
                  f"(0.2 < P(p>t) < 0.8)")
        t = 1 / 21
        p_above = (p_post > t).mean(axis=1)
        order = np.argsort(-p_mean)[:8]
        print(f"\n  The eight highest-probability days at r = 20:")
        print(f"  {'date':<13}{'posterior mean p':>18}{'95% credible':>22}"
              f"{'P(p > thr)':>12}")
        for i in order:
            lo, hi = np.percentile(p_post[i], [2.5, 97.5])
            print(f"  {str(idx[i].date()):<13}{p_mean[i]:>18.4f}"
                  f"{f'[{lo:.4f}, {hi:.4f}]':>22}{p_above[i]:>12.3f}")
        print(f"\n  A day whose P(p > threshold) sits near 0.5 is a day the")
        print(f"  plug-in rule calls confidently and the posterior does not.")
        print(f"  Reporting that is the practical value of the Bayesian layer")
        print(f"  in a decision context.")
    except Exception as e:
        print(f"  [skipped: {type(e).__name__}: {e}]")


def main():
    print("STEP 8 — DECISION LAYER")
    print(f"Spec: audit/PREREGISTRATION_step8.md | holdout untouched\n")
    d2 = build(2)
    gate = step8e_calibration_gate(d2)
    step8a_threshold_curve(d2)
    step8b_decision_curves(d2)
    step8b2_paired(d2)
    d1, d3 = build(1), build(3)
    step8c_leadtime(d2, d1, d3)
    step8d_bayesian(d2)
    d2.to_parquet(OUT / "predictions_h2.parquet")
    print("=" * 78)
    print(f"STEP 8 COMPLETE — calibration gate "
          f"{'PASSED' if gate else 'FAILED'}")
    print("=" * 78)


if __name__ == "__main__":
    main()
