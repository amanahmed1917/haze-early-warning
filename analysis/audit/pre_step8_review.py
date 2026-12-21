"""
Pre-Step-8 foundation review.

Four questions nothing so far has asked. The first two could change the
headline, so they are asked before the decision layer is built on top of it.

  Q1  EPISODE ONSET. 91 exceedance days form 17 episodes, and the longest is
      30 days. Predicting day 12 of a 30-day episode is nearly free — yesterday
      was bad, today is bad, tomorrow will be bad. The decision that actually
      matters to a school is the FIRST day. Does the model work there?

  Q2  ABLATION. `logpm25_w0_2` is selected in 10/10 folds. If persistence is
      doing all the work, the fire and wind terms are decoration and the
      project's whole premise is cosmetic. Remove them one group at a time.

  Q3  PROBABILITY DISTRIBUTION. Step 8 needs to place a threshold on the
      predicted probability. If the predictions pile up at 0 with a thin tail,
      a threshold rule will be brittle. Look before building.

  Q4  PROJECT-WIDE MULTIPLICITY. How many hypothesis tests has this project
      actually run, and what does that do to our nominal p-values?
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C
from step6b_classifier import (load, fit_model_in_fold, persistence_baseline,
                               climatology_baseline, CANDIDATES)

P = ROOT / "data" / "processed"
pd.set_option("display.width", 220)
ISSUES = []


def flag(level, title, detail):
    ISSUES.append((level, title, detail))
    print(f"\n  >>> {level}: {title}\n      {detail}")


def rolling_predictions(h=2, features=None):
    """Re-run rolling origin, optionally with a restricted feature set."""
    X, y, idx = load(h)
    if features is not None:
        X = X[features]
    rows = []
    for test_year in [yy for yy in sorted(set(idx.year)) if yy >= 2016]:
        tr, te = idx.year < test_year, idx.year == test_year
        if te.sum() == 0 or y[tr].sum() < 10:
            continue
        p_m, _ = fit_model_in_fold(X[tr], y[tr], X[te])
        p_p = persistence_baseline(
            X[tr] if "exceed_t" in X.columns else load(h)[0][tr],
            y[tr],
            X[te] if "exceed_t" in X.columns else load(h)[0][te])
        rows.append(pd.DataFrame({"date": idx[te], "y": y[te].to_numpy(),
                                  "p": p_m, "pp": p_p}))
    return pd.concat(rows, ignore_index=True).set_index("date")


def q1_onset(h=2):
    print("=" * 78)
    print("Q1. DOES THE MODEL WORK ON EPISODE ONSET, OR ONLY MID-EPISODE?")
    print("=" * 78)
    R = rolling_predictions(h)
    ev = R.index[R.y == 1]
    if len(ev) == 0:
        print("  no events in test folds"); return
    grp = (pd.Series(ev).diff().dt.days > C.EPISODE_GAP_DAYS + 1).cumsum()
    onset = set(pd.Series(ev).groupby(grp).min())
    R["is_event"] = R.y == 1
    R["is_onset"] = [d in onset for d in R.index]
    R["is_cont"] = R.is_event & ~R.is_onset

    print(f"  test events {int(R.y.sum())} in {len(onset)} episodes:")
    print(f"    onset days (first of an episode) : {int(R.is_onset.sum())}")
    print(f"    continuation days                : {int(R.is_cont.sum())}")

    # Scored on onset-vs-quiet only: continuation days removed entirely, so
    # the model cannot score by recognising it is already inside an episode.
    sub = R[~R.is_cont]
    auc_on = roc_auc_score(sub.is_onset.astype(int), sub.p)
    auc_on_p = roc_auc_score(sub.is_onset.astype(int), sub.pp)
    auc_all = roc_auc_score(R.y, R.p)
    auc_all_p = roc_auc_score(R.y, R.pp)
    print(f"\n  {'task':<42}{'model AUC':>11}{'persistence':>13}")
    print(f"  {'all event days vs quiet':<42}{auc_all:>11.3f}{auc_all_p:>13.3f}")
    print(f"  {'ONSET days vs quiet (continuations removed)':<42}"
          f"{auc_on:>11.3f}{auc_on_p:>13.3f}")

    print(f"\n  mean predicted probability:")
    for lab, m in [("quiet days", ~R.is_event), ("onset days", R.is_onset),
                   ("continuation days", R.is_cont)]:
        if m.sum():
            print(f"    {lab:<22}{R.loc[m,'p'].mean():>9.4f}  (n={int(m.sum())})")

    drop = auc_all - auc_on
    if auc_on < 0.70:
        flag("HIGH", "Model is much weaker on episode onset",
             f"AUC falls from {auc_all:.3f} (all event days) to {auc_on:.3f} "
             f"on onset. The model is substantially recognising that it is "
             f"ALREADY inside an episode. Step 8 must report onset skill "
             f"separately, because onset is the decision a school actually "
             f"faces.")
    elif drop > 0.10:
        flag("MEDIUM", "Onset skill is materially lower than overall skill",
             f"AUC {auc_all:.3f} -> {auc_on:.3f} on onset days "
             f"({drop:.3f} drop). Report both; headline the onset number.")
    else:
        print(f"\n  [OK] onset skill holds up (drop {drop:+.3f}). The model is")
        print(f"       not merely detecting that an episode is under way.")
    return R


def q2_ablation(h=2):
    print("\n" + "=" * 78)
    print("Q2. ABLATION — is persistence doing all the work?")
    print("=" * 78)
    groups = {
        "FULL (all candidates)": CANDIDATES,
        "without fire terms": [c for c in CANDIDATES
                               if not c.startswith(("fires_", "fxa_"))],
        "without wind/transport": [c for c in CANDIDATES
                                   if c not in ("align_sumatra_s6",
                                                "fxa_sumatra_s6",
                                                "sg_windspeed", "sg_blh")],
        "without persistence": [c for c in CANDIDATES
                                if c not in ("logpm25_w0_2", "exceed_t")],
        "persistence ONLY": ["logpm25_w0_2", "exceed_t"],
        "fires ONLY": ["fires_sumatra_s6", "fires_kalimantan_s6",
                       "fxa_sumatra_s6", "align_sumatra_s6"],
    }
    print(f"  {'feature set':<26}{'k':>4}{'AUC':>8}{'Brier':>10}"
          f"{'vs full':>10}")
    full_auc = None
    for lab, feats in groups.items():
        R = rolling_predictions(h, features=feats)
        auc = roc_auc_score(R.y, R.p)
        bri = brier_score_loss(R.y, R.p)
        if full_auc is None:
            full_auc = auc
        print(f"  {lab:<26}{len(feats):>4}{auc:>8.3f}{bri:>10.5f}"
              f"{auc - full_auc:>+10.3f}")
    print(f"\n  If 'persistence ONLY' is close to FULL, the physical terms are")
    print(f"  decoration. If 'without fire terms' drops materially, the fire")
    print(f"  data is load-bearing and the project premise holds.")


def q3_distribution(h=2):
    print("\n" + "=" * 78)
    print("Q3. IS THE PREDICTED-PROBABILITY DISTRIBUTION USABLE FOR A")
    print("    THRESHOLD RULE? (Step 8 depends on this)")
    print("=" * 78)
    R = rolling_predictions(h)
    p = R.p.to_numpy(); y = R.y.to_numpy()
    print(f"  predicted probability percentiles:")
    for q in (50, 90, 95, 99, 99.5, 100):
        print(f"    p{q:<6}{np.percentile(p, q):>10.5f}")
    print(f"\n  {'threshold':>10}{'flagged days':>14}{'caught':>8}"
          f"{'missed':>8}{'false alarms':>14}{'precision':>11}{'recall':>9}")
    for thr in (0.02, 0.05, 0.10, 0.20, 0.40):
        f = p >= thr
        tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum())
        fn = int((~f & (y == 1)).sum())
        print(f"  {thr:>10.2f}{int(f.sum()):>14}{tp:>8}{fn:>8}{fp:>14}"
              f"{tp/max(tp+fp,1):>11.1%}{tp/max(tp+fn,1):>9.1%}")
    print(f"\n  A usable rule needs thresholds that trade off smoothly. If")
    print(f"  every threshold gives either everything or nothing, the")
    print(f"  decision layer has nothing to tune.")


def q4_multiplicity():
    print("\n" + "=" * 78)
    print("Q4. PROJECT-WIDE MULTIPLICITY")
    print("=" * 78)
    tests = [
        ("Step 3 wind pre-registration", 4, "Holm-corrected within family"),
        ("Step 5 CCF lag search", 66, "reported; isolated hits called out"),
        ("Step 5 joint lag model", 8, "reported in full"),
        ("Step 6 Model E coefficients", 14, "all reported, signs declared"),
        ("Step 6 ablation / robustness", 6, "all reported"),
    ]
    tot = sum(t[1] for t in tests)
    print(f"  {'family':<34}{'tests':>7}   handling")
    for nm, n, how in tests:
        print(f"  {nm:<34}{n:>7}   {how}")
    print(f"  {'TOTAL':<34}{tot:>7}")
    print(f"\n  expected false positives at alpha=0.05 if all were null: "
          f"{tot*0.05:.1f}")
    print(f"  Our headline results sit far below that threshold:")
    print(f"    fires_sumatra     p = 2.5e-26")
    print(f"    fires_kalimantan  p = 2.3e-06")
    print(f"    fxa_sumatra       p = 3.2e-06  (HAC, not naive)")
    print(f"  A Bonferroni correction across ALL {tot} tests would set the")
    print(f"  threshold at {0.05/tot:.2e}; all three survive it. The marginal")
    print(f"  results (Kalimantan's interaction, the high-lag CCF hits) do")
    print(f"  not, and have been reported as nulls or artefacts throughout.")


def main():
    R = q1_onset()
    q2_ablation()
    q3_distribution()
    q4_multiplicity()
    print("\n" + "=" * 78)
    print(f"PRE-STEP-8 REVIEW: {len(ISSUES)} ISSUE(S)")
    print("=" * 78)
    for lvl, t, _ in ISSUES:
        print(f"  {lvl:<8} {t}")
    if not ISSUES:
        print("  none")


if __name__ == "__main__":
    main()
