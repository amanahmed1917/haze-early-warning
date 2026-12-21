"""
Step 6b — the exceedance classifier (Model C), validated honestly.

Specification: audit/PREREGISTRATION_step6.md §5.

THE TWO THINGS THAT MAKE THIS HARD, AND HOW THEY ARE HANDLED
------------------------------------------------------------
**1. 76 training events.** Ten events per predictor is the usual floor, so the
ceiling is 8. We do not pick 8 by looking at the whole training record and
then cross-validating — that leaks, and it leaks in the flattering direction.
Selection is done by L1-penalised logistic regression whose penalty is chosen
by an INNER cross-validation, refitted from scratch inside every outer fold.
The outer fold's test year never influences which features exist.

**2. Persistence is a strong opponent.** Singapore air quality is heavily
autocorrelated; "tomorrow looks like today" already gets 72% precision at h=1.
A model that cannot beat it has no reason to exist, so both baselines are
scored on exactly the same folds, with their own parameters also estimated
in-fold:

  * persistence — P(exceed at t+h | exceed at t), the empirical rate, in-fold
  * seasonal climatology — P(exceed | day of year), smoothed, in-fold

A model that beats persistence but not climatology has learned the calendar.

VALIDATION
----------
Rolling origin, expanding window, one test year per fold. This is the scheme
that matches the claim: we are asserting that a forecaster standing in year Y
with only years < Y could have done this.

**The 2026 holdout is NOT touched here.** It is touched once, in Step 9.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C

P = ROOT / "data" / "processed"
pd.set_option("display.width", 220)

# Candidate pool, fixed in advance. Selection happens in-fold, from this pool.
CANDIDATES = [
    "logpm25_w0_2", "exceed_t",                       # persistence information
    "fires_sumatra_s6", "fires_kalimantan_s6",        # emission
    "align_sumatra_s6", "fxa_sumatra_s6",            # matched Step-6 transport (AQ2)
    "sg_rain", "sg_windspeed", "sg_blh",              # scavenging/ventilation
    "doy_sin1", "doy_cos1",                           # season
    "oni",                                            # climate state
]
MAX_FEATURES = 8


# ---------------------------------------------------------------------------
def load(h: int):
    d = pd.read_parquet(P / "panel_national.parquet")
    d = d[d.split == "train"]
    cols = CANDIDATES + [f"y_exceed100_h{h}"]
    d = d[cols + ["pm25_t"]].dropna()
    y = d[f"y_exceed100_h{h}"].astype(int)
    return d[CANDIDATES], y, d.index


def climatology_baseline(train_idx, train_y, test_idx, bw=15):
    """P(exceed | day of year), estimated on the FOLD'S TRAINING YEARS ONLY.

    A circular Gaussian kernel over day-of-year. Smoothing matters: raw
    day-of-year rates from ~10 years are 0 or 0.1 and carry no information.
    """
    doy_tr = train_idx.dayofyear.to_numpy()
    y_tr = np.asarray(train_y, dtype=float)
    doy_te = test_idx.dayofyear.to_numpy()
    out = np.empty(len(doy_te))
    for i, d0 in enumerate(doy_te):
        delta = np.abs(doy_tr - d0)
        delta = np.minimum(delta, 365.25 - delta)          # circular
        w = np.exp(-0.5 * (delta / bw) ** 2)
        out[i] = (w * y_tr).sum() / max(w.sum(), 1e-9)
    # keep away from exactly 0/1 so log loss stays finite
    return np.clip(out, 1e-4, 1 - 1e-4)


def persistence_baseline(train_X, train_y, test_X):
    """P(exceed at t+h | exceed at t), the two rates estimated in-fold."""
    e_tr = np.asarray(train_X["exceed_t"], dtype=float)
    y_tr = np.asarray(train_y, dtype=float)
    p1 = y_tr[e_tr == 1].mean() if (e_tr == 1).any() else y_tr.mean()
    p0 = y_tr[e_tr == 0].mean() if (e_tr == 0).any() else y_tr.mean()
    e_te = np.asarray(test_X["exceed_t"], dtype=float)
    return np.clip(np.where(e_te == 1, p1, p0), 1e-4, 1 - 1e-4)


def fit_model_in_fold(Xtr, ytr, Xte):
    """L1 logistic with the penalty chosen by inner CV, then refit.

    Everything — scaling, penalty choice, feature selection — is computed from
    the fold's training years only.
    """
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    inner = LogisticRegressionCV(
        Cs=np.logspace(-3, 1, 15), cv=4, penalty="l1", solver="liblinear",
        scoring="neg_log_loss", max_iter=4000, refit=True,
    ).fit(Ztr, ytr)
    keep = np.flatnonzero(inner.coef_[0] != 0)
    # Enforce the event budget: if L1 kept more than 8, take the 8 largest.
    if len(keep) > MAX_FEATURES:
        keep = keep[np.argsort(-np.abs(inner.coef_[0][keep]))][:MAX_FEATURES]
    if len(keep) == 0:
        keep = np.array([list(Xtr.columns).index("logpm25_w0_2")])
    final = LogisticRegression(
        C=float(inner.C_[0]), penalty="l2", solver="lbfgs", max_iter=4000
    ).fit(Ztr[:, keep], ytr)
    return final.predict_proba(Zte[:, keep])[:, 1], \
        [Xtr.columns[i] for i in keep]


def calibration_table(y, p, bins=5):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    q[0], q[-1] = -np.inf, np.inf
    rows = []
    for i in range(bins):
        m = (p > q[i]) & (p <= q[i + 1])
        if m.sum():
            rows.append((m.sum(), p[m].mean(), y[m].mean()))
    return rows


def rolling_origin(h: int, verbose=True):
    X, y, idx = load(h)
    years = sorted(set(idx.year))
    folds = [yy for yy in years if yy >= 2016]

    rows, preds = [], {k: [] for k in ("model", "persist", "clim")}
    truth, feature_counts = [], {}
    for test_year in folds:
        tr = idx.year < test_year
        te = idx.year == test_year
        if te.sum() == 0 or y[tr].sum() < 10:
            continue
        p_m, feats = fit_model_in_fold(X[tr], y[tr], X[te])
        p_p = persistence_baseline(X[tr], y[tr], X[te])
        p_c = climatology_baseline(idx[tr], y[tr], idx[te])
        yte = y[te].to_numpy()

        for f in feats:
            feature_counts[f] = feature_counts.get(f, 0) + 1
        preds["model"].append(p_m)
        preds["persist"].append(p_p)
        preds["clim"].append(p_c)
        truth.append(yte)

        auc = roc_auc_score(yte, p_m) if yte.sum() and (1 - yte).sum() else np.nan
        rows.append(dict(year=test_year, n=int(te.sum()), events=int(yte.sum()),
                         train_events=int(y[tr].sum()),
                         auc=auc, brier=brier_score_loss(yte, p_m),
                         brier_p=brier_score_loss(yte, p_p),
                         brier_c=brier_score_loss(yte, p_c),
                         k=len(feats)))

    R = pd.DataFrame(rows)
    yall = np.concatenate(truth)
    pall = {k: np.concatenate(v) for k, v in preds.items()}

    if verbose:
        print(f"\n  ROLLING-ORIGIN FOLDS, h = {h}")
        print(f"  {'test yr':>8}{'n':>6}{'events':>8}{'train ev':>10}"
              f"{'k':>4}{'AUC':>8}{'Brier':>9}{'Brier(pers)':>13}"
              f"{'Brier(clim)':>13}")
        for _, r in R.iterrows():
            a = f"{r.auc:.3f}" if np.isfinite(r.auc) else "  n/a"
            print(f"  {int(r.year):>8}{int(r.n):>6}{int(r.events):>8}"
                  f"{int(r.train_events):>10}{int(r.k):>4}{a:>8}"
                  f"{r.brier:>9.5f}{r.brier_p:>13.5f}{r.brier_c:>13.5f}")
        print(f"  {'POOLED':>8}{len(yall):>6}{int(yall.sum()):>8}{'':>10}{'':>4}"
              f"{roc_auc_score(yall, pall['model']):>8.3f}"
              f"{brier_score_loss(yall, pall['model']):>9.5f}"
              f"{brier_score_loss(yall, pall['persist']):>13.5f}"
              f"{brier_score_loss(yall, pall['clim']):>13.5f}")
    return R, yall, pall, feature_counts


def main():
    print("=" * 78)
    print("STEP 6b — MODEL C: WILL IT EXCEED? (AQ4)")
    print("=" * 78)
    print("  Rolling origin, expanding window, one test year per fold.")
    print("  Feature selection by L1 with inner CV, refitted INSIDE every")
    print("  fold. Baselines estimated in-fold too. Holdout untouched.")

    summary = []
    for h in C.FORECAST_HORIZONS:
        R, yall, pall, feats = rolling_origin(h)
        auc = {k: roc_auc_score(yall, v) for k, v in pall.items()}
        bri = {k: brier_score_loss(yall, v) for k, v in pall.items()}
        ll = {k: log_loss(yall, v) for k, v in pall.items()}
        bss = {k: 1 - bri[k] / bri["clim"] for k in bri}
        summary.append(dict(h=h, **{f"auc_{k}": auc[k] for k in auc},
                            **{f"brier_{k}": bri[k] for k in bri},
                            **{f"ll_{k}": ll[k] for k in ll}))

        print(f"\n  POOLED SCORES, h = {h}  (n={len(yall):,}, "
              f"{int(yall.sum())} events)")
        print(f"  {'':<22}{'AUC':>8}{'Brier':>10}{'log loss':>11}"
              f"{'skill vs clim':>15}")
        for k, lab in [("model", "Model C"), ("persist", "persistence"),
                       ("clim", "seasonal climatology")]:
            print(f"  {lab:<22}{auc[k]:>8.3f}{bri[k]:>10.5f}{ll[k]:>11.5f}"
                  f"{bss[k]:>15.3f}")
        beats_p = bri["model"] < bri["persist"]
        beats_c = bri["model"] < bri["clim"]
        print(f"  -> beats persistence on Brier: "
              f"{'YES' if beats_p else 'NO'};  "
              f"beats climatology: {'YES' if beats_c else 'NO'}")

        print(f"\n  CALIBRATION, h = {h} (quintiles of predicted probability)")
        print(f"  {'bin':>5}{'n':>7}{'mean predicted':>17}{'observed':>11}")
        for i, (n, pm, ob) in enumerate(calibration_table(yall, pall["model"]), 1):
            print(f"  {i:>5}{n:>7}{pm:>17.4f}{ob:>11.4f}")

        print(f"\n  FEATURES SELECTED, h = {h} (out of {len(R)} folds)")
        for f, c in sorted(feats.items(), key=lambda x: -x[1]):
            print(f"     {f:<24}{c:>3}/{len(R)} folds")

    S = pd.DataFrame(summary)
    S.to_csv(ROOT / "figures" / "step6b_summary.csv", index=False)
    print("\n" + "=" * 78)
    print("HEADLINE (pre-registered: t+2 is the headline horizon)")
    print("=" * 78)
    print(f"  {'h':>3}{'AUC model':>11}{'AUC pers':>11}{'Brier model':>13}"
          f"{'Brier pers':>12}{'beats pers?':>13}")
    for _, r in S.iterrows():
        print(f"  {int(r.h):>3}{r.auc_model:>11.3f}{r.auc_persist:>11.3f}"
              f"{r.brier_model:>13.5f}{r.brier_persist:>12.5f}"
              f"{'YES' if r.brier_model < r.brier_persist else 'NO':>13}")
    return S


if __name__ == "__main__":
    main()
