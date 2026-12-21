"""
Step 6b, part 2 — the second validation scheme, and honest uncertainty.

WHY THIS FILE EXISTS
--------------------
Rolling origin is the right scheme for a forecasting claim, and SPEC §8 makes
it primary. But on this dataset it has a severe weakness that only shows up
once you report events per fold, as SPEC §8 also requires:

    2014:  9 events  |  training only, never tested
    2015: 46 events  |  training only, never tested
    2016-2025: 21 events across ten folds, four of which contain zero

The expanding window locks BOTH big haze years into training. The pooled
AUC of 0.872 therefore rests on 21 events forming only **8 independent
episodes**, one of which (September 2019) supplies nine of them.

So we add two things:

  **Leave-one-season-out.** Every year takes a turn as the test set, including
  2014 and 2015. It trains on future data, so it is NOT a forecasting claim and
  stays secondary — but it tests the model against the events that matter.

  **Episode-block bootstrap.** Resampling days would treat 21 clustered events
  as 21 independent ones and produce an interval several times too narrow. We
  resample contiguous 30-day blocks instead.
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
                               climatology_baseline, rolling_origin)

RNG = np.random.default_rng(630)
BLOCK = 30


def leave_one_season_out(h: int):
    X, y, idx = load(h)
    years = sorted(set(idx.year))
    rows, preds, truth, feats_count = [], {"model": [], "persist": [],
                                           "clim": []}, [], {}
    for test_year in years:
        tr = idx.year != test_year
        te = idx.year == test_year
        if te.sum() == 0 or y[tr].sum() < 10:
            continue
        p_m, feats = fit_model_in_fold(X[tr], y[tr], X[te])
        p_p = persistence_baseline(X[tr], y[tr], X[te])
        p_c = climatology_baseline(idx[tr], y[tr], idx[te])
        yte = y[te].to_numpy()
        for f in feats:
            feats_count[f] = feats_count.get(f, 0) + 1
        preds["model"].append(p_m); preds["persist"].append(p_p)
        preds["clim"].append(p_c); truth.append(yte)
        auc = (roc_auc_score(yte, p_m)
               if yte.sum() and (1 - yte).sum() else np.nan)
        rows.append(dict(year=test_year, n=int(te.sum()),
                         events=int(yte.sum()), auc=auc,
                         brier=brier_score_loss(yte, p_m),
                         brier_p=brier_score_loss(yte, p_p),
                         k=len(feats)))
    R = pd.DataFrame(rows)
    yall = np.concatenate(truth)
    pall = {k: np.concatenate(v) for k, v in preds.items()}
    return R, yall, pall, feats_count


def block_bootstrap_ci(y, p, stat, n_boot=2000, block=BLOCK, alpha=0.05):
    """CI that respects clustering: resample contiguous blocks, not days."""
    n = len(y)
    nb = int(np.ceil(n / block))
    vals = []
    for _ in range(n_boot):
        starts = RNG.integers(0, max(n - block, 1), size=nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        yy, pp = y[idx], p[idx]
        if yy.sum() == 0 or (1 - yy).sum() == 0:
            continue
        vals.append(stat(yy, pp))
    v = np.array(vals)
    return np.quantile(v, alpha / 2), np.quantile(v, 1 - alpha / 2), len(v)


def main():
    print("=" * 78)
    print("STEP 6b PART 2 — SECOND SCHEME AND HONEST UNCERTAINTY")
    print("=" * 78)

    for h in C.FORECAST_HORIZONS:
        print(f"\n{'='*78}\nHORIZON t+{h}\n{'='*78}")

        Rr, yr, pr, _ = rolling_origin(h, verbose=False)
        Rl, yl, pl, fl = leave_one_season_out(h)

        print(f"\n  LEAVE-ONE-SEASON-OUT FOLDS (secondary scheme — trains on")
        print(f"  future data, so NOT a forecasting claim, but it finally")
        print(f"  tests the model against 2014 and 2015)")
        print(f"  {'test yr':>8}{'n':>6}{'events':>8}{'k':>4}{'AUC':>8}"
              f"{'Brier':>10}{'Brier(pers)':>13}")
        for _, r in Rl.iterrows():
            a = f"{r.auc:.3f}" if np.isfinite(r.auc) else "  n/a"
            star = "  <-- big year" if r.events >= 9 else ""
            print(f"  {int(r.year):>8}{int(r.n):>6}{int(r.events):>8}"
                  f"{int(r.k):>4}{a:>8}{r.brier:>10.5f}{r.brier_p:>13.5f}"
                  f"{star}")

        print(f"\n  POOLED COMPARISON OF THE TWO SCHEMES")
        print(f"  {'scheme':<26}{'test events':>13}{'AUC':>8}"
              f"{'95% CI (block boot)':>24}{'Brier':>10}")
        for lab, yy, pp in [("rolling origin (primary)", yr, pr["model"]),
                            ("leave-one-season-out", yl, pl["model"])]:
            auc = roc_auc_score(yy, pp)
            lo, hi, nb = block_bootstrap_ci(yy, pp, roc_auc_score)
            print(f"  {lab:<26}{int(yy.sum()):>13}{auc:>8.3f}"
                  f"{f'[{lo:.3f}, {hi:.3f}]':>24}"
                  f"{brier_score_loss(yy, pp):>10.5f}")
        for lab, yy, pp in [("  persistence (rolling)", yr, pr["persist"]),
                            ("  persistence (LOSO)", yl, pl["persist"])]:
            auc = roc_auc_score(yy, pp)
            lo, hi, _ = block_bootstrap_ci(yy, pp, roc_auc_score)
            print(f"  {lab:<26}{int(yy.sum()):>13}{auc:>8.3f}"
                  f"{f'[{lo:.3f}, {hi:.3f}]':>24}"
                  f"{brier_score_loss(yy, pp):>10.5f}")

        # paired comparison: does the model beat persistence on the SAME blocks?
        print(f"\n  PAIRED BRIER DIFFERENCE (model - persistence), "
              f"block bootstrap")
        for lab, yy, pm, ps in [("rolling origin", yr, pr["model"],
                                 pr["persist"]),
                                ("leave-one-season-out", yl, pl["model"],
                                 pl["persist"])]:
            n = len(yy); nb_ = int(np.ceil(n / BLOCK)); diffs = []
            for _ in range(2000):
                st = RNG.integers(0, max(n - BLOCK, 1), size=nb_)
                ix = np.concatenate([np.arange(s, s + BLOCK)
                                     for s in st])[:n]
                diffs.append(brier_score_loss(yy[ix], pm[ix])
                             - brier_score_loss(yy[ix], ps[ix]))
            d = np.array(diffs)
            lo, hi = np.quantile(d, [0.025, 0.975])
            verdict = ("model better, CI excludes 0" if hi < 0
                       else "not distinguishable" if lo < 0 < hi
                       else "persistence better")
            print(f"    {lab:<24}{d.mean():>+10.5f}  "
                  f"95% CI [{lo:+.5f}, {hi:+.5f}]  {verdict}")

        print(f"\n  FEATURES SELECTED ACROSS LOSO FOLDS ({len(Rl)} folds)")
        for f, c in sorted(fl.items(), key=lambda x: -x[1]):
            print(f"     {f:<24}{c:>3}/{len(Rl)}")


if __name__ == "__main__":
    main()
