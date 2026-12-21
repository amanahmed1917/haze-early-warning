"""
Step 4, second audit round — deliberately different angles from round 1.

Round 1 checked the panel's internal consistency. A panel can be perfectly
self-consistent and still wrong, if the build logic is wrong in the same way
everywhere. So round 2 attacks from outside:

  A. end-to-end reconciliation — recompute panel values from the RAW hourly
     files by hand and compare
  B. the SP/NRT fire seam — is there a step change at 2026-07-01?
  C. train vs holdout distribution drift — will the model be extrapolating?
  D. region panel integrity — are the shared predictors really shared?
  E. value ranges — anything physically impossible?
  F. the persistence baseline, computed and scored
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C

P = ROOT / "data" / "processed"
I = ROOT / "data" / "interim"
RAW = ROOT / "data" / "raw"
pd.set_option("display.width", 220)
FAIL = []


def check(name, ok, detail=""):
    if not ok:
        FAIL.append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def a_end_to_end(d):
    """Recompute panel values from the raw hourly record, by hand."""
    print("A. END-TO-END RECONCILIATION (panel vs raw hourly files)")
    pm = pd.read_parquet(RAW / "pm25_1h_long.parquet")
    psi = pd.read_parquet(RAW / "psi_24h_long.parquet")

    rng = np.random.default_rng(630)
    days = rng.choice(d.index[: len(d) - 5], size=6, replace=False)
    days = sorted(pd.DatetimeIndex(days))
    bad = 0
    for t in days:
        # pm25_t = mean over regions of each region's daily-mean hourly PM2.5
        sub = pm[pm.date == t]
        hand = sub.groupby("region")["pm25_1h"].mean().mean()
        got = d.loc[t, "pm25_t"]
        ok1 = np.isclose(hand, got, rtol=1e-9)
        # y_psi_h2 = max regional 24-hr PSI on t+2
        t2 = t + pd.Timedelta(days=2)
        hand2 = psi[psi.date == t2].groupby("region")["psi_24h"].max().max()
        got2 = d.loc[t, "y_psi_h2"]
        ok2 = np.isclose(hand2, got2, rtol=1e-9)
        bad += (not ok1) + (not ok2)
        print(f"       {t.date()}  pm25_t hand {hand:7.3f} vs panel {got:7.3f} "
              f"{'ok' if ok1 else 'MISMATCH'}   |  y_psi_h2 hand {hand2:5.0f} "
              f"vs panel {got2:5.0f} {'ok' if ok2 else 'MISMATCH'}")
    check("panel values reproduce from the raw hourly record", bad == 0,
          f"{bad} mismatches")


def b_seam(d):
    """Red flag 8's residual risk: a step change where the fire product
    switches from standard processing to near-real-time on 2026-07-01."""
    print("\nB. SP / NRT FIRE SEAM AT 2026-07-01")
    col = "fires_total_w0_3"
    # Compare the same calendar window across years, so season is held fixed.
    print(f"       mean {col}, Jul-Sep, by year (season held fixed):")
    jas = d[d.index.month.isin([7, 8, 9])]
    by = jas.groupby(jas.index.year)[col].mean()
    for y, v in by.items():
        mark = "   <- NRT product" if y == 2026 else ""
        print(f"         {y}  {v:6.3f}{mark}")
    pre = by[by.index < 2026]
    z = (by.get(2026, np.nan) - pre.mean()) / pre.std()
    print(f"       2026 is {z:+.2f} SD from the 2014-2025 Jul-Sep mean")
    check("2026 fire level is within the historical range, not a step artefact",
          abs(z) < 3, f"z = {z:+.2f}")

    # Within 2026, is there a discontinuity exactly at the product switch?
    s = d.loc["2026-01-01":"2026-09-30", col]
    jun = s.loc["2026-06-01":"2026-06-30"].mean()
    jul = s.loc["2026-07-01":"2026-07-31"].mean()
    hist_jun = d[(d.index.month == 6) & (d.index.year < 2026)][col].mean()
    hist_jul = d[(d.index.month == 7) & (d.index.year < 2026)][col].mean()
    print(f"       Jun->Jul step, 2026    : {jun:.3f} -> {jul:.3f} "
          f"({jul - jun:+.3f})")
    print(f"       Jun->Jul step, 2014-25 : {hist_jun:.3f} -> {hist_jul:.3f} "
          f"({hist_jul - hist_jun:+.3f})")
    print("       -> a seam artefact would show as a 2026 jump unlike the")
    print("          normal seasonal Jun->Jul rise seen in other years.")


def c_drift(d):
    """Will the model be extrapolating on the holdout?"""
    print("\nC. TRAIN vs HOLDOUT DISTRIBUTION DRIFT")
    tr = d[d.split == "train"]
    ho = d[d.split == "holdout"]
    cols = ["fires_sumatra_w0_3", "fires_kalimantan_w0_3", "align_sumatra",
            "sg_windspeed", "sg_rain", "oni", "logpm25_t"]
    print(f"       {'predictor':<26}{'train mean':>12}{'holdout':>10}"
          f"{'z':>8}{'% outside train range':>24}")
    worst = 0.0
    for c in cols:
        a, b = tr[c].dropna(), ho[c].dropna()
        z = (b.mean() - a.mean()) / a.std()
        out = ((b < a.min()) | (b > a.max())).mean()
        worst = max(worst, out)
        print(f"       {c:<26}{a.mean():>12.3f}{b.mean():>10.3f}"
              f"{z:>8.2f}{out:>23.1%}")
    check("holdout predictors lie inside the training range (no extrapolation)",
          worst < 0.02, f"worst {worst:.1%} outside")
    print(f"       event rate: train {tr['y_exceed100_h2'].mean():.2%}  "
          f"holdout {ho['y_exceed100_h2'].mean():.2%}  "
          f"({ho['y_exceed100_h2'].mean()/tr['y_exceed100_h2'].mean():.1f}x)")
    print("       -> the holdout is far more event-dense than training. This")
    print("          is the single-episode problem, and it means holdout")
    print("          skill is NOT comparable to a cross-validated estimate.")


def d_region(d):
    print("\nD. REGION PANEL INTEGRITY")
    rp = pd.read_parquet(P / "panel_region.parquet")
    shared = ["fires_sumatra_w0_3", "align_sumatra", "sg_windspeed", "oni",
              "doy_sin1"]
    g = rp.groupby("date")[shared].nunique(dropna=False)
    check("shared predictors are identical across all five regions",
          bool((g <= 1).all().all()),
          "a predictor varies by region — it should not")
    # responses MUST vary by region, or the hierarchical model is pointless
    v = rp.groupby("date")["y_pm25_h1"].nunique(dropna=False)
    check("regional responses do vary by region",
          (v > 1).mean() > 0.95, f"{(v > 1).mean():.1%} of days vary")
    nat_days = rp.date.nunique()
    check("region panel covers the same days as the national panel",
          nat_days == len(d), f"{nat_days} vs {len(d)}")


def e_ranges(d):
    print("\nE. PHYSICAL VALUE RANGES")
    rules = {
        "align_sumatra": (-1.0001, 1.0001),
        "align_kalimantan": (-1.0001, 1.0001),
        "doy_sin1": (-1.0001, 1.0001),
        "sg_dir_sin": (-1.0001, 1.0001),
        "sg_rh": (0, 100.001),
        "sg_windspeed": (0, 40),
        "sg_rain": (0, 10),
        "pm25_t": (0, 1000),
        "psi_t": (0, 600),
        "oni": (-4, 4),
        "dmi": (-3, 3),
    }
    bad = []
    for c, (lo, hi) in rules.items():
        s = d[c].dropna()
        if len(s) and (s.min() < lo or s.max() > hi):
            bad.append(f"{c} [{s.min():.3f},{s.max():.3f}] outside [{lo},{hi}]")
    check("all predictors within physically possible ranges", not bad,
          "; ".join(bad))
    for c in ["cov_sumatra_w0_3", "cov_kalimantan_w0_3", "cov_total_w0_3"]:
        s = d[c].dropna()
        check(f"{c} in [0,1]", bool(s.between(0, 1).all()))


def f_persistence(d):
    """The bar every model must clear."""
    print("\nF. PERSISTENCE BASELINE — the bar to beat")
    tr = d[d.split == "train"]
    for h in C.FORECAST_HORIZONS:
        s = tr[["logpm25_t", f"y_logpm25_h{h}"]].dropna()
        rmse = np.sqrt(((s[f"y_logpm25_h{h}"] - s["logpm25_t"]) ** 2).mean())
        r2 = 1 - ((s[f"y_logpm25_h{h}"] - s["logpm25_t"]) ** 2).sum() / \
             ((s[f"y_logpm25_h{h}"] - s[f"y_logpm25_h{h}"].mean()) ** 2).sum()
        # classifier persistence: predict tomorrow exceeds iff today did
        c = tr[["exceed_t", f"y_exceed100_h{h}"]].dropna()
        tp = int(((c.exceed_t == 1) & (c[f"y_exceed100_h{h}"] == 1)).sum())
        fp = int(((c.exceed_t == 1) & (c[f"y_exceed100_h{h}"] == 0)).sum())
        fn = int(((c.exceed_t == 0) & (c[f"y_exceed100_h{h}"] == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        print(f"       h={h}: logPM2.5 RMSE {rmse:.4f}  R2 {r2:+.4f}   |  "
              f"exceedance precision {prec:.1%} recall {rec:.1%}")
    print("       -> any model we build must beat these, and the h=1 bar is")
    print("          high because air quality is strongly autocorrelated.")


def main():
    d = pd.read_parquet(P / "panel_national.parquet")
    a_end_to_end(d)
    b_seam(d)
    c_drift(d)
    d_region(d)
    e_ranges(d)
    f_persistence(d)
    print("\n" + "=" * 76)
    print(f"{len(FAIL)} CHECK(S) FAILED: {FAIL}" if FAIL
          else "ROUND 2: ALL CHECKS PASSED")
    print("=" * 76)


if __name__ == "__main__":
    main()
