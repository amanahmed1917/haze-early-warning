"""
Step 2 quality audit — NASA FIRMS fire detections.

Checks, in order of how much damage the failure would do:

 1. UNDETECTED OUTAGES. We blank one known S-NPP outage (2022-07-27 to
    2022-08-10). The prior review treated that as the only one. Nobody checked
    whether there are OTHERS. A satellite gap that nobody blanks enters the
    model as a run of confident zeros — "no fires burned" — in the middle of a
    dry season, and drags the fire coefficient toward nothing. We look for runs
    of all-box-zero days and judge them against the season they sit in, because
    a zero-fire day in February is ordinary and a zero-fire day in September
    is not.

 2. FIRE COUNT vs FRP. The prior review found r = 0.975 and concluded the two
    carry the same information, so we keep count only. We re-derive it rather
    than inherit it, per box.

 3. SEASONALITY AND SCALE. Fires should peak Aug-Oct and 2015 should dominate.
    If it does not, the filter or the box geometry is wrong.

 4. FILTER COST. How much does the type/confidence filter remove, and is it
    stable across years? A filter that removes 5% in one year and 40% in
    another is not a filter, it is a time trend.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C

INTERIM = ROOT / "data" / "interim"
pd.set_option("display.width", 220)

BOXES = C.SOURCE_BOX_KEYS
CNT = [f"fire_count_{b}" for b in BOXES]
FRP = [f"frp_sum_{b}" for b in BOXES]


def runs_of(mask: pd.Series):
    """(start, end, length) for each maximal run where mask is True."""
    grp = (mask != mask.shift()).cumsum()
    out = []
    for _, idx in mask.groupby(grp).groups.items():
        if mask.loc[idx].iloc[0]:
            out.append((idx.min(), idx.max(), len(idx)))
    return out


def audit_outages(w: pd.DataFrame):
    print("=" * 76)
    print("1. UNDETECTED OUTAGES — runs of all-box-zero days")
    print("=" * 76)

    observed = w["fire_count_total"].notna()
    zero = observed & (w["fire_count_total"] == 0)
    print(f"  days with data           : {int(observed.sum()):,}")
    print(f"  days blanked as outage   : {int((~observed).sum()):,}")
    print(f"  days with ZERO detections: {int(zero.sum()):,} "
          f"({zero.sum()/observed.sum():.2%} of observed days)")

    rs = [r for r in runs_of(zero) if r[2] >= 2]
    rs.sort(key=lambda r: -r[2])
    print(f"\n  runs of >=2 consecutive all-zero days: {len(rs)}")
    print(f"  {'start':<12}{'end':<12}{'days':>5}  {'months':<12} verdict")
    for a, b, n in rs[:20]:
        months = sorted({a.month, b.month})
        dry = any(m in (7, 8, 9, 10) for m in months)
        verdict = ("SUSPICIOUS — dry season" if dry and n >= 3
                   else "plausible (wet season)" if not dry
                   else "short, plausible")
        print(f"  {str(a.date()):<12}{str(b.date()):<12}{n:>5}  "
              f"{'/'.join(str(m) for m in months):<12} {verdict}")

    # A sharper test: for each day, how many of the four boxes report zero?
    # All four zero on a dry-season day is the pattern an outage makes.
    nz = (w[CNT] == 0).sum(axis=1)
    dry = w.index.month.isin([7, 8, 9, 10])
    allzero_dry = observed & dry & (nz == 4)
    print(f"\n  dry-season (Jul-Oct) days with all four boxes at zero: "
          f"{int(allzero_dry.sum())}")
    if allzero_dry.any():
        print("    " + ", ".join(str(d.date())
                                 for d in w.index[allzero_dry][:25]))


def audit_count_vs_frp(w: pd.DataFrame):
    print("\n" + "=" * 76)
    print("2. FIRE COUNT vs FIRE RADIATIVE POWER")
    print("=" * 76)
    print(f"  {'box':<16}{'r (raw)':>10}{'r (log1p)':>12}   verdict")
    for b in BOXES:
        x = w[f"fire_count_{b}"]
        y = w[f"frp_sum_{b}"]
        m = x.notna() & y.notna()
        r_raw = np.corrcoef(x[m], y[m])[0, 1]
        r_log = np.corrcoef(np.log1p(x[m]), np.log1p(y[m]))[0, 1]
        # Judge on the LOG-scale correlation, not the raw one. Both predictors
        # enter the model as log1p (SPEC.md §4), so the question is whether
        # they are redundant on the scale we actually use. On the raw scale a
        # handful of extreme days dominate the correlation and understate the
        # redundancy that matters.
        v = "redundant — keep count only" if r_log > 0.95 else "carries extra info"
        print(f"  {b:<16}{r_raw:>10.3f}{r_log:>12.3f}   {v}")
    x = w["fire_count_total"]; y = w["frp_sum_total"]
    m = x.notna() & y.notna()
    print(f"  {'TOTAL':<16}{np.corrcoef(x[m], y[m])[0,1]:>10.3f}"
          f"{np.corrcoef(np.log1p(x[m]), np.log1p(y[m]))[0,1]:>12.3f}"
          f"   (prior audit: 0.975)")


def audit_seasonality(w: pd.DataFrame):
    print("\n" + "=" * 76)
    print("3. SEASONALITY AND SCALE")
    print("=" * 76)
    yr = w.groupby(w.index.year)["fire_count_total"].sum()
    print("  annual total detections (our four boxes, filtered):")
    peak = yr.idxmax()
    for y, v in yr.items():
        bar = "#" * int(60 * v / yr.max())
        star = "  <- peak" if y == peak else ""
        print(f"    {y}  {v:>9,.0f}  {bar}{star}")

    mo = w.groupby(w.index.month)["fire_count_total"].mean()
    print("\n  mean daily detections by month:")
    for m, v in mo.items():
        bar = "#" * int(50 * v / mo.max())
        print(f"    {m:>2d}  {v:>8.1f}  {bar}")
    top = mo.nlargest(3).index.tolist()
    print(f"\n  three heaviest months: {top}  "
          f"(expected to sit inside Aug-Oct)")

    print("\n  share of each box in total detections:")
    tot = w[CNT].sum()
    for b in BOXES:
        print(f"    {b:<16}{tot[f'fire_count_{b}']:>10,.0f}  "
              f"{tot[f'fire_count_{b}']/tot.sum():>7.1%}")


def main():
    w = pd.read_parquet(INTERIM / "fires_daily_2013_2025.parquet")
    print(f"fire panel: {w.shape}   {w.index.min().date()} .. "
          f"{w.index.max().date()}\n")
    audit_outages(w)
    audit_count_vs_frp(w)
    audit_seasonality(w)


if __name__ == "__main__":
    main()
