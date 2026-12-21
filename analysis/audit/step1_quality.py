"""
Step 1 quality audit — NEA PSI and PM2.5.

Two jobs:
  A. Decide whether the "0 missing values" record is real or filled.
  B. Check the series against externally-sourced anchors.

On (A): the raw files report zero missing values across 12 years and five
regions. Real air-quality monitors fail — they are calibrated, serviced, lose
power and drop telemetry. A perfect record is evidence of gap-FILLING, not of
perfect instruments. We cannot see NEA's fill flags, so we look for the
fingerprints a fill leaves behind:

  * flat runs       — a long stretch of one repeated value (forward fill, or
                      a stuck sensor)
  * linear runs     — a stretch with a constant non-zero first difference,
                      which is what linear interpolation across a gap looks
                      like and which near-never occurs in real hourly PM2.5
  * cross-region    — all five regions reporting the identical value for many
                      consecutive hours, which is physically implausible for
                      PM2.5 given Singapore's spatial gradients

Important contrast, and the reason we test the two series separately: the
24-hour PSI is a rolling 24-hour mean, so it is INHERENTLY smooth and slow.
Long identical runs in PSI are expected and innocent. Hourly PM2.5 is not
smoothed at all, so the same pattern there is suspicious. If we found flat runs
only in PSI we would conclude nothing; finding them in hourly PM2.5 is the
signal that matters.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C

RAW = ROOT / "data" / "raw"
pd.set_option("display.width", 200)


# ---------------------------------------------------------------------------
def run_lengths(s: pd.Series) -> pd.Series:
    """Length of the constant-value run each element belongs to."""
    grp = (s != s.shift()).cumsum()
    return s.groupby(grp).transform("size")


def linear_run_lengths(s: pd.Series) -> pd.Series:
    """Length of the constant-FIRST-DIFFERENCE run each element belongs to,
    counting only runs whose slope is non-zero (a zero slope is a flat run and
    is counted separately)."""
    d = s.diff()
    grp = (d != d.shift()).cumsum()
    size = d.groupby(grp).transform("size")
    return size.where(d.ne(0), 0)


def audit_flatness(long: pd.DataFrame, value: str, label: str):
    print(f"\n{'='*74}\n{label}: flat and linear runs\n{'='*74}")
    rows = []
    for region in C.NEA_REGIONS:
        s = (long[long.region == region]
             .sort_values("timestamp")[value].reset_index(drop=True))
        flat = run_lengths(s)
        lin = linear_run_lengths(s)
        rows.append({
            "region": region,
            "n": len(s),
            "max_flat_run_h": int(flat.max()),
            "hours_in_flat_run_ge6": int((flat >= 6).sum()),
            "pct_in_flat_ge6": (flat >= 6).mean(),
            "max_linear_run_h": int(lin.max()),
            "hours_in_linear_ge4": int((lin >= 4).sum()),
        })
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4%}"))
    return t


def longest_flat_episodes(long: pd.DataFrame, value: str, label: str, top=8):
    print(f"\n{label}: longest flat runs (with dates)")
    out = []
    for region in C.NEA_REGIONS:
        s = (long[long.region == region]
             .sort_values("timestamp")[["timestamp", value]]
             .reset_index(drop=True))
        grp = (s[value] != s[value].shift()).cumsum()
        g = s.groupby(grp).agg(start=("timestamp", "min"),
                               end=("timestamp", "max"),
                               value=(value, "first"),
                               hours=(value, "size"))
        g["region"] = region
        out.append(g)
    allr = pd.concat(out).nlargest(top, "hours")
    print(allr[["region", "start", "end", "hours", "value"]]
          .to_string(index=False))


def audit_cross_region(wide: pd.DataFrame, label: str):
    """How often do all five regions report exactly the same value?"""
    same = wide[C.NEA_REGIONS].nunique(axis=1) == 1
    runs = run_lengths(same.astype(int))
    inrun = same & (runs >= 6)
    print(f"\n{label}: all-five-regions-identical")
    print(f"  hours where all 5 regions equal : {same.sum():,} "
          f"({same.mean():.3%})")
    print(f"  of those, in runs of >= 6 hours : {inrun.sum():,}")
    if inrun.any():
        seg = wide.loc[inrun, ["timestamp"] + C.NEA_REGIONS]
        print(f"  first such stretch:")
        print(seg.head(8).to_string(index=False))


def audit_values(long: pd.DataFrame, value: str, label: str):
    s = long[value]
    print(f"\n{label}: value sanity")
    print(f"  n={len(s):,}  missing={s.isna().sum():,}")
    print(f"  min={s.min():.1f}  p01={s.quantile(.01):.1f}  "
          f"median={s.median():.1f}  p99={s.quantile(.99):.1f}  "
          f"max={s.max():.1f}")
    print(f"  zeros={int((s == 0).sum()):,}   negatives={int((s < 0).sum()):,}")
    # integer-valued?
    frac = (s.dropna() % 1 != 0).mean()
    print(f"  non-integer values: {frac:.2%} "
          f"(NEA publishes integers; anything else would be our own artefact)")


# ---------------------------------------------------------------------------
def main():
    psi = pd.read_parquet(RAW / "psi_24h_long.parquet")
    pm = pd.read_parquet(RAW / "pm25_1h_long.parquet")

    audit_values(psi, "psi_24h", "24-hr PSI")
    audit_values(pm, "pm25_1h", "1-hr PM2.5")

    audit_flatness(psi, "psi_24h", "24-hr PSI")
    audit_flatness(pm, "pm25_1h", "1-hr PM2.5")

    longest_flat_episodes(pm, "pm25_1h", "1-hr PM2.5")
    longest_flat_episodes(psi, "psi_24h", "24-hr PSI")

    pm_wide = pm.pivot_table(index="timestamp", columns="region",
                             values="pm25_1h").reset_index()
    audit_cross_region(pm_wide, "1-hr PM2.5")

    # -------------------------------------------------------------------
    print(f"\n{'='*74}\nEXTERNAL ANCHORS\n{'='*74}")

    a1 = pm[(pm.region == "west") & (pm.timestamp == "2015-10-19 23:00")]
    v1 = float(a1["pm25_1h"].iloc[0])
    print(f"  [{'PASS' if v1 == 471 else 'FAIL'}] west PM2.5 @ 2015-10-19 "
          f"23:00 = {v1:.0f}  (expected 471)")

    sep = psi[(psi.region == "central") & (psi.date == "2026-09-29")]
    v2 = float(sep["psi_24h"].max())
    print(f"  [{'PASS' if v2 == 167 else 'FAIL'}] central peak 24-hr PSI on "
          f"2026-09-29 = {v2:.0f}  (expected 167)")

    # national daily max PSI across regions, then exceedance counts
    daily_max = (psi.groupby(["date", "region"])["psi_24h"].max()
                 .groupby("date").max())
    n100 = int((daily_max > 100).sum())
    n200 = int((daily_max > 200).sum())
    print(f"  [{'PASS' if n100 == 91 else 'CHECK'}] days with max regional "
          f"24-hr PSI > 100 = {n100}  (prior audit: 91)")
    print(f"  [{'PASS' if n200 == 6 else 'CHECK'}] days with max regional "
          f"24-hr PSI > 200 = {n200}  (prior audit: 6)")

    by_year = (daily_max[daily_max > 100].groupby(
        daily_max[daily_max > 100].index.year).size())
    print(f"\n  exceedance days by year (prior audit: 2015:46, 2026:15, "
          f"2019:11, 2014:9)")
    print("   ", by_year.to_dict())

    yrs200 = sorted(set(daily_max[daily_max > 200].index.year))
    print(f"\n  years containing PSI>200 days: {yrs200}  (prior audit: all 2015)")
    print("  the PSI>200 days:")
    for d, v in daily_max[daily_max > 200].items():
        print(f"    {d.date()}  max regional 24-hr PSI = {v:.0f}")


if __name__ == "__main__":
    main()
