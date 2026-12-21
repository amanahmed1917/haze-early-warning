"""
Step 3b — climate indices (ONI, DMI), with point-in-time correct joins.

RED FLAGS 6 AND 7 LIVE HERE
---------------------------
ONI is not a monthly observation. It is a **three-month running mean of the
Nino 3.4 SST anomaly, centred on the middle month**, and NOAA cannot publish it
until the last of those three months has finished. So:

    ONI labelled JAS 2026  = mean of Jul, Aug, Sep, centred on AUGUST
    requires September SST -> published early OCTOBER

Two separate mistakes follow from ignoring this, and the prior build made both:

  **Look-ahead (flag 6).** Using "August's ONI" to predict an August day uses
  a number computed partly from September. One month of lag is not enough
  either: the August value needs September data. Two months is the minimum.

  **Fabrication (flag 7).** August and September 2026 were filled with July's
  value of 1.80. NOAA's own file has JAS 2026 at **+2.16**, and has no value
  at all for September yet, because ASO needs October SST.

WHAT WE DO INSTEAD OF A FIXED LAG
---------------------------------
A fixed lag is a rule of thumb that happens to be right most of the time. We
use a **point-in-time join**: every index value is stamped with the date it
first became publicly available, and each analysis day is joined to the most
recent value whose availability date is on or before it.

This makes look-ahead impossible by construction rather than by arithmetic. It
also handles the ragged edge correctly and automatically: in September 2026 the
newest published ONI is the one centred on July, and the model gets that,
because that is genuinely all a forecaster could have had.

Availability rule (deliberately conservative):
    ONI centred on month M  ->  available from the 8th of month M+2
    DMI for month M         ->  available from the 8th of month M+2

NOAA publishes in the first week; the 8th gives a margin. Being a few days too
conservative costs us nothing. Being one day optimistic is look-ahead.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C

RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"

ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
DMI_URL = "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data"

# ONI three-month season label -> the month it is CENTRED on.
SEASON_CENTRE = {
    "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
    "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
}

PUBLICATION_LAG_MONTHS = 2
PUBLICATION_DAY = 8


def _available_from(centre: pd.Timestamp) -> pd.Timestamp:
    """When a value centred on `centre` first became public."""
    m = centre + pd.DateOffset(months=PUBLICATION_LAG_MONTHS)
    return pd.Timestamp(year=m.year, month=m.month, day=PUBLICATION_DAY)


def fetch_oni(verbose=True) -> pd.DataFrame:
    txt = requests.get(ONI_URL, timeout=120,
                       headers={"User-Agent": "IS630"}).text
    (RAW / "oni.ascii.txt").write_text(txt)
    df = pd.read_csv(io.StringIO(txt), sep=r"\s+")
    df.columns = [c.strip().upper() for c in df.columns]
    df = df.rename(columns={"ANOM": "oni"})
    df["centre_month"] = df["SEAS"].map(SEASON_CENTRE)
    if df["centre_month"].isna().any():
        bad = df.loc[df.centre_month.isna(), "SEAS"].unique()
        raise ValueError(f"unmapped ONI season labels: {bad}")
    # NDJ is centred on December of the LABELLED year; DJF on January of the
    # labelled year. Both already follow from SEASON_CENTRE + YR.
    df["centre"] = pd.to_datetime(dict(year=df["YR"],
                                       month=df["centre_month"], day=1))
    df["available_from"] = df["centre"].map(_available_from)
    out = df[["centre", "available_from", "oni"]].sort_values("centre")
    out = out[out["oni"].between(-10, 10)]
    if verbose:
        print(f"  ONI: {len(out):,} values, "
              f"{out.centre.min():%Y-%m} .. {out.centre.max():%Y-%m}")
        print(f"       latest published: centred "
              f"{out.centre.max():%Y-%m} = {out.oni.iloc[-1]:+.2f}, "
              f"available from {out.available_from.max():%Y-%m-%d}")
    return out.reset_index(drop=True)


def fetch_dmi(verbose=True) -> pd.DataFrame:
    txt = requests.get(DMI_URL, timeout=120,
                       headers={"User-Agent": "IS630"}).text
    (RAW / "dmi.long.data").write_text(txt)
    lines = txt.splitlines()
    first = lines[0].split()
    y0, y1 = int(first[0]), int(first[1])
    recs = []
    for ln in lines[1:]:
        p = ln.split()
        if len(p) != 13:
            continue
        try:
            yr = int(p[0])
        except ValueError:
            continue
        if not (y0 <= yr <= y1):
            continue
        for m, v in enumerate(p[1:], start=1):
            val = float(v)
            if val < -90:          # missing sentinel
                continue
            recs.append((pd.Timestamp(year=yr, month=m, day=1), val))
    out = pd.DataFrame(recs, columns=["centre", "dmi"]).sort_values("centre")
    out["available_from"] = out["centre"].map(_available_from)
    if verbose:
        print(f"  DMI: {len(out):,} values, "
              f"{out.centre.min():%Y-%m} .. {out.centre.max():%Y-%m}")
        print(f"       latest published: {out.centre.max():%Y-%m} = "
              f"{out.dmi.iloc[-1]:+.3f}")
    return out[["centre", "available_from", "dmi"]].reset_index(drop=True)


def point_in_time_join(days: pd.DatetimeIndex, idx: pd.DataFrame,
                       value_col: str) -> pd.DataFrame:
    """For each day, the most recent value ALREADY PUBLISHED on that day.

    `merge_asof` on `available_from` is what enforces this. Nothing anywhere
    downstream can reintroduce look-ahead, because a value simply is not
    present on days before its publication date.
    """
    left = pd.DataFrame({"date": days}).sort_values("date")
    right = (idx[["available_from", "centre", value_col]]
             .sort_values("available_from"))
    m = pd.merge_asof(left, right, left_on="date",
                      right_on="available_from", direction="backward")
    m = m.rename(columns={"centre": f"{value_col}_centre",
                          "available_from": f"{value_col}_published"})
    m[f"{value_col}_age_days"] = (m["date"] - m[f"{value_col}_published"]).dt.days
    return m.set_index("date")


def main():
    INTERIM.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    print("Fetching climate indices from the authoritative sources:")
    oni = fetch_oni()
    dmi = fetch_dmi()

    days = pd.date_range(C.FETCH_START, C.ANALYSIS_END, freq="D", name="date")
    o = point_in_time_join(days, oni, "oni")
    d = point_in_time_join(days, dmi, "dmi")
    out = o.join(d, how="outer")

    print(f"\nPoint-in-time join over {len(out):,} days")
    for col in ("oni", "dmi"):
        lag = out[f"{col}_age_days"]
        gap = (out.index.to_period("M").to_timestamp()
               - out[f"{col}_centre"]).dt.days / 30.44
        print(f"  {col.upper()}: missing {int(out[col].isna().sum())} days | "
              f"days since publication {lag.min():.0f}-{lag.max():.0f} | "
              f"centre is {gap.min():.1f}-{gap.max():.1f} months behind")

    # --- look-ahead assertion ------------------------------------------
    bad = out[out[f"oni_published"] > out.index]
    assert bad.empty, "ONI value used before its publication date"
    bad = out[out[f"dmi_published"] > out.index]
    assert bad.empty, "DMI value used before its publication date"
    print("  [PASS] no index value is ever used before it was published")

    # --- red flag 7 anchors --------------------------------------------
    print("\nRED FLAG 7 — the fabricated 2026 values")
    jas = oni[(oni.centre.dt.year == 2026) & (oni.centre.dt.month == 8)]
    jja = oni[(oni.centre.dt.year == 2026) & (oni.centre.dt.month == 7)]
    print(f"  NOAA, centred Jul 2026 (JJA): {float(jja.oni.iloc[0]):+.2f}  "
          f"<- the value the prior build carried forward")
    print(f"  NOAA, centred Aug 2026 (JAS): {float(jas.oni.iloc[0]):+.2f}  "
          f"<- the review's +2.16")
    sep = oni[(oni.centre.dt.year == 2026) & (oni.centre.dt.month == 9)]
    print(f"  NOAA, centred Sep 2026 (ASO): "
          f"{'NOT YET PUBLISHED — needs October SST' if sep.empty else sep.oni.iloc[0]}")

    print("\n  What the model actually sees during the Sept 2026 episode:")
    for day in ["2026-09-04", "2026-09-20", "2026-09-30"]:
        r = out.loc[day]
        print(f"    {day}: ONI {r.oni:+.2f} (centred "
              f"{r.oni_centre:%Y-%m}, published {r.oni_published:%Y-%m-%d}, "
              f"{int(r.oni_age_days)}d old)")
    print("  -> the newest ONI a forecaster could have had in September 2026")
    print("     is the one centred on July. That is what the model gets.")

    out.to_parquet(INTERIM / "indices_daily.parquet")
    print(f"\nsaved {INTERIM / 'indices_daily.parquet'}  {out.shape}")
    return out


if __name__ == "__main__":
    main()
