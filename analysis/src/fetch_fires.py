"""
Step 2 — fetch NASA FIRMS active-fire detections for the Indonesian source
boxes.

SOURCE DECISION
---------------
We use the FIRMS **country-level yearly archive**:

    firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{year}/
        viirs-snpp_{year}_Indonesia.csv

rather than the date-range API, for three reasons:

  1. No key, no rate limit, one request per year instead of ~457.
  2. It is the standard-processing archive — the reprocessed, quality-controlled
     product — not the near-real-time feed. Consistent across the whole record.
  3. It carries the `type` column, which the near-real-time feed does not.

On (3): `type` is NASA's own classification of each detection —
     0 presumed vegetation fire
     1 active volcano
     2 other static land source (gas flares, industry)
     3 offshore
Indonesia has ~130 active volcanoes and a lot of gas flaring, both of which
produce persistent thermal anomalies that are NOT land-clearing fires and have
no business in a haze model. The prior pipeline had to approximate this with a
hand-built location filter because its source lacked the column. Using NASA's
own classification is both more accurate and, more importantly, applied
identically to every year.

COVERAGE GAP: the yearly archive is finalised annually and stops at 2025.
2026 — our holdout — needs the date-range API and a MAP_KEY. See fetch_fires_2026.

TIME ZONE — the part that silently shifts a day
-----------------------------------------------
FIRMS `acq_date` / `acq_time` are **UTC**. Our response variable lives on the
Singapore calendar (UTC+8). We convert and assign each detection to its
SINGAPORE local date.

This is not cosmetic. VIIRS S-NPP crosses the equator about 01:30 and 13:30
local solar time. Over Sumatra (UTC+7) that is roughly 06:30 UTC for the day
pass and 18:30 UTC for the night pass. Converted to Singapore time, the day
pass lands at ~14:30 on the same date, but the night pass lands at ~02:30 on
the FOLLOWING Singapore date. Assigning on raw UTC date would split a single
night's burning across two different days in a way that depends on the
satellite's orbit rather than on anything physical.

We use the Singapore date because that is the timeline the response lives on,
and we keep the day/night flag so the choice can be tested rather than assumed.

SATELLITE OUTAGE
----------------
S-NPP suffered an outage from 2022-07-27 to 2022-08-10. Those dates must come
through as MISSING, not as zero fires. Zero is a claim that nothing burned;
missing is the truth, which is that we could not see. The difference matters
because a run of fake zeros in the middle of a dry season drags the fire
coefficient toward nothing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C

RAW = ROOT / "data" / "raw" / "firms"
INTERIM = ROOT / "data" / "interim"

ARCHIVE = ("https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/"
           "{year}/viirs-snpp_{year}_Indonesia.csv")

# FIRMS `type` codes we keep. 0 only: presumed vegetation fire.
FIRE_TYPE_VEGETATION = 0
TYPE_LABELS = {0: "vegetation fire", 1: "active volcano",
               2: "other static land source", 3: "offshore"}


def download_year(year: int, force=False) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / f"viirs-snpp_{year}_Indonesia.csv"
    if dest.exists() and not force and dest.stat().st_size > 1000:
        return dest
    url = ARCHIVE.format(year=year)
    with requests.get(url, stream=True, timeout=600,
                      headers={"User-Agent": "IS630-academic-project"}) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


def load_year(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        usecols=["latitude", "longitude", "acq_date", "acq_time",
                 "satellite", "instrument", "confidence", "frp",
                 "daynight", "type"],
        dtype={"confidence": "string", "satellite": "string",
               "instrument": "string", "daynight": "string"},
    )
    # acq_time is HHMM as an integer, e.g. 412 -> 04:12, 1830 -> 18:30
    t = df["acq_time"].astype(int)
    utc = (pd.to_datetime(df["acq_date"], format="%Y-%m-%d")
           + pd.to_timedelta(t // 100, unit="h")
           + pd.to_timedelta(t % 100, unit="m"))
    df["acq_utc"] = utc
    df["acq_sgt"] = utc + pd.Timedelta(hours=8)
    df["date"] = df["acq_sgt"].dt.normalize()
    return df.drop(columns=["acq_date", "acq_time"])


def assign_box(df: pd.DataFrame) -> pd.DataFrame:
    """Tag each detection with its source box, or NaN if outside all of them.

    Boxes do not overlap by construction (checked below), so a detection
    belongs to at most one.
    """
    df = df.copy()
    df["box"] = pd.NA
    for b in C.SOURCE_BOXES:
        # Half-open on both axes: a detection exactly on a shared edge belongs
        # to exactly one box, never two.
        m = ((df.latitude >= b.lat_min) & (df.latitude < b.lat_max)
             & (df.longitude >= b.lon_min) & (df.longitude < b.lon_max))
        clash = m & df["box"].notna()
        if clash.any():
            raise AssertionError(
                f"{int(clash.sum())} detections fall in more than one source "
                f"box — the boxes in config.py overlap and the counts would "
                f"be double-counted."
            )
        df.loc[m, "box"] = b.key
    return df


def summarise_filters(df: pd.DataFrame, year: int):
    n = len(df)
    tc = df["type"].value_counts().sort_index()
    cc = df["confidence"].value_counts()
    inbox = df["box"].notna().sum()
    print(f"  {year}: {n:>8,} detections in Indonesia | "
          f"type " + " ".join(f"{k}:{v:,}" for k, v in tc.items())
          + f" | conf " + " ".join(f"{k}:{v:,}" for k, v in cc.items())
          + f" | in our boxes {inbox:,} ({inbox/n:.1%})")


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Daily per-box aggregation, after filtering."""
    keep = (
        (df["type"] == FIRE_TYPE_VEGETATION)
        & (df["confidence"].isin(C.FIRE_CONFIDENCE_KEEP))
        & (df["box"].notna())
    )
    f = df.loc[keep]
    g = (f.groupby(["date", "box"])
           .agg(fire_count=("frp", "size"),
                frp_sum=("frp", "sum"),
                frp_mean=("frp", "mean"),
                frp_max=("frp", "max"),
                n_day=("daynight", lambda s: int((s == "D").sum())),
                n_night=("daynight", lambda s: int((s == "N").sum())))
           .reset_index())
    return g


def to_wide(daily: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """One row per date, one fire_count/frp_sum column per box.

    Dates with no detection in a box are genuine zeros (the satellite looked
    and saw nothing), so we fill with 0 here — and then re-blank the outage
    window, where the satellite did NOT look.
    """
    idx = pd.date_range(start, end, freq="D", name="date")
    out = pd.DataFrame(index=idx)
    for b in C.SOURCE_BOX_KEYS:
        sub = daily[daily.box == b].set_index("date")
        out[f"fire_count_{b}"] = sub["fire_count"].reindex(idx).fillna(0.0)
        out[f"frp_sum_{b}"] = sub["frp_sum"].reindex(idx).fillna(0.0)
    out["fire_count_total"] = out[[f"fire_count_{b}"
                                   for b in C.SOURCE_BOX_KEYS]].sum(axis=1)
    out["frp_sum_total"] = out[[f"frp_sum_{b}"
                                for b in C.SOURCE_BOX_KEYS]].sum(axis=1)
    return out


def pass_composition(df: pd.DataFrame) -> pd.DataFrame:
    """INDONESIA-WIDE detections per Singapore day, split by satellite pass.

    Computed BEFORE any box or type filtering, and that is the whole point.
    Inside our four boxes a zero is ambiguous — it could mean the satellite saw
    nothing, or that nothing burned there. Across all of Indonesia, on a land
    area of 1.9 million km2 spanning 46 degrees of longitude, a true zero does
    not happen. Indonesia-wide zero means the instrument did not report.
    """
    return (df.assign(_d=(df.daynight == "D").astype(int),
                      _n=(df.daynight == "N").astype(int))
              .groupby("date")[["_d", "_n"]].sum()
              .rename(columns={"_d": "n_pass_day", "_n": "n_pass_night"}))


def classify_observation(passes: pd.DataFrame, index) -> pd.Series:
    """Per-day observation quality, derived from the data rather than declared.

        observed       both passes reported
        partial_day    day pass only   — night pass missing, counts are low
        partial_night  night pass only — day pass missing, counts are low
        outage         nothing anywhere in Indonesia

    VIIRS S-NPP crosses twice a day, so a normal Singapore day carries both an
    N and a D contribution. One missing means a systematic undercount on that
    day, which is not the same thing as a low fire day and must not be modelled
    as one.
    """
    p = passes.reindex(index).fillna(0)
    total = p.n_pass_day + p.n_pass_night
    out = pd.Series("observed", index=index, dtype="object")
    out[(p.n_pass_night == 0) & (total > 0)] = "partial_day"
    out[(p.n_pass_day == 0) & (total > 0)] = "partial_night"
    out[total == 0] = "outage"
    return out


def blank_unobserved(wide: pd.DataFrame, quality: pd.Series) -> pd.DataFrame:
    """Outage and partial days -> NaN, never 0.

    Zero is a measurement: the satellite looked and nothing was burning.
    NaN is the truth when it did not look, or looked only once. Writing zeros
    into an outage puts a run of confident "nothing burned" into the middle of
    a dry season and drags the fire coefficient toward nothing.

    We blank partial days as well as full outages. The cost is small and
    measured: of the 71 affected days NONE is an exceedance day, so no event is
    lost. The alternative — keeping a known undercount — biases the fire
    coefficient downward on exactly the days we care about.
    """
    out = wide.copy()
    cols = [c for c in out.columns if c.startswith(("fire_count", "frp_"))]
    bad = quality.ne("observed").reindex(out.index, fill_value=False)
    out.loc[bad, cols] = np.nan
    out["obs_quality"] = quality.reindex(out.index)
    out["fire_observed"] = ~bad

    vc = quality.reindex(out.index).value_counts()
    print(f"  observation quality over {len(out):,} days:")
    for k in ["observed", "partial_day", "partial_night", "outage"]:
        if k in vc:
            print(f"    {k:<14}{vc[k]:>5,}")
    print(f"  blanked (not 'observed'): {int(bad.sum()):,} days")

    # The known 2022 outage is now a TEST of the detector, not an input to it.
    # Skip the check when the window lies outside this frame's index — an
    # all-True over an empty selection is a vacuous PASS, which is worse than
    # no check at all because it looks like evidence.
    for a, b in C.FIRE_OUTAGE_WINDOWS:
        m = (out.index >= a) & (out.index <= b)
        if not m.any():
            print(f"  [n/a ] documented outage {a} .. {b} lies outside this "
                  f"date range — not a valid check here")
            continue
        caught = bool(bad[m].all())
        print(f"  [{'PASS' if caught else 'FAIL'}] detector independently "
              f"found the documented S-NPP outage {a} .. {b} "
              f"({int(m.sum())} days checked)")

    runs = []
    g = (bad != bad.shift()).cumsum()
    for _, ix in bad.groupby(g).groups.items():
        if bad.loc[ix].iloc[0]:
            runs.append((ix.min(), ix.max(), len(ix)))
    runs.sort(key=lambda r: -r[2])
    print(f"  longest blanked runs:")
    for a, b, n in runs[:8]:
        print(f"    {a.date()} .. {b.date()}   {n:>2d} day(s)")
    return out


def main(years=range(2013, 2026), verbose=True):
    INTERIM.mkdir(parents=True, exist_ok=True)

    print("Downloading FIRMS Indonesia yearly archives (VIIRS S-NPP)...")
    frames, passes = [], []
    for y in years:
        p = download_year(y)
        df = load_year(p)
        # Pass composition is Indonesia-wide and must be computed BEFORE the
        # box filter, otherwise a quiet corridor looks like a dead satellite.
        passes.append(pass_composition(df))
        df = assign_box(df)
        if verbose:
            summarise_filters(df, y)
        frames.append(aggregate(df))

    daily = pd.concat(frames, ignore_index=True)
    daily = daily.groupby(["date", "box"], as_index=False).sum(numeric_only=True)
    allpass = pd.concat(passes).groupby(level=0).sum()

    wide = to_wide(daily, C.FETCH_START, "2025-12-31")
    quality = classify_observation(allpass, wide.index)
    print("\nObservation quality (data-driven, not declared):")
    wide = blank_unobserved(wide, quality)

    wide.to_parquet(INTERIM / "fires_daily_2013_2025.parquet")
    print(f"\nsaved {INTERIM / 'fires_daily_2013_2025.parquet'}  {wide.shape}")
    return wide


if __name__ == "__main__":
    main()
