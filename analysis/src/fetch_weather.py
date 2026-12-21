"""
Step 3 — weather from the ERA5 reanalysis, via Open-Meteo's archive API.

WHY REANALYSIS AT ALL
---------------------
Singapore's own open weather data has no usable historical wind-DIRECTION
series: the NEA daily weather dataset stops in 2017 and its wind-direction
column is empty, and the real-time API keeps no archive. Wind direction is the
single most important transport variable in this project, so that gap would
have been fatal.

ERA5 fills it. It is ECMWF's reanalysis: every available observation — surface
stations, radiosondes, aircraft, satellites — assimilated into a physics-based
atmospheric model to produce a consistent, gap-free hourly record on a global
grid. Free, no key, back to 1940. This is a deliberate sourcing decision and
belongs in the report as one, not as a workaround.

WHAT WE PULL, AND WHERE
-----------------------
FIVE points, not one (red flag 4 — the prior pull had Singapore only):

    singapore        the receptor
    riau             \
    s_sumatra         |  the four source-corridor centroids, so we can ask
    w_kalimantan      |  whether the wind AT THE FIRES pointed at us
    cs_kalimantan    /

Both 10 m AND 100 m wind (the prior pull recorded that the archive offered only
10 m, which is wrong). Surface wind is slowed and turned by friction; the 100 m
field sits closer to the layer that actually carries smoke hundreds of
kilometres. We keep both and let validation choose.

Also boundary-layer height — the depth of air the pollution gets mixed through.
A fixed amount of smoke in a 300 m boundary layer is far worse at nose height
than the same smoke in a 1,200 m one, so this is a genuine dilution term and
almost nobody includes it.

TIME ZONE
---------
We request `timezone=GMT` and convert to Singapore time ourselves, so the whole
project — air quality, fires, weather — sits on ONE timeline (SGT calendar
days). Verified independently by the diurnal cycle: temperature and
boundary-layer height both peak near 06:00 on the returned stamps, which is
14:00 Singapore time. If the stamps were already local, the peak would sit
absurdly at 06:00 in the morning.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C
from transport import daily_vector_mean

RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def _get_with_backoff(sess, params, tries=7, base=8.0):
    """Open-Meteo's free tier is rate limited by request WEIGHT, not by request
    count: roughly variables x locations x days. A five-point, eight-variable,
    full-year request is heavy enough to trip the limit after a couple of
    calls, which is what a first attempt at this did (HTTP 429 on the third
    year). We therefore request one point-year at a time and back off on 429
    rather than hammering a shared free service."""
    for attempt in range(tries):
        r = sess.get(ARCHIVE_URL, params=params, timeout=600)
        if r.status_code != 429:
            r.raise_for_status()
            return r
        wait = base * (2 ** attempt)
        print(f"      429 rate limited, waiting {wait:.0f}s "
              f"(attempt {attempt + 1}/{tries})", flush=True)
        time.sleep(wait)
    raise RuntimeError("Open-Meteo still rate limiting after retries")


def fetch_points(start: str, end: str, verbose=True) -> pd.DataFrame:
    """Hourly ERA5 for all five points, in UTC, as one long frame.

    Fetched one point-year at a time and cached per chunk, so a rate-limit or
    a dropped connection costs one chunk rather than the whole pull.
    """
    chunks_dir = RAW / "era5_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    sess = requests.Session()
    sess.headers.update({"User-Agent": "IS630-academic-project"})

    names = list(C.WEATHER_POINTS)
    years = list(range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1))
    jobs = [(nm, y) for nm in names for y in years]

    frames = []
    for i, (nm, y) in enumerate(jobs, 1):
        y0 = max(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(start))
        y1 = min(pd.Timestamp(f"{y}-12-31"), pd.Timestamp(end))
        cache = chunks_dir / f"{nm}_{y}.parquet"

        if cache.exists():
            frames.append(pd.read_parquet(cache))
            if verbose:
                print(f"    [{i:>3d}/{len(jobs)}] {nm:<14}{y}  (cached)",
                      flush=True)
            continue

        lat, lon = C.WEATHER_POINTS[nm]
        params = {
            "latitude": lat, "longitude": lon,
            "start_date": y0.strftime("%Y-%m-%d"),
            "end_date": y1.strftime("%Y-%m-%d"),
            "hourly": ",".join(C.WEATHER_HOURLY_VARS),
            "timezone": "GMT", "wind_speed_unit": "ms",
        }
        r = _get_with_backoff(sess, params)
        loc = r.json()
        if "hourly" not in loc:
            raise RuntimeError(f"no hourly block for {nm} {y}: "
                               f"{str(loc)[:200]}")
        df = pd.DataFrame(loc["hourly"])
        df["time_utc"] = pd.to_datetime(df.pop("time"))
        df["point"] = nm
        df.to_parquet(cache, index=False)
        frames.append(df)
        if verbose:
            print(f"    [{i:>3d}/{len(jobs)}] {nm:<14}{y}  "
                  f"{len(df):,} hours", flush=True)
        time.sleep(2.0)

    out = pd.concat(frames, ignore_index=True)
    if verbose:
        print(f"    fetched {len(out):,} point-hours "
              f"({out.point.nunique()} points)")
    return out


def verify_gmt(hourly: pd.DataFrame):
    """Confirm the returned stamps are UTC, not local, from the diurnal cycle.

    Over the equator the daily temperature maximum sits near 14:00 LOCAL and
    the boundary layer is deepest in the early afternoon. Singapore is UTC+8.
    So on UTC stamps both peaks must land near 06:00. If the API had silently
    returned local time they would land near 14:00.
    """
    sg = hourly[hourly.point == "singapore"].copy()
    sg["hour_utc"] = sg.time_utc.dt.hour
    t = sg.groupby("hour_utc")["temperature_2m"].mean()
    b = sg.groupby("hour_utc")["boundary_layer_height"].mean()
    th, bh = int(t.idxmax()), int(b.idxmax())
    print(f"  mean temperature peaks at {th:02d}:00 on returned stamps "
          f"-> {(th + 8) % 24:02d}:00 SGT")
    print(f"  mean boundary layer peaks at {bh:02d}:00 -> "
          f"{(bh + 8) % 24:02d}:00 SGT")
    ok = (4 <= th <= 8) and (3 <= bh <= 9)
    print(f"  [{'PASS' if ok else 'FAIL'}] stamps are GMT/UTC as requested "
          f"(an afternoon peak in SGT, not in UTC)")
    if not ok:
        raise AssertionError("diurnal cycle does not confirm UTC stamps — "
                             "do NOT proceed until the timezone is resolved")


def daily_for_point(h: pd.DataFrame, point: str) -> pd.DataFrame:
    """Collapse one point's hourly record to SGT calendar days."""
    d = h[h.point == point].copy()
    d["time_local"] = d["time_utc"] + pd.Timedelta(hours=8)

    parts = []
    for lvl in ("10m", "100m"):
        vm = daily_vector_mean(d, f"wind_speed_{lvl}",
                               f"wind_direction_{lvl}", "time_local")
        vm = vm.rename(columns={
            "wind_speed_resultant":     f"wind_speed_{lvl}",
            "wind_direction_resultant": f"wind_dir_{lvl}",
            "wind_speed_scalar":        f"wind_speed_scalar_{lvl}",
            "wind_steadiness":          f"wind_steadiness_{lvl}",
        }).drop(columns=["n_hours"])
        parts.append(vm)

    d["date"] = d["time_local"].dt.normalize()
    scal = d.groupby("date").agg(
        temp_mean=("temperature_2m", "mean"),
        temp_max=("temperature_2m", "max"),
        rh_mean=("relative_humidity_2m", "mean"),
        rh_min=("relative_humidity_2m", "min"),
        precip_sum=("precipitation", "sum"),
        precip_hours=("precipitation", lambda s: int((s > 0.1).sum())),
        blh_mean=("boundary_layer_height", "mean"),
        blh_max=("boundary_layer_height", "max"),
        blh_min=("boundary_layer_height", "min"),
        n_hours=("temperature_2m", "size"),
    )
    out = pd.concat(parts + [scal], axis=1)
    out.columns = [f"{c}_{point}" if point != "singapore" else c
                   for c in out.columns]
    return out


def main(start=C.FETCH_START, end=C.ANALYSIS_END):
    INTERIM.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

    cache = RAW / "era5_hourly.parquet"
    if cache.exists():
        print(f"Loading cached hourly ERA5 ({cache.name})")
        hourly = pd.read_parquet(cache)
    else:
        print(f"Fetching ERA5 hourly for {len(C.WEATHER_POINTS)} points, "
              f"{start} .. {end}")
        # One extra day at each end so the UTC->SGT shift cannot clip the
        # first or last local day.
        hourly = fetch_points(
            (pd.Timestamp(start) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
        hourly.to_parquet(cache, index=False)
        print(f"  cached -> {cache}")

    print("\nTimezone verification:")
    verify_gmt(hourly)

    print("\nCollapsing to SGT daily, per point:")
    frames = [daily_for_point(hourly, p) for p in C.WEATHER_POINTS]
    daily = pd.concat(frames, axis=1)
    daily = daily.loc[start:end]

    # Every day must carry a full 24 hours at every point.
    nh = [c for c in daily.columns if c.startswith("n_hours")]
    bad = daily[nh].ne(24).any(axis=1)
    print(f"  {len(daily):,} days, {daily.shape[1]} columns")
    print(f"  days without 24 hours at every point: {int(bad.sum())}")
    if bad.any():
        print(daily.loc[bad, nh].head(10).to_string())
    daily = daily.drop(columns=nh)

    exp = len(pd.date_range(start, end, freq="D"))
    assert len(daily) == exp, f"{len(daily)} days, expected {exp}"
    assert daily.index.is_monotonic_increasing and daily.index.is_unique

    daily.to_parquet(INTERIM / "weather_daily.parquet")
    print(f"\nsaved {INTERIM / 'weather_daily.parquet'}  {daily.shape}")
    print(f"  missing values: {int(daily.isna().sum().sum()):,}")
    return daily


if __name__ == "__main__":
    main()
