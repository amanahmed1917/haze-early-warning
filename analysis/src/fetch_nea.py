"""
Step 1 — fetch NEA air quality from data.gov.sg.

SOURCE DECISION (important, document this in the report)
--------------------------------------------------------
There are two ways to get NEA air quality from data.gov.sg and they are NOT
equivalent:

  (a) The real-time API, api.data.gov.sg/v1/environment/{psi,pm25}?date=...
      Probed on 27 Oct 2026: returns 500 for every date before ~late May 2016,
      and is patchy even after that (some 2016 days return 0 items, others 8
      or 19 of an expected 24). It is a live-status endpoint with a short
      retention window, not an archive.

      Using it would have silently lost 2015 — which holds 46 of the 91
      exceedance days and ALL SIX of the days above PSI 200. The project would
      have been built on a record missing its most important events.

  (b) The curated historical datasets, served through the datastore API.
      Coverage 2014-04-01 to 2026-09-30, 109,584 rows each = 4,566 days x 24
      hours, exactly our analysis window.

We use (b). This is a deliberate sourcing decision, not a convenience.

      Historical 24-hr PSI    d_b4cf557f8750260d229c49fd768e11ed
      Historical 1-hr PM2.5   d_6c0d5fc34838b12472475fdb73c0af29

Note the asymmetry, which matters for the leakage argument in SPEC.md §2:
the PSI series is a 24-HOUR ROLLING value reported hourly, while the PM2.5
series is a 1-HOUR value. The daily mean of the PM2.5 series therefore
contains no data from the previous day; the PSI series does.

DATE PARSING — the trap
-----------------------
Timestamps arrive as the string '1/4/2014 1:00'. That is 1 April 2014 in
day-first order. Python and pandas both default to MONTH-first, which would
read it as 4 January 2014 — a silent corruption that shifts most of the record
and would not raise a single error. We parse with an explicit format and then
assert that the parsed range matches the publisher's stated coverage.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
import config as C

DATASTORE = "https://data.gov.sg/api/action/datastore_search"

DATASETS = {
    "psi_24h":  ("d_b4cf557f8750260d229c49fd768e11ed", "24hr_psi"),
    "pm25_1h":  ("d_6c0d5fc34838b12472475fdb73c0af29", "1hr_pm25"),
}

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
PAGE = 25_000


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "IS630-academic-project"})
    return s


def fetch_dataset(resource_id: str, session=None, page=PAGE, verbose=True):
    """Page through a data.gov.sg datastore resource and return every row.

    We sort by the surrogate key `_id` so pagination is stable. An API that
    returns rows in an unstable order will silently duplicate some and drop
    others across pages, and the row count alone will not reveal it — so we
    check for duplicate `_id` values explicitly afterwards.
    """
    s = session or _session()
    first = s.get(DATASTORE,
                  params={"resource_id": resource_id, "limit": 1},
                  timeout=60).json()["result"]
    total = int(first["total"])
    if verbose:
        print(f"    total rows reported: {total:,}")

    frames, offset = [], 0
    while offset < total:
        r = s.get(DATASTORE,
                  params={"resource_id": resource_id, "limit": page,
                          "offset": offset, "sort": "_id asc"},
                  timeout=180).json()["result"]
        recs = r["records"]
        if not recs:
            break
        frames.append(pd.DataFrame(recs))
        offset += len(recs)
        if verbose:
            print(f"    {offset:>7,} / {total:,}", end="\r", flush=True)
        time.sleep(0.2)

    df = pd.concat(frames, ignore_index=True)
    if verbose:
        print(f"    {len(df):>7,} / {total:,}   done")

    # Pagination integrity. These are cheap and catch a whole class of silent
    # data-loss bugs that a row-count check alone would pass.
    assert len(df) == total, f"row count {len(df)} != reported total {total}"
    assert df["_id"].is_unique, "duplicate _id values — pagination was unstable"
    assert df["_id"].astype(int).is_monotonic_increasing, "_id not sorted"
    return df


# ---------------------------------------------------------------------------
# Known source defects.
#
# Every entry here is a SINGLE raw string that NEA published malformed, mapped
# to its repaired value, with the evidence for the repair written down. Nothing
# is repaired by inference or by a silent `errors="coerce"`, and the parser
# asserts that each listed defect was actually found — so if NEA fixes the
# source upstream, this file fails loudly instead of carrying a stale patch.
#
# Repairs are keyed by the surrogate key `_id`, NOT by the raw string. This is
# deliberate and it matters: three of the four malformed stamps below read
# '7/3/2016 0:00', '24/4/2018 0:00' and '16/8/2018 2:00', and every one of
# those strings is ALSO a legitimate stamp elsewhere in the same file. A
# string-keyed replacement would silently corrupt the good rows.
#
# Each entry carries the value we expect to find, so the repair is verified
# before it is applied. If NEA corrects the source upstream, the expectation
# fails loudly rather than a stale patch being applied to good data.
#
# Both datasets are produced by the same NEA pipeline and carry IDENTICAL
# defects at identical _ids, verified independently — so one table serves both.
#
# Every repair is determined by POSITION in the _id-ordered series (the gap the
# row must fill), and confirmed by value continuity with its neighbours. None
# is inferred from the malformed string itself.
#
#   _id 16956  ...11:00, [bad], 13:00...            -> the 12:00 slot
#   _id 17616  ...3 Apr 23:00, [bad], 4 Apr 1:00... -> the 4 Apr 00:00 slot
#   _id 35640  ...24 Apr 23:00, [bad], 25 Apr 1:00..-> the 25 Apr 00:00 slot
#   _id 38355  ...2:00, [bad], 4:00...              -> the 3:00 slot
#
# Note _id 38355: the duplicate and the gap fall on the SAME day, so that day
# still has 24 rows. A row-count check passes it. Only a per-day check that the
# hour set is exactly {1..24} catches it.
TIMESTAMP_REPAIRS = {
    16956: ("7/3/2016 0:00",         "7/3/2016 12:00"),
    17616: ("2016-04-04 010:00:00",  "4/4/2016 0:00"),
    35640: ("24/4/2018 0:00",        "25/4/2018 0:00"),
    38355: ("16/8/2018 2:00",        "16/8/2018 3:00"),
}


def parse_timestamps(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    """Parse the day-first timestamp column and verify the hour convention.

    Returns the frame with a tz-naive `timestamp` column in Singapore local
    time, plus `date` and `hour`.
    """
    if "_id" not in df.columns:
        raise ValueError("parse_timestamps needs the `_id` column: repairs are "
                         "keyed by _id, never by the raw timestamp string.")

    work = df.set_index(df["_id"].astype(int))
    raw = work[ts_col].astype(str).str.strip()

    applied = 0
    for _id, (expected, repaired) in TIMESTAMP_REPAIRS.items():
        if _id not in raw.index:
            raise AssertionError(f"repair target _id {_id} not present")
        found = raw.loc[_id]
        if found != expected:
            raise AssertionError(
                f"_id {_id}: expected malformed value {expected!r} but found "
                f"{found!r}. The source may have been corrected upstream — "
                f"re-verify this row's position before changing the repair."
            )
        raw.loc[_id] = repaired
        applied += 1
    raw = raw.reset_index(drop=True)

    # Explicit day-first format. We do NOT fall back to pandas' inference:
    # inference would succeed on most rows and quietly mis-order the rest.
    ts = pd.to_datetime(raw, format="%d/%m/%Y %H:%M", errors="coerce")

    n_bad = int(ts.isna().sum())
    if n_bad:
        bad = raw[ts.isna()].head(5).tolist()
        raise ValueError(
            f"{n_bad} timestamps failed the %d/%m/%Y %H:%M format. "
            f"Examples: {bad}. Do NOT 'fix' this by letting pandas infer the "
            f"format — resolve the real format first, and if it is a genuine "
            f"source defect add it to KNOWN_TIMESTAMP_REPAIRS with evidence."
        )
    print(f"    applied {applied} verified timestamp repairs "
          f"(_ids {sorted(TIMESTAMP_REPAIRS)})")

    # ---------------------------------------------------------------
    # HOUR-ENDING CONVENTION — the off-by-one that silently shifts 1/24
    # of every day's data if you get it wrong.
    #
    # Evidence, from the parsed record itself:
    #   first stamp  2014-04-01 01:00
    #   last  stamp  2026-10-01 00:00
    #   count        109,584 = 4,566 days x 24
    #
    # Under hour-BEGINNING a record covering 1 Apr 2014 to 30 Sep 2026
    # would start at 00:00 and end at 23:00. It does not. It starts at
    # 01:00 and ends at 00:00 of the following day, which is the
    # signature of hours labelled 1..24 where the stamp marks the END of
    # the averaging period. The publisher's own coverageEnd
    # (2026-09-30T23:59:59+08:00) agrees: our final stamp of
    # 2026-10-01 00:00 is hour 24 of 30 September, not hour 0 of
    # 1 October.
    #
    # Corroborated independently: the 19 Oct 2015 west-region peak of
    # 471 ug/m3 sits at stamp 23:00, matching contemporaneous news
    # reports of "471 at 11pm".
    #
    # Therefore the calendar day a reading belongs to is the day of
    # (stamp - 1 hour), NOT the day of the stamp. A naive
    # `timestamp.normalize()` pushes every midnight stamp into the
    # following day.
    shifted = ts - pd.Timedelta(hours=1)

    out = df.copy()
    out["timestamp"] = ts                      # original hour-ending stamp
    out["date"] = shifted.dt.normalize()       # calendar day it belongs to
    out["hour_ending"] = shifted.dt.hour + 1   # 1..24
    return out.drop(columns=[ts_col, "_id"], errors="ignore")


def assert_calendar_integrity(parsed: pd.DataFrame, label: str = ""):
    """Every analysis day must carry exactly 24 hour-ending slots, and the
    day range must match the publisher's stated coverage. These checks are
    what turn 'the row count looks right' into 'the calendar is right' —
    a broken stamp, a duplicate and a gap can cancel out in a row count."""
    dates = parsed["date"]
    n_days = dates.nunique()
    per_day = parsed.groupby("date").size()
    hours = sorted(parsed["hour_ending"].unique())

    problems = []
    if n_days != C.EXPECTED_NATIONAL_DAYS:
        problems.append(f"{n_days} distinct days, expected "
                        f"{C.EXPECTED_NATIONAL_DAYS}")
    if not (per_day == 24).all():
        bad = per_day[per_day != 24]
        problems.append(f"{len(bad)} days without exactly 24 hours: "
                        f"{bad.head(10).to_dict()}")
    if hours != list(range(1, 25)):
        problems.append(f"hour_ending values are {hours}, expected 1..24")

    # The check a row count cannot do. A duplicated hour paired with a missing
    # hour ON THE SAME DAY leaves the count at 24 and the global hour set at
    # 1..24, and still corrupts that day's mean. _id 38355 is exactly this.
    hour_sets = parsed.groupby("date")["hour_ending"].apply(
        lambda h: tuple(sorted(h))
    )
    full = tuple(range(1, 25))
    broken = hour_sets[hour_sets != full]
    if len(broken):
        problems.append(
            f"{len(broken)} days whose hour set is not exactly 1..24 "
            f"(duplicated and/or missing hours): "
            f"{ {str(k.date()): v for k, v in broken.head(5).items()} }"
        )

    # No duplicated stamps anywhere.
    if parsed["timestamp"].duplicated().any():
        d = parsed.loc[parsed["timestamp"].duplicated(keep=False), "timestamp"]
        problems.append(f"{d.nunique()} duplicated timestamps, e.g. "
                        f"{sorted(d.unique())[:5]}")
    if str(dates.min().date()) != C.ANALYSIS_START:
        problems.append(f"first day {dates.min().date()} != {C.ANALYSIS_START}")
    if str(dates.max().date()) != C.ANALYSIS_END:
        problems.append(f"last day {dates.max().date()} != {C.ANALYSIS_END}")

    if problems:
        raise AssertionError(f"[{label}] calendar integrity failed:\n  - "
                             + "\n  - ".join(problems))
    print(f"    calendar OK: {n_days:,} days x 24 hour-ending slots, "
          f"{dates.min().date()} to {dates.max().date()}")


def tidy(df: pd.DataFrame, value_name: str) -> pd.DataFrame:
    """Wide (one column per region) -> long (one row per timestamp x region).

    Values arrive as strings and may be blank. We coerce to numeric and keep
    NaN as NaN. Never fill here — missingness is evidence and Step 5 audits it.
    """
    long = df.melt(
        id_vars=["timestamp", "date", "hour_ending"],
        value_vars=C.NEA_REGIONS,
        var_name="region",
        value_name=value_name,
    )
    long[value_name] = pd.to_numeric(
        long[value_name].astype(str).str.strip().replace({"": None, "-": None,
                                                          "NA": None, "nan": None}),
        errors="coerce",
    )
    return long.sort_values(["timestamp", "region"]).reset_index(drop=True)


def main(verbose=True):
    RAW.mkdir(parents=True, exist_ok=True)
    s = _session()
    out = {}

    for key, (rid, ts_col) in DATASETS.items():
        if verbose:
            print(f"\n[{key}]  resource {rid}")
        raw = fetch_dataset(rid, session=s, verbose=verbose)
        raw.to_parquet(RAW / f"{key}_raw.parquet", index=False)

        parsed = parse_timestamps(raw, ts_col)
        if verbose:
            print(f"    stamp range : {parsed['timestamp'].min()} "
                  f"-> {parsed['timestamp'].max()}")
        assert_calendar_integrity(parsed, label=key)

        value_name = "psi_24h" if key == "psi_24h" else "pm25_1h"
        long = tidy(parsed, value_name)
        long.to_parquet(RAW / f"{key}_long.parquet", index=False)

        if verbose:
            n_miss = int(long[value_name].isna().sum())
            print(f"    missing values: {n_miss:,} / {len(long):,} "
                  f"({n_miss/len(long):.3%})")
            print(f"    saved {RAW / f'{key}_long.parquet'}")
        out[key] = long

    return out


if __name__ == "__main__":
    main()
