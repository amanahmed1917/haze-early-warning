"""
Step 1 deliverable — collapse hourly NEA readings to daily tables.

Produces two files, per SPEC.md §1:

  data/interim/nea_daily_region.parquet    date x region   (5 rows per day)
  data/interim/nea_daily_national.parquet  date            (1 row per day)

The region table exists ONLY to feed the Bayesian hierarchical model later.
Everything headline comes off the national table.

AGGREGATION CHOICES, and why
----------------------------
pm25_daily_mean   mean of the 24 hour-ending 1-hr values. This is the primary
                  modelling response. It is leakage-free by construction: an
                  hourly PM2.5 value is a within-hour measurement, so day t+1's
                  mean contains no day-t air. (SPEC.md §2.)

pm25_daily_max    kept for descriptive work and for the exposure story — a
                  school cares about the worst hour of the afternoon, not the
                  daily average.

psi_daily_max     max of the 24 rolling 24-hr PSI values. This is the DECISION
                  target: the advisory band a school acts on. Note it is NOT
                  leakage-free (the early-hours values still contain day t).

psi_at_hour24     the single 24-hr PSI stamped at hour-ending 24, whose window
                  lies entirely inside the day. This is the leakage-free PSI
                  variant SPEC.md §2 requires us to report alongside t+1.

National aggregation: PSI by MAX across regions (a school cancels on the worst
region, not the average), PM2.5 by MEAN across regions (the physical burden
over the island), with the max also retained.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C

RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"


def build_region_daily() -> pd.DataFrame:
    psi = pd.read_parquet(RAW / "psi_24h_long.parquet")
    pm = pd.read_parquet(RAW / "pm25_1h_long.parquet")

    pm_d = (pm.groupby(["date", "region"])["pm25_1h"]
            .agg(pm25_daily_mean="mean", pm25_daily_max="max",
                 pm25_daily_min="min", pm25_n_hours="size")
            .reset_index())

    psi_d = (psi.groupby(["date", "region"])["psi_24h"]
             .agg(psi_daily_max="max", psi_daily_mean="mean",
                  psi_n_hours="size")
             .reset_index())

    # Leakage-free end-of-day PSI: the single value whose 24-hour window lies
    # entirely inside this calendar day.
    psi_eod = (psi[psi.hour_ending == 24]
               .loc[:, ["date", "region", "psi_24h"]]
               .rename(columns={"psi_24h": "psi_at_hour24"}))

    out = (pm_d.merge(psi_d, on=["date", "region"], validate="1:1")
                .merge(psi_eod, on=["date", "region"], validate="1:1"))

    assert (out.pm25_n_hours == 24).all(), "a region-day lacks 24 PM2.5 hours"
    assert (out.psi_n_hours == 24).all(), "a region-day lacks 24 PSI hours"
    assert len(out) == C.EXPECTED_NATIONAL_DAYS * len(C.NEA_REGIONS)
    return out.drop(columns=["pm25_n_hours", "psi_n_hours"])


def build_national_daily(region_daily: pd.DataFrame) -> pd.DataFrame:
    g = region_daily.groupby("date")
    nat = pd.DataFrame({
        # decision target: worst region
        "psi_max_regional":   g["psi_daily_max"].max(),
        "psi_mean_regional":  g["psi_daily_max"].mean(),
        "psi_eod_max_regional": g["psi_at_hour24"].max(),
        # modelling response: island-wide burden
        "pm25_mean_regional": g["pm25_daily_mean"].mean(),
        "pm25_max_regional":  g["pm25_daily_mean"].max(),
        "pm25_peak_hourly":   g["pm25_daily_max"].max(),
    })
    nat["exceed_psi100"] = (nat.psi_max_regional > C.PSI_THRESHOLD_PRIMARY)
    nat["exceed_psi200"] = (nat.psi_max_regional > C.PSI_THRESHOLD_SECONDARY)
    nat["worst_region"] = (region_daily
                           .loc[region_daily.groupby("date")["psi_daily_max"]
                                .idxmax(), ["date", "region"]]
                           .set_index("date")["region"])
    assert len(nat) == C.EXPECTED_NATIONAL_DAYS
    return nat.reset_index()


def target_audit(region_daily: pd.DataFrame, national: pd.DataFrame):
    """Red flag 2 — is the PSI target actually measuring haze?

    PSI is the maximum of six sub-indices. On a clear, sunny, low-wind day
    ozone can push PSI over 100 with no smoke present at all. A model trained
    on such days is learning photochemistry, not transport.

    Rule (SPEC.md §3): an exceedance day is 'non-haze' if NO region's daily
    mean PM2.5 reached 40 ug/m3 on that day OR the day before. The day-before
    clause matters because the 24-hour PSI is a trailing average — a genuine
    smoke day can show its PM2.5 on the previous calendar day.
    """
    print(f"\n{'='*74}\nTARGET AUDIT — is PSI>100 actually measuring haze?\n{'='*74}")

    pm_by_day = (region_daily.groupby("date")["pm25_daily_mean"].max()
                 .rename("max_regional_pm25"))
    prev = pm_by_day.shift(1).rename("max_regional_pm25_prev")
    frame = pd.concat([pm_by_day, prev], axis=1)

    exc = national.set_index("date")
    exc = exc[exc.exceed_psi100].join(frame)

    non_haze = exc[(exc.max_regional_pm25 < C.NON_HAZE_PM25_CEILING) &
                   (exc.max_regional_pm25_prev < C.NON_HAZE_PM25_CEILING)]
    grey = exc[(~exc.index.isin(non_haze.index)) &
               (exc.max_regional_pm25 < C.NON_HAZE_PM25_CEILING * 1.25)]

    frac = len(non_haze) / len(exc)
    print(f"  exceedance days          : {len(exc)}")
    print(f"  non-haze (ozone) days    : {len(non_haze)}  ({frac:.1%})")
    print(f"  switch rule threshold    : {C.NON_HAZE_SWITCH_RULE:.0%}")
    verdict = ("PSI target STANDS" if frac <= C.NON_HAZE_SWITCH_RULE
               else "SWITCH to PM2.5 sub-index")
    print(f"  verdict                  : {verdict}")

    print(f"\n  the non-haze days:")
    for d, r in non_haze.iterrows():
        print(f"    {d.date()}  PSI {r.psi_max_regional:>3.0f}  "
              f"max regional PM2.5 {r.max_regional_pm25:>5.1f} "
              f"(prev day {r.max_regional_pm25_prev:>5.1f})")

    expected = set(pd.to_datetime(
        [a.expected for a in C.ANCHORS
         if a.key == "non_haze_exceedance_days"][0]))
    got = set(non_haze.index)
    status = "PASS" if got == expected else "DIFFERS"
    print(f"\n  [{status}] vs prior audit "
          f"{sorted(str(d.date()) for d in expected)}")
    if got != expected:
        print(f"    only ours : {sorted(str(d.date()) for d in got - expected)}")
        print(f"    only prior: {sorted(str(d.date()) for d in expected - got)}")

    print(f"\n  grey-zone days (PM2.5 between 40 and 50, need an hourly look): "
          f"{len(grey)}")
    for d, r in grey.iterrows():
        print(f"    {d.date()}  PSI {r.psi_max_regional:>3.0f}  "
              f"max regional PM2.5 {r.max_regional_pm25:>5.1f}")

    return non_haze.index


def episodes(national: pd.DataFrame, gap_days=C.EPISODE_GAP_DAYS):
    """Exceedance days joined into episodes.

    DEFINITION, stated explicitly because it is ambiguous in English and the
    ambiguity is worth two whole episodes.

    `gap_days` is the number of CLEAR (non-exceedance) days allowed BETWEEN two
    exceedance days for them to count as one episode. With gap_days = 3, two
    exceedance days four calendar days apart (three clear days between) are one
    episode. The join condition on consecutive dates is therefore

        date_diff <= gap_days + 1

    The alternative reading — `date_diff <= gap_days` — yields 19 episodes
    rather than 17, differing on exactly two pairs in September 2026
    (05 -> 09 and 10 -> 14, each with three clear days between). We use the
    "clear days between" reading because that is the plain meaning of a gap,
    and it reconciles with the prior audit's 17.

    This matters for validation, not just description: 91 exceedance days that
    form only 17 weather systems means our EFFECTIVE sample for the decisions
    we care about is 17, not 91. Reporting 91 as if it were 91 independent
    observations is the serial-correlation problem in its starkest form.
    """
    d = national[national.exceed_psi100]["date"].sort_values()
    grp = (d.diff().dt.days > gap_days + 1).cumsum()
    eps = d.groupby(grp).agg(start="min", end="max", days="size")
    print(f"\n{'='*74}\nEPISODES ({gap_days} clear days allowed between; "
          f"join when date_diff <= {gap_days + 1})\n{'='*74}")
    status = "PASS" if len(eps) == 17 else "CHECK"
    print(f"  [{status}] {len(eps)} episodes from {len(d)} exceedance days  "
          f"(prior audit: 17)")
    print()
    for _, r in eps.iterrows():
        print(f"    {r.start.date()} -> {r.end.date()}   {r.days:>2d} days")
    return eps


def main():
    INTERIM.mkdir(parents=True, exist_ok=True)
    region = build_region_daily()
    national = build_national_daily(region)

    region.to_parquet(INTERIM / "nea_daily_region.parquet", index=False)
    national.to_parquet(INTERIM / "nea_daily_national.parquet", index=False)

    print(f"region table   : {region.shape}  -> nea_daily_region.parquet")
    print(f"national table : {national.shape}  -> nea_daily_national.parquet")
    print(f"\nnational summary:")
    print(national[["psi_max_regional", "psi_eod_max_regional",
                    "pm25_mean_regional", "pm25_peak_hourly"]]
          .describe().T.to_string(float_format=lambda v: f"{v:9.2f}"))

    target_audit(region, national)
    episodes(national)

    # How much does the leakage-free PSI variant differ from the daily max?
    n_a = int((national.psi_max_regional > 100).sum())
    n_b = int((national.psi_eod_max_regional > 100).sum())
    print(f"\n{'='*74}\nLEAKAGE-FREE PSI VARIANT\n{'='*74}")
    print(f"  exceedances using daily MAX of rolling 24-hr PSI : {n_a}")
    print(f"  exceedances using END-OF-DAY 24-hr PSI only      : {n_b}")
    print(f"  the daily max is the more conservative advisory trigger, and the")
    print(f"  one a school would actually act on; the end-of-day value is the")
    print(f"  leakage-free comparator for scoring t+1.")


if __name__ == "__main__":
    main()
