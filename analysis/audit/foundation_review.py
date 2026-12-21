"""
Pre-Step-5 foundation review.

Not a re-run of earlier checks. These are seven questions nothing so far has
asked, each chosen because a wrong answer would invalidate work downstream
rather than show up as an error.

  R1  Is there a discontinuity in the 24-hr PSI series at the 2016 reporting
      change? If so, the target is not one thing across the record.
  R2  Does the satellite's night pass bias our fire DATE assignment? This
      directly biases Step 5's lag estimates, which is the next thing we do.
  R3  The regression response is a spatial MEAN of PM2.5; the decision target
      is a spatial MAX of PSI. Are we modelling the thing we decide on?
  R4  Does the NRT fire product differ from SP in CONFIDENCE composition? A
      shift there is a seam artefact the count-level check could not see.
  R5  Is the fire confidence filter stable across the record, or does it
      remove a changing share?
  R6  Are 10 m and 100 m wind genuinely different fields, or did we fetch the
      same thing twice?
  R7  How much of the ERA5 record is preliminary (ERA5T) and subject to
      revision?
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
I = ROOT / "data" / "interim"
P = ROOT / "data" / "processed"
pd.set_option("display.width", 220)
ISSUES = []


def flag(level, title, detail):
    ISSUES.append((level, title, detail))
    print(f"\n  >>> {level}: {title}\n      {detail}")


def r1_psi_break():
    print("=" * 78)
    print("R1. 24-HR PSI DISCONTINUITY AT THE 2016 REPORTING CHANGE")
    print("=" * 78)
    print("  The 3-hr PSI was discontinued in 2016. We use only the 24-hr PSI,")
    print("  which is said to be consistent throughout. Never verified.\n")
    psi = pd.read_parquet(RAW / "psi_24h_long.parquet")
    pm = pd.read_parquet(RAW / "pm25_1h_long.parquet")
    d = (psi.groupby(["date", "region"])["psi_24h"].max()
         .groupby("date").max().rename("psi"))
    p = (pm.groupby(["date", "region"])["pm25_1h"].mean()
         .groupby("date").mean().rename("pm25"))
    df = pd.concat([d, p], axis=1).dropna()

    # The PSI<->PM2.5 relationship is the thing that would shift.
    print(f"  {'period':<16}{'n':>6}{'median PSI':>12}{'median PM2.5':>14}"
          f"{'PSI per PM2.5':>15}")
    rows = []
    for lo, hi, lab in [("2014-04-01", "2015-12-31", "2014-2015"),
                        ("2016-01-01", "2016-12-31", "2016"),
                        ("2017-01-01", "2019-12-31", "2017-2019"),
                        ("2020-01-01", "2023-12-31", "2020-2023"),
                        ("2024-01-01", "2026-09-30", "2024-2026")]:
        s = df.loc[lo:hi]
        ratio = (s.psi / s.pm25).median()
        rows.append(ratio)
        print(f"  {lab:<16}{len(s):>6}{s.psi.median():>12.1f}"
              f"{s.pm25.median():>14.2f}{ratio:>15.3f}")
    spread = (max(rows) - min(rows)) / np.mean(rows)
    if spread > 0.25:
        flag("MEDIUM", "PSI-to-PM2.5 ratio drifts across the record",
             f"range {min(rows):.2f}-{max(rows):.2f}, {spread:.0%} spread. The "
             f"24-hr PSI is a max over six sub-indices, so on clean days it is "
             f"often set by ozone and the ratio to PM2.5 is not constant. This "
             f"affects the PSI target, not the PM2.5 response.")
    else:
        print(f"\n  [OK] ratio spread {spread:.0%} — no step at 2016")

    # A sharper test: on HIGH-PM2.5 days (where PM2.5 must be driving PSI),
    # is the mapping stable?
    hi = df[df.pm25 > 50]
    print(f"\n  On high-PM2.5 days (>50 ug/m3, n={len(hi)}), where PM2.5 must")
    print(f"  be the governing sub-index:")
    for lo, h2, lab in [("2014-04-01", "2016-12-31", "2014-2016"),
                        ("2017-01-01", "2026-09-30", "2017-2026")]:
        s = hi.loc[lo:h2]
        if len(s) > 5:
            print(f"    {lab:<12}n={len(s):>4}  median PSI/PM2.5 = "
                  f"{(s.psi / s.pm25).median():.3f}")


def r2_night_pass():
    print("\n" + "=" * 78)
    print("R2. DOES THE SATELLITE NIGHT PASS BIAS OUR FIRE DATE ASSIGNMENT?")
    print("=" * 78)
    print("  VIIRS crosses ~01:30 and ~13:30 local solar time. Over Sumatra")
    print("  (UTC+7) that is ~18:30 and ~06:30 UTC. Converted to Singapore")
    print("  time (UTC+8), the DAY pass lands ~14:30 the same date but the")
    print("  NIGHT pass lands ~02:30 the FOLLOWING Singapore date.")
    print("  If night detections are a large share, our fire series is shifted")
    print("  forward relative to the burning, which biases Step 5's lags.\n")
    tot_d = tot_n = 0
    for y in [2015, 2019, 2023, 2025]:
        df = pd.read_csv(RAW / "firms" / f"viirs-snpp_{y}_Indonesia.csv",
                         usecols=["acq_time", "daynight", "latitude",
                                  "longitude"])
        inb = ((df.latitude >= -5) & (df.latitude < 3)
               & (df.longitude >= 99.5) & (df.longitude < 117))
        df = df[inb]
        nd = int((df.daynight == "D").sum())
        nn = int((df.daynight == "N").sum())
        tot_d += nd
        tot_n += nn
        hh = (df.acq_time.astype(int) // 100 + 8) % 24
        print(f"  {y}: day {nd:>7,} ({nd/(nd+nn):.1%})  "
              f"night {nn:>7,} ({nn/(nd+nn):.1%})   "
              f"median SGT hour: day "
              f"{int(np.median(hh[df.daynight=='D'])):>2d}:00, night "
              f"{int(np.median(hh[df.daynight=='N'])):>2d}:00")
    share_n = tot_n / (tot_d + tot_n)
    print(f"\n  overall night share: {share_n:.1%}")
    if share_n > 0.15:
        flag("MEDIUM",
             "A meaningful share of detections are shifted a day forward",
             f"{share_n:.1%} of in-box detections come from the night pass and "
             f"land on the FOLLOWING Singapore date. Our fire series is "
             f"therefore smeared ~0-1 day late relative to the burning. "
             f"CONSEQUENCE FOR STEP 5: an estimated peak lag of k days means "
             f"the true transport lag is k or k-1. Report lags as a range, do "
             f"not over-interpret a one-day difference, and test the "
             f"day-pass-only series as a sensitivity.")
    else:
        print(f"  [OK] night share small enough to ignore")


def r3_response_vs_target():
    print("\n" + "=" * 78)
    print("R3. ARE WE MODELLING THE THING WE DECIDE ON?")
    print("=" * 78)
    print("  Regression response : MEAN across regions of daily-mean PM2.5")
    print("  Decision target     : MAX across regions of 24-hr PSI")
    print("  Those are different spatial statistics of different pollutants.\n")
    d = pd.read_parquet(P / "panel_national.parquet")
    s = d[["pm25_t", "psi_t"]].dropna()
    r = np.corrcoef(np.log(s.pm25_t), np.log(s.psi_t))[0, 1]
    print(f"  corr(log mean PM2.5, log max PSI), all days      : {r:.3f}")
    hi = s[s.psi_t > 80]
    r2 = np.corrcoef(np.log(hi.pm25_t), np.log(hi.psi_t))[0, 1]
    print(f"  same, restricted to PSI > 80 (the decision zone): {r2:.3f}  "
          f"n={len(hi)}")

    # Can mean PM2.5 alone separate exceedance days?
    exc = d["exceed_t"] == 1
    print(f"\n  mean PM2.5 on exceedance days : "
          f"{d.loc[exc, 'pm25_t'].median():.1f} ug/m3")
    print(f"  mean PM2.5 on other days      : "
          f"{d.loc[~exc, 'pm25_t'].median():.1f} ug/m3")
    thr = d.loc[exc, "pm25_t"].quantile(0.05)
    fp = int((d.loc[~exc, "pm25_t"] > thr).sum())
    print(f"  a threshold at the 5th pct of exceedance-day PM2.5 "
          f"({thr:.1f}) would")
    print(f"  mis-flag {fp} of {int((~exc).sum()):,} non-exceedance days "
          f"({fp/int((~exc).sum()):.1%})")
    if r2 < 0.8:
        flag("HIGH",
             "Mean PM2.5 and max PSI diverge inside the decision zone",
             f"correlation only {r2:.3f} for PSI>80. The regression explains a "
             f"quantity that is not the one the classifier decides on. "
             f"CONSEQUENCE: do NOT infer classifier behaviour from regression "
             f"coefficients. They answer AQ1/AQ3 (why haze happens); the "
             f"classifier answers AQ4 (will it exceed). Keep the two stories "
             f"separate in the report.")
    else:
        print(f"\n  [OK] the two track each other closely in the decision zone")


def r4_nrt_confidence():
    print("\n" + "=" * 78)
    print("R4. DOES THE NRT PRODUCT DIFFER FROM SP IN CONFIDENCE MIX?")
    print("=" * 78)
    print("  The count-level seam check could not see this. If NRT assigns")
    print("  confidence differently, our n/h filter removes a different share")
    print("  either side of 2026-07-01.\n")
    sp = pd.read_parquet(RAW / "firms" / "api_snpp_sp_2026H1.parquet")
    nrt = pd.read_parquet(RAW / "firms" / "api_snpp_nrt_2026H2.parquet")
    for lab, df in [("SP  (Jan-Jun 2026)", sp), ("NRT (Jul-Sep 2026)", nrt)]:
        vc = df["confidence"].astype(str).value_counts(normalize=True)
        keep = vc.reindex(["n", "h"]).fillna(0).sum()
        print(f"  {lab}: " + "  ".join(f"{k}={v:.1%}" for k, v in
                                       vc.sort_index().items())
              + f"   | kept by filter {keep:.1%}")
    # historical SP for comparison
    h = pd.read_csv(RAW / "firms" / "viirs-snpp_2025_Indonesia.csv",
                    usecols=["confidence"])
    vc = h["confidence"].astype(str).value_counts(normalize=True)
    print(f"  SP  (2025 archive): " + "  ".join(f"{k}={v:.1%}" for k, v in
                                                vc.sort_index().items())
          + f"   | kept {vc.reindex(['n','h']).fillna(0).sum():.1%}")
    a = sp["confidence"].astype(str).isin(["n", "h"]).mean()
    b = nrt["confidence"].astype(str).isin(["n", "h"]).mean()
    if abs(a - b) > 0.05:
        flag("MEDIUM", "Confidence mix shifts at the SP/NRT seam",
             f"filter keeps {a:.1%} of SP but {b:.1%} of NRT — a "
             f"{abs(a-b)*100:.1f}pt difference in what survives. Quantify in "
             f"the holdout discussion.")
    else:
        print(f"\n  [OK] filter retains {a:.1%} (SP) vs {b:.1%} (NRT) — "
              f"difference {abs(a-b)*100:.1f}pt")


def r5_confidence_stability():
    print("\n" + "=" * 78)
    print("R5. IS THE CONFIDENCE FILTER STABLE ACROSS THE RECORD?")
    print("=" * 78)
    print("  If the share removed drifts, the filter itself is a time trend.\n")
    rows = []
    for y in range(2013, 2026):
        df = pd.read_csv(RAW / "firms" / f"viirs-snpp_{y}_Indonesia.csv",
                         usecols=["confidence", "latitude", "longitude"])
        df = df[(df.latitude >= -5) & (df.latitude < 3)
                & (df.longitude >= 99.5) & (df.longitude < 117)]
        keep = df["confidence"].astype(str).isin(["n", "h"]).mean()
        rows.append((y, len(df), keep))
        print(f"    {y}  n={len(df):>8,}   kept {keep:.2%}")
    k = np.array([r[2] for r in rows])
    print(f"\n  kept share: min {k.min():.2%} max {k.max():.2%} "
          f"spread {k.max()-k.min():.2%}")
    if k.max() - k.min() > 0.06:
        flag("MEDIUM", "Confidence filter removes a drifting share",
             f"{k.min():.1%}-{k.max():.1%} across years")
    else:
        print(f"  [OK] stable to within {(k.max()-k.min())*100:.1f} points")


def r6_wind_levels():
    print("\n" + "=" * 78)
    print("R6. ARE 10 m AND 100 m WIND GENUINELY DIFFERENT FIELDS?")
    print("=" * 78)
    w = pd.read_parquet(I / "weather_daily.parquet")
    print(f"  {'point':<16}{'r(speed)':>10}{'mean 10m':>11}{'mean 100m':>11}"
          f"{'mean |dir diff|':>18}")
    for p in ["", "_riau", "_s_sumatra", "_w_kalimantan", "_cs_kalimantan"]:
        nm = p[1:] if p else "singapore"
        s10, s100 = w[f"wind_speed_10m{p}"], w[f"wind_speed_100m{p}"]
        d10, d100 = w[f"wind_dir_10m{p}"], w[f"wind_dir_100m{p}"]
        dd = np.abs(((d100 - d10 + 180) % 360) - 180)
        print(f"  {nm:<16}{np.corrcoef(s10,s100)[0,1]:>10.3f}"
              f"{s10.mean():>11.2f}{s100.mean():>11.2f}{dd.mean():>18.1f}")
    s10, s100 = w["wind_speed_10m"], w["wind_speed_100m"]
    if np.allclose(s10, s100):
        flag("CRITICAL", "10 m and 100 m wind are identical",
             "the two levels were not actually fetched separately")
    else:
        print(f"\n  [OK] distinct fields; 100 m is "
              f"{(s100.mean()/s10.mean()-1)*100:.0f}% faster on average, as "
              f"friction aloft is weaker")


def r7_era5t():
    print("\n" + "=" * 78)
    print("R7. HOW MUCH OF THE ERA5 RECORD IS PRELIMINARY (ERA5T)?")
    print("=" * 78)
    print("  Open-Meteo serves ERA5T for roughly the last 3 months; those")
    print("  values can be revised when final ERA5 lands.\n")
    end = pd.Timestamp(C.ANALYSIS_END)
    today = pd.Timestamp("2026-10-27")
    prelim_from = today - pd.DateOffset(months=3)
    days = pd.date_range(C.ANALYSIS_START, C.ANALYSIS_END, freq="D")
    n_prelim = int((days >= prelim_from).sum())
    print(f"  record ends {end.date()}, today {today.date()}")
    print(f"  days likely still ERA5T (after {prelim_from.date()}): "
          f"{n_prelim} of {len(days):,} ({n_prelim/len(days):.1%})")
    hold = days[days >= pd.Timestamp(C.HOLDOUT_START)]
    n_h = int((hold >= prelim_from).sum())
    print(f"  of the {len(hold)} holdout days, {n_h} are in that window "
          f"({n_h/len(hold):.0%})")
    if n_h > 0:
        flag("LOW", "Part of the holdout weather may be preliminary ERA5T",
             f"{n_h} holdout days sit in the ERA5T window and could be revised "
             f"by a small amount. Effect on daily means is typically tiny, but "
             f"state it as a limitation rather than discover it in Q&A.")


def main():
    r1_psi_break()
    r2_night_pass()
    r3_response_vs_target()
    r4_nrt_confidence()
    r5_confidence_stability()
    r6_wind_levels()
    r7_era5t()
    print("\n" + "=" * 78)
    print(f"FOUNDATION REVIEW: {len(ISSUES)} ISSUE(S) RAISED")
    print("=" * 78)
    for lvl, title, _ in ISSUES:
        print(f"  {lvl:<9} {title}")
    if not ISSUES:
        print("  none")


if __name__ == "__main__":
    main()
