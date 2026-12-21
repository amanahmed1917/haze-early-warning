"""
Step 3 quality audit — ERA5 weather, and the first real test of the
transport hypothesis.

The checks build toward one question. Steps 1 and 2 asked "is this data
trustworthy". This one asks, for the first time, "does the central idea of the
project survive contact with it".

  A. missingness accounting
  B. monsoon climatology — does the wind reverse seasonally, as it must
  C. the 19 Oct 2015 anchor — on the worst night in the record, did the wind
     AT THE FIRES point at Singapore?
  D. Singapore vs source wind — are they even the same thing? (If they were,
     red flag 4 would not have mattered and the source pull would be wasted.)
  E. transport index vs exceedance days — first look at signal
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C
from transport import alignment, transport_index

INTERIM = ROOT / "data" / "interim"
pd.set_option("display.width", 220)


def load_all():
    w = pd.read_parquet(INTERIM / "weather_daily.parquet")
    f1 = pd.read_parquet(INTERIM / "fires_daily_2013_2025.parquet")
    f2 = pd.read_parquet(INTERIM / "fires_daily_2026.parquet")
    fires = pd.concat([f1, f2[f1.columns.intersection(f2.columns)]])
    fires = fires[~fires.index.duplicated()].sort_index()
    nat = (pd.read_parquet(INTERIM / "nea_daily_national.parquet")
             .set_index("date"))
    return w, fires, nat


def a_missing(w):
    print("=" * 76)
    print("A. MISSINGNESS")
    print("=" * 76)
    na = w.isna().sum()
    na = na[na > 0]
    if na.empty:
        print("  none")
        return
    byvar = {}
    for c, n in na.items():
        base = c.split("_")[0]
        byvar[base] = byvar.get(base, 0) + n
    print(f"  {int(na.sum()):,} missing of {w.size:,} ({na.sum()/w.size:.3%})")
    print(f"  all confined to: {sorted(byvar)}")
    m = w[na.index[0]].isna()
    d = w.index[m]
    print(f"  window: {d.min().date()} .. {d.max().date()} ({len(d)} days)")
    print("  verdict: an ERA5 product gap, identical at all five points, with")
    print("           every other variable complete. Not imputed — a reserve")
    print("           feature with a documented hole beats an invented series.")


def b_monsoon(w):
    print("\n" + "=" * 76)
    print("B. MONSOON CLIMATOLOGY — wind must reverse seasonally")
    print("=" * 76)
    print("  Singapore sits between the Southwest Monsoon (Jun-Sep, winds from")
    print("  the S/SW) and the Northeast Monsoon (Dec-Mar, winds from the N/NE).")
    print("  If our wind field does not show that reversal, it is wrong.\n")
    print(f"  {'month':>6} {'SG dir':>8} {'SG spd':>8}   direction")
    for m in range(1, 13):
        sub = w[w.index.month == m]
        u = -np.sin(np.radians(sub.wind_dir_10m)) * sub.wind_speed_10m
        v = -np.cos(np.radians(sub.wind_dir_10m)) * sub.wind_speed_10m
        d = (np.degrees(np.arctan2(-u.mean(), -v.mean())) + 360) % 360
        s = np.hypot(u.mean(), v.mean())
        comp = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"][
            int((d + 11.25) % 360 // 22.5)]
        print(f"  {m:>6} {d:>8.1f} {s:>8.2f}   from {comp}")


def c_anchor(w):
    print("\n" + "=" * 76)
    print("C. ANCHOR — 19 Oct 2015, the 471 ug/m3 night in the west")
    print("=" * 76)
    print("  On the worst hour in the twelve-year record, did the wind AT EACH")
    print("  SOURCE point toward Singapore? alignment +1 = straight at us.\n")
    for day in ["2015-10-17", "2015-10-18", "2015-10-19"]:
        row = w.loc[day]
        print(f"  {day}")
        for b in C.SOURCE_BOXES:
            for lvl in ("10m", "100m"):
                d = row[f"wind_dir_{lvl}_{b.key}"]
                s = row[f"wind_speed_{lvl}_{b.key}"]
                a = alignment(d, b.bearing_to_singapore)
                if lvl == "100m":
                    print(f"      {b.key:<15} {lvl:>5}  wind from {d:5.0f} deg "
                          f"@ {s:4.1f} m/s   alignment {a:+.2f}")
                else:
                    print(f"      {b.key:<15} {lvl:>5}  wind from {d:5.0f} deg "
                          f"@ {s:4.1f} m/s   alignment {a:+.2f}", end="")
                    print()
        sg = row["wind_dir_10m"]
        print(f"      {'singapore':<15} {'10m':>5}  wind from {sg:5.0f} deg "
              f"  <- the receptor's own wind")
        print()


def d_sg_vs_source(w):
    print("=" * 76)
    print("D. IS SINGAPORE'S WIND A USABLE PROXY FOR THE SOURCES' WIND?")
    print("=" * 76)
    print("  Red flag 4 said the prior pull had Singapore only. If Singapore's")
    print("  wind tracked the sources' closely, that would have been a venial")
    print("  sin. Correlation of the u/v components says whether it does.\n")
    def uv(dircol, spdcol):
        th = np.radians(w[dircol]); s = w[spdcol]
        return -np.sin(th) * s, -np.cos(th) * s
    u0, v0 = uv("wind_dir_100m", "wind_speed_100m")
    print(f"  {'source box':<16}{'r(u)':>8}{'r(v)':>8}   "
          f"{'mean |alignment diff|':>22}")
    for b in C.SOURCE_BOXES:
        u1, v1 = uv(f"wind_dir_100m_{b.key}", f"wind_speed_100m_{b.key}")
        ru = float(np.corrcoef(u0, u1)[0, 1])
        rv = float(np.corrcoef(v0, v1)[0, 1])
        a_src = alignment(w[f"wind_dir_100m_{b.key}"], b.bearing_to_singapore)
        a_sg = alignment(w["wind_dir_100m"], b.bearing_to_singapore)
        print(f"  {b.key:<16}{ru:>8.3f}{rv:>8.3f}   "
              f"{np.mean(np.abs(a_src - a_sg)):>22.3f}")


def e_transport(w, fires, nat):
    print("\n" + "=" * 76)
    print("E. TRANSPORT INDEX vs EXCEEDANCE DAYS — first look at signal")
    print("=" * 76)
    df = w.join(fires, how="inner")
    idx = df.index
    tot = np.zeros(len(df))
    raw = np.zeros(len(df))
    for b in C.SOURCE_BOXES:
        fc = df[f"fire_count_{b.key}"]
        t = transport_index(fc, df[f"wind_dir_100m_{b.key}"],
                            df[f"wind_speed_100m_{b.key}"],
                            b.bearing_to_singapore,
                            b.distance_to_singapore_km)
        tot += np.nan_to_num(t)
        raw += np.nan_to_num(fc.to_numpy())
    obs = df["fire_observed"].fillna(False).to_numpy()
    out = pd.DataFrame({"transport": np.where(obs, tot, np.nan),
                        "log_fires": np.where(obs, np.log1p(raw), np.nan)},
                       index=idx)
    out = out.join(nat[["exceed_psi100", "pm25_mean_regional"]], how="inner")
    out = out.dropna()

    print(f"  days usable: {len(out):,}   exceedance days: "
          f"{int(out.exceed_psi100.sum())}\n")
    print(f"  {'predictor':<14}{'non-exceed':>12}{'exceed':>10}"
          f"{'ratio':>8}{'r with log PM2.5':>20}")
    for col in ["log_fires", "transport"]:
        a = out.loc[~out.exceed_psi100, col].mean()
        b_ = out.loc[out.exceed_psi100, col].mean()
        r = np.corrcoef(out[col], np.log(out.pm25_mean_regional))[0, 1]
        print(f"  {col:<14}{a:>12.3f}{b_:>10.3f}{b_/a if a else np.nan:>8.2f}"
              f"{r:>20.3f}")

    print("\n  Same, restricted to the burning season (Jul-Oct), where the")
    print("  seasonal confound is removed by construction:")
    s = out[out.index.month.isin([7, 8, 9, 10])]
    print(f"  {'predictor':<14}{'non-exceed':>12}{'exceed':>10}"
          f"{'ratio':>8}{'r with log PM2.5':>20}")
    for col in ["log_fires", "transport"]:
        a = s.loc[~s.exceed_psi100, col].mean()
        b_ = s.loc[s.exceed_psi100, col].mean()
        r = np.corrcoef(s[col], np.log(s.pm25_mean_regional))[0, 1]
        print(f"  {col:<14}{a:>12.3f}{b_:>10.3f}{b_/a if a else np.nan:>8.2f}"
              f"{r:>20.3f}")
    print("\n  NOTE: these are same-day, unlagged, uncontrolled associations.")
    print("  They are a smoke test, not a result. Lag structure, season terms")
    print("  and autocorrelation-robust inference all come in Steps 4-5.")


def main():
    w, fires, nat = load_all()
    print(f"weather: {w.shape}   {w.index.min().date()} .. "
          f"{w.index.max().date()}\n")
    a_missing(w)
    b_monsoon(w)
    c_anchor(w)
    d_sg_vs_source(w)
    e_transport(w, fires, nat)


if __name__ == "__main__":
    main()
