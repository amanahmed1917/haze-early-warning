"""
The pre-registered wind test. See PREREGISTRATION_wind.md.

Runs once. Reports all four families whatever they show.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C
from transport import alignment

I = ROOT / "data" / "interim"

# Corridors, and the windows fixed in the pre-registration.
CORRIDORS = {
    "sumatra":    dict(boxes=["riau", "s_sumatra"],
                       fire_lags=(0, 3), align_lags=(1, 2)),
    "kalimantan": dict(boxes=["w_kalimantan", "cs_kalimantan"],
                       fire_lags=(3, 7), align_lags=(3, 5)),
}


def window_mean(s: pd.Series, lo: int, hi: int) -> pd.Series:
    """Mean of s over lags lo..hi inclusive (lag k = k days before today)."""
    return pd.concat([s.shift(k) for k in range(lo, hi + 1)], axis=1).mean(axis=1)


def build():
    w = pd.read_parquet(I / "weather_daily.parquet")
    f1 = pd.read_parquet(I / "fires_daily_2013_2025.parquet")
    f2 = pd.read_parquet(I / "fires_daily_2026.parquet")
    fires = pd.concat([f1, f2[f1.columns.intersection(f2.columns)]])
    fires = fires[~fires.index.duplicated()].sort_index()
    nat = pd.read_parquet(I / "nea_daily_national.parquet").set_index("date")

    d = w.join(fires, how="inner")
    d.loc[~d["fire_observed"].fillna(False),
          [c for c in d.columns if c.startswith("fire_count")]] = np.nan

    X = pd.DataFrame(index=d.index)
    for name, cfg in CORRIDORS.items():
        fc = d[[f"fire_count_{b}" for b in cfg["boxes"]]].sum(axis=1,
                                                              min_count=1)
        # fire-weighted alignment WITHIN the corridor only; the two corridors
        # are never averaged together (that was error 2).
        num = sum(d[f"fire_count_{b}"]
                  * alignment(d[f"wind_dir_100m_{b}"],
                              next(x for x in C.SOURCE_BOXES
                                   if x.key == b).bearing_to_singapore)
                  for b in cfg["boxes"])
        al = num / fc.replace(0, np.nan)
        al = al.fillna(0.0)

        X[f"fires_{name}"] = window_mean(np.log1p(fc), *cfg["fire_lags"])
        X[f"align_{name}"] = window_mean(al, *cfg["align_lags"])
        X[f"fxa_{name}"] = X[f"fires_{name}"] * X[f"align_{name}"]

    # Controls
    X["rain_sg"] = np.log1p(d["precip_sum"])
    doy = d.index.dayofyear
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    # W1 receptor ventilation
    X["sg_windspeed"] = d["wind_speed_100m"]
    X["sg_blh"] = d["blh_mean"] / 1000.0
    # W2 receptor direction
    th = np.radians(d["wind_dir_100m"])
    X["sg_dir_sin"] = np.sin(th)
    X["sg_dir_cos"] = np.cos(th)

    y = np.log(nat["pm25_mean_regional"]).reindex(X.index)
    df = X.join(y.rename("y")).dropna()
    return df


FAMILIES = {
    "W1 receptor ventilation":  ["sg_windspeed", "sg_blh"],
    "W2 receptor direction":    ["sg_dir_sin", "sg_dir_cos"],
    "W3 source alignment":      ["align_sumatra", "align_kalimantan"],
    "W4 fires x alignment":     ["fxa_sumatra", "fxa_kalimantan"],
}
CONTROLS = ["fires_sumatra", "fires_kalimantan", "rain_sg",
            "doy_sin", "doy_cos"]


def wald(res, names, cols):
    idx = [cols.index(n) for n in names]
    R = np.zeros((len(idx), len(cols)))
    for i, j in enumerate(idx):
        R[i, j] = 1.0
    t = res.wald_test(R, use_f=True, scalar=False)
    return float(np.ravel(t.statistic)[0]), float(np.ravel(t.pvalue)[0])


def main():
    df = build()
    allw = sum(FAMILIES.values(), [])
    cols = ["const"] + CONTROLS + allw
    Xf = sm.add_constant(df[CONTROLS + allw])
    res = sm.OLS(df["y"], Xf).fit().get_robustcov_results(
        cov_type="HAC", maxlags=C.NEWEY_WEST_MAXLAGS)

    print("=" * 78)
    print("PRE-REGISTERED WIND TEST — all four families, HAC(14) throughout")
    print("=" * 78)
    print(f"  observations: {len(df):,}   "
          f"{df.index.min().date()} .. {df.index.max().date()}")
    base = sm.OLS(df["y"], sm.add_constant(df[CONTROLS])).fit()
    full = sm.OLS(df["y"], Xf).fit()
    print(f"  R2  controls only                : {base.rsquared:.4f}")
    print(f"  R2  controls + all wind families : {full.rsquared:.4f}")
    print(f"  increment from all wind terms    : "
          f"{full.rsquared - base.rsquared:+.4f}")

    print(f"\n  {'family':<26}{'Wald F':>9}{'raw p':>12}{'Holm p':>12}  verdict")
    tests = []
    for fam, names in FAMILIES.items():
        F, p = wald(res, names, cols)
        tests.append((fam, F, p))
    order = sorted(range(len(tests)), key=lambda i: tests[i][2])
    holm = [None] * len(tests)
    m = len(tests)
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * tests[i][2])
        running = max(running, adj)
        holm[i] = running
    for (fam, F, p), hp in zip(tests, holm):
        v = "SURVIVES" if hp < 0.05 else "not significant"
        print(f"  {fam:<26}{F:>9.2f}{p:>12.3e}{hp:>12.3e}  {v}")

    print(f"\n  {'coefficient':<20}{'estimate':>11}{'HAC se':>10}"
          f"{'t':>8}{'p':>12}")
    for n, c, se, t, p in zip(cols, res.params, res.bse, res.tvalues,
                              res.pvalues):
        mark = "  <-- wind" if n in allw else ""
        print(f"  {n:<20}{c:>11.4f}{se:>10.4f}{t:>8.2f}{p:>12.3e}{mark}")

    print("\n  Expected signs, declared in advance:")
    exp = {"sg_windspeed": "-", "sg_blh": "-",
           "align_sumatra": "+", "align_kalimantan": "+",
           "fxa_sumatra": "+", "fxa_kalimantan": "+"}
    for n, want in exp.items():
        got = res.params[cols.index(n)]
        ok = (got < 0) if want == "-" else (got > 0)
        print(f"    {n:<20} expected {want}  got {got:+.4f}   "
              f"{'as predicted' if ok else 'OPPOSITE to prediction'}")


if __name__ == "__main__":
    main()
