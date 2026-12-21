"""
Step 4 — assemble the modelling panel.

ONE ROW = ONE ISSUE TIME. The index is the date `t` on whose evening (23:00
SGT) an advisory would go out. Everything in the row is either:

  * a PREDICTOR, built only from data with date <= t, by shifting BACKWARD, or
  * a TARGET, on day t+h, built by shifting FORWARD, named `y_*`, or
  * a SETUP-B ORACLE variable, on day t+h, named `b_*` and never usable in
    Setup A.

Predictors shift one way, targets the other, and the two never share a code
path. Leakage then requires a deliberate mistake rather than an oversight, and
`test_no_leakage()` checks for one by perturbing the future and asserting that
no predictor moves.

STRUCTURAL RED FLAGS CLOSED HERE
--------------------------------
**Flag 1 — unit of analysis.** The national table is primary: one row per day,
4,566 rows. Fire and weather are national quantities; copying them across five
regions inflates the apparent sample fivefold without adding information about
the predictors, making every standard error about sqrt(5) too small. The
region table is built too, but ONLY for the Bayesian hierarchical model, where
partial pooling accounts for the nesting.

**Flag 5 — season.** Two day-of-year harmonics in every model. Fires and PM2.5
both peak Aug-Oct and would correlate strongly even with no causal link.

**Flag 12 — lags before trimming.** Every lag is built over the full fetched
window (from 2013-10-01) and the frame is trimmed to 2014-04-01 at the very
end. The prior build trimmed first and manufactured blanks in April 2014.

**Flag 14 — Setup A vs Setup B.** Weather on day t IS known at issue time on
day t. Only weather on the TARGET day is not. Setup A uses `*` columns; Setup
B adds `b_*`. They are separated by naming, not by discipline.

MISSING DATA INSIDE LAG WINDOWS
-------------------------------
91 days are blanked for satellite outage. A window overlapping one must not be
silently undercounted. Each window is the MEAN of log1p(count) over the days
actually observed, with a `_cov` column giving the observed fraction; below
MIN_WINDOW_COVERAGE the window is NaN. A mean rescales correctly where a sum
would quietly read low.

TRAIN / HOLDOUT, WITH AN EMBARGO
--------------------------------
Splitting on issue date alone leaks: an issue date of 2025-12-30 with h=3 has
its target inside the holdout year. Issue dates whose furthest target crosses
the boundary are marked `embargo` and used by neither side.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C
from transport import alignment

INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"

MIN_WINDOW_COVERAGE = 0.60

# Corridors and their windows — identical to audit/PREREGISTRATION_wind.md.
# Changing them here without re-registering would invalidate the §5b result.
CORRIDORS = {
    "sumatra":    dict(boxes=["riau", "s_sumatra"],
                       fire_windows=[(0, 3), (4, 7), (8, 14)],
                       align_window=(1, 2), rain_window=(0, 3)),
    "kalimantan": dict(boxes=["w_kalimantan", "cs_kalimantan"],
                       fire_windows=[(0, 3), (4, 7), (8, 14)],
                       align_window=(3, 5), rain_window=(3, 7)),
}
HORIZONS = C.FORECAST_HORIZONS


# ---------------------------------------------------------------------------
# backward-only helpers (PREDICTORS)
# ---------------------------------------------------------------------------
def lag_window_mean(s: pd.Series, lo: int, hi: int,
                    min_cov: float = MIN_WINDOW_COVERAGE):
    """Mean of s over lags lo..hi inclusive, ignoring NaN, plus coverage.

    Lag k means `k days before the issue date`, so every term is a .shift(+k):
    strictly backward. A window is NaN when fewer than `min_cov` of its days
    were observed.
    """
    if lo < 0 or hi < lo:
        raise ValueError(f"bad window ({lo},{hi}) — lags must be >= 0")
    cols = [s.shift(k) for k in range(lo, hi + 1)]
    M = pd.concat(cols, axis=1)
    n = hi - lo + 1
    cov = M.notna().sum(axis=1) / n
    val = M.mean(axis=1, skipna=True)
    return val.where(cov >= min_cov), cov


def lead(s: pd.Series, h: int) -> pd.Series:
    """Value on day t+h. Forward shift — TARGETS AND ORACLES ONLY."""
    if h <= 0:
        raise ValueError("lead() is for targets; h must be >= 1")
    return s.shift(-h)


# ---------------------------------------------------------------------------
def load_sources():
    w = pd.read_parquet(INTERIM / "weather_daily.parquet")
    f1 = pd.read_parquet(INTERIM / "fires_daily_2013_2025.parquet")
    f2 = pd.read_parquet(INTERIM / "fires_daily_2026.parquet")
    fires = pd.concat([f1, f2[f1.columns.intersection(f2.columns)]])
    fires = fires[~fires.index.duplicated()].sort_index()
    idx = pd.read_parquet(INTERIM / "indices_daily.parquet")
    nat = (pd.read_parquet(INTERIM / "nea_daily_national.parquet")
             .set_index("date"))
    reg = pd.read_parquet(INTERIM / "nea_daily_region.parquet")

    # Blanked fire days must be NaN before any window is built.
    fcols = [c for c in fires.columns if c.startswith(("fire_count", "frp_"))]
    fires.loc[~fires["fire_observed"].fillna(False), fcols] = np.nan

    full = pd.date_range(C.FETCH_START, C.ANALYSIS_END, freq="D", name="date")
    return (w.reindex(full), fires.reindex(full), idx.reindex(full),
            nat.reindex(full), reg, full)


def build_predictors(w, fires, idx, nat, full) -> pd.DataFrame:
    X = pd.DataFrame(index=full)

    # ---- fire activity, per corridor and total -------------------------
    corridor_fc, corridor_align = {}, {}
    for name, cfg in CORRIDORS.items():
        fc = fires[[f"fire_count_{b}" for b in cfg["boxes"]]].sum(
            axis=1, min_count=len(cfg["boxes"]))
        corridor_fc[name] = fc
        # fire-weighted alignment WITHIN the corridor only — the two corridors
        # need opposite winds and are never averaged together.
        num = sum(
            fires[f"fire_count_{b}"]
            * alignment(w[f"wind_dir_100m_{b}"],
                        next(x for x in C.SOURCE_BOXES
                             if x.key == b).bearing_to_singapore)
            for b in cfg["boxes"])
        al = num / fc.replace(0, np.nan)

        # Alignment is undefined when there are no fires, and UNKNOWN when the
        # satellite was down. An earlier version filled both with 0.0, which
        # tells the model "the wind was perpendicular" in two situations where
        # it means nothing of the sort.
        #
        #   satellite outage -> genuinely unknown -> NaN, so the row drops
        #   zero fires       -> undefined, but harmless as 0 BECAUSE the model
        #                       also sees fires = log1p(0) = 0 and the
        #                       interaction is 0. We set the indicator below
        #                       so the two cases stay distinguishable.
        #
        # This matters: the fire window tolerates one blank day at 60%
        # coverage, so 34 of the 89 outage days survive the fire-NaN filter
        # and WOULD have carried a fabricated zero into the fit.
        outage = fc.isna()
        nofire = fc.fillna(-1) == 0
        corridor_align[name] = al.where(~nofire, 0.0).where(~outage, np.nan)
        X[f"nofire_{name}"] = nofire.astype(float).where(~outage, np.nan)

        for lo, hi in cfg["fire_windows"]:
            v, cov = lag_window_mean(np.log1p(fc), lo, hi)
            X[f"fires_{name}_w{lo}_{hi}"] = v
            X[f"cov_{name}_w{lo}_{hi}"] = cov
        lo, hi = cfg["align_window"]
        a, _ = lag_window_mean(corridor_align[name], lo, hi, min_cov=0.0)
        X[f"align_{name}"] = a
        lo, hi = cfg["rain_window"]
        src_rain = w[[f"precip_sum_{b}" for b in cfg["boxes"]]].mean(axis=1)
        r, _ = lag_window_mean(np.log1p(src_rain), lo, hi, min_cov=0.0)
        X[f"rain_src_{name}"] = r

    fc_tot = sum(corridor_fc.values())
    for lo, hi in [(0, 3), (4, 7), (8, 14)]:
        v, cov = lag_window_mean(np.log1p(fc_tot), lo, hi)
        X[f"fires_total_w{lo}_{hi}"] = v
        X[f"cov_total_w{lo}_{hi}"] = cov

    # ---- AQ2 interaction, matched to its own fire window ---------------
    for name in CORRIDORS:
        X[f"fxa_{name}"] = X[f"fires_{name}_w0_3"] * X[f"align_{name}"]

    # ---- the PRE-REGISTERED construction, reproducible from the panel ---
    # audit/PREREGISTRATION_wind.md fixed Kalimantan's fire window at lags
    # 3-7, matched to its 717-1,210 km transit time. The generic windows above
    # are 0-3 / 4-7 / 8-14 and do NOT reproduce it. Carrying the registered
    # columns explicitly means the registered result can be re-derived from
    # the panel instead of from a separate script that can drift away from it.
    PREREG_FIRE_WINDOW = {"sumatra": (0, 3), "kalimantan": (3, 7)}
    for name, (lo, hi) in PREREG_FIRE_WINDOW.items():
        fv, _ = lag_window_mean(np.log1p(corridor_fc[name]), lo, hi)
        X[f"fires_{name}_prereg"] = fv
        X[f"fxa_{name}_prereg"] = fv * X[f"align_{name}"]

    # ---- Step 6 windows, from TRAINING-ONLY lag discovery ---------------
    # audit/PREREGISTRATION_step6.md. The geometric windows above were set
    # from distance / surface wind speed and are too slow: the prewhitened
    # CCF puts Sumatra's response at lags 0-1 and Kalimantan's at 1-2, with
    # nothing credible past lag 4 in either corridor.
    #
    # Derived on the TRAIN split only. Step 5's original discovery ran over
    # the full record including the 2026 holdout, which would have
    # contaminated any window taken from it.
    STEP6_FIRE_WINDOW = {"sumatra": (0, 1), "kalimantan": (1, 2)}
    # The interaction must use alignment averaged over the same lag window as
    # the corresponding fire predictor. The previous build multiplied the
    # Step-6 fire window by the geometric-window alignment feature, mixing
    # different temporal windows. Preserve the original geometric feature
    # (align_{name}) for the separately preregistered wind analysis, and add
    # explicit Step-6-aligned columns for the regression/classifier.
    STEP6_ALIGN_WINDOW = STEP6_FIRE_WINDOW.copy()
    for name, (lo, hi) in STEP6_FIRE_WINDOW.items():
        fv, cov = lag_window_mean(np.log1p(corridor_fc[name]), lo, hi)
        X[f"fires_{name}_s6"] = fv
        X[f"cov_{name}_s6"] = cov
        alo, ahi = STEP6_ALIGN_WINDOW[name]
        av, _ = lag_window_mean(corridor_align[name], alo, ahi, min_cov=0.0)
        X[f"align_{name}_s6"] = av
        X[f"fxa_{name}_s6"] = fv * av

    # ---- Singapore conditions on day t (known at issue time) -----------
    X["sg_windspeed"] = w["wind_speed_100m"]
    th = np.radians(w["wind_dir_100m"])
    X["sg_dir_sin"], X["sg_dir_cos"] = np.sin(th), np.cos(th)
    X["sg_blh"] = w["blh_mean"] / 1000.0
    X["sg_rain"] = np.log1p(w["precip_sum"])
    X["sg_rh"] = w["rh_mean"]
    X["sg_temp"] = w["temp_mean"]
    X["sg_steadiness"] = w["wind_steadiness_100m"]
    r3, _ = lag_window_mean(np.log1p(w["precip_sum"]), 0, 2, min_cov=0.0)
    X["sg_rain_w0_2"] = r3

    # ---- climate indices (already point-in-time correct) ---------------
    X["oni"] = idx["oni"]
    X["dmi"] = idx["dmi"]

    # ---- season (flag 5) -----------------------------------------------
    doy = full.dayofyear.to_numpy()
    for k in (1, 2):
        X[f"doy_sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        X[f"doy_cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)

    # ---- current air quality: the persistence information ---------------
    X["pm25_t"] = nat["pm25_mean_regional"]
    X["logpm25_t"] = np.log(nat["pm25_mean_regional"])
    # Contemporaneous max-across-regions of regional daily-mean PM2.5, used
    # to isolate spatial aggregation from forecast horizon in robustness checks.
    X["logpm25max_t"] = np.log(nat["pm25_max_regional"])
    X["psi_t"] = nat["psi_max_regional"]
    X["exceed_t"] = nat["exceed_psi100"].astype("float")
    pm3, _ = lag_window_mean(np.log(nat["pm25_mean_regional"]), 0, 2,
                             min_cov=0.0)
    X["logpm25_w0_2"] = pm3
    X["logpm25_delta"] = (np.log(nat["pm25_mean_regional"])
                          - np.log(nat["pm25_mean_regional"]).shift(1))
    return X


def build_targets(nat, w, full) -> pd.DataFrame:
    Y = pd.DataFrame(index=full)
    for h in HORIZONS:
        Y[f"y_pm25_h{h}"] = lead(nat["pm25_mean_regional"], h)
        Y[f"y_logpm25_h{h}"] = np.log(Y[f"y_pm25_h{h}"])
        # Alternative response using the same SPATIAL statistic as the decision
        # target (max across regions rather than mean). Measured: it tracks max
        # PSI no better in the decision zone (0.778 vs 0.782 for PSI>80), so
        # the mean stays primary — but carrying it lets every headline result
        # be reported as a sensitivity rather than asserted to be insensitive.
        Y[f"y_pm25max_h{h}"] = lead(nat["pm25_max_regional"], h)
        Y[f"y_logpm25max_h{h}"] = np.log(Y[f"y_pm25max_h{h}"])
        Y[f"y_psi_h{h}"] = lead(nat["psi_max_regional"], h)
        Y[f"y_psi_eod_h{h}"] = lead(nat["psi_eod_max_regional"], h)
        Y[f"y_exceed100_h{h}"] = lead(
            nat["exceed_psi100"].astype("float"), h)
        Y[f"y_exceed200_h{h}"] = lead(
            nat["exceed_psi200"].astype("float"), h)
        # leakage-free exceedance variant (SPEC §2)
        Y[f"y_exceed100_eod_h{h}"] = (
            lead(nat["psi_eod_max_regional"], h) > 100).astype("float")
        # ---- Setup B oracle: weather ON THE TARGET DAY ------------------
        Y[f"b_sg_rain_h{h}"] = np.log1p(lead(w["precip_sum"], h))
        Y[f"b_sg_windspeed_h{h}"] = lead(w["wind_speed_100m"], h)
        Y[f"b_sg_blh_h{h}"] = lead(w["blh_mean"], h) / 1000.0
    return Y


def add_split(df: pd.DataFrame) -> pd.DataFrame:
    """train / embargo / holdout, by TARGET date, not issue date.

    An issue date of 2025-12-30 with h=3 targets 2026-01-02, which is inside
    the holdout. Splitting on issue date alone would put that row in training
    and leak a holdout day into the fit. Issue dates whose furthest target
    crosses the boundary belong to neither side.
    """
    hmax = max(HORIZONS)
    hold = pd.Timestamp(C.HOLDOUT_START)
    last_train_issue = hold - pd.Timedelta(days=hmax + 1)
    s = pd.Series("embargo", index=df.index, dtype="object")
    s[df.index <= last_train_issue] = "train"
    s[df.index >= hold] = "holdout"
    df = df.copy()
    df["split"] = s
    return df


def build_national() -> pd.DataFrame:
    w, fires, idx, nat, _reg, full = load_sources()
    X = build_predictors(w, fires, idx, nat, full)
    Y = build_targets(nat, w, full)
    panel = X.join(Y)
    # Flag 12: trim AFTER every lag is built.
    panel = panel.loc[C.ANALYSIS_START:C.ANALYSIS_END]
    panel = add_split(panel)
    return panel


def build_region(panel_nat: pd.DataFrame) -> pd.DataFrame:
    """Region-day table for the Bayesian hierarchical model ONLY (flag 1).

    Predictors are national by nature — the fires and the wind do not differ by
    Singapore region — so they are shared. What varies by region is the
    RESPONSE. That is exactly the structure partial pooling is for, and it is
    why this table is legitimate here and illegitimate in the frequentist core.
    """
    reg = pd.read_parquet(INTERIM / "nea_daily_region.parquet")
    pieces = []
    for r, g in reg.groupby("region"):
        g = g.set_index("date").sort_index()
        out = panel_nat.copy()
        out["region"] = r
        for h in HORIZONS:
            out[f"y_pm25_h{h}"] = lead(g["pm25_daily_mean"], h).reindex(
                out.index)
            out[f"y_logpm25_h{h}"] = np.log(out[f"y_pm25_h{h}"])
            out[f"y_psi_h{h}"] = lead(g["psi_daily_max"], h).reindex(out.index)
            out[f"y_exceed100_h{h}"] = (out[f"y_psi_h{h}"] > 100).astype(float)
        pieces.append(out.reset_index())
    return pd.concat(pieces, ignore_index=True)


# ---------------------------------------------------------------------------
def test_no_leakage(verbose=True) -> bool:
    """Try to leak, and assert we cannot.

    Corrupt every source series at dates strictly AFTER a chosen issue date,
    rebuild the predictors, and confirm not one predictor value on or before
    that date changed. If any predictor reads the future, this fails.

    Written as a test rather than a comment because "predictors only look
    backward" is exactly the kind of claim that stays true until someone adds
    a rolling mean with `center=True`.
    """
    w, fires, idx, nat, _reg, full = load_sources()
    cut = pd.Timestamp("2019-09-14")      # inside a real haze episode
    base = build_predictors(w, fires, idx, nat, full)

    future = full > cut
    w2, f2, i2, n2 = w.copy(), fires.copy(), idx.copy(), nat.copy()
    for frame in (w2, f2, i2, n2):
        num = frame.select_dtypes(include=[np.number]).columns
        # Cast first: several source columns are int64 and would refuse a
        # float write, masking the test rather than failing it.
        frame[num] = frame[num].astype(float)
        frame.loc[future, num] = (
            frame.loc[future, num] * -7.3 + 1234.5)
    pert = build_predictors(w2, f2, i2, n2, full)

    upto = base.index <= cut
    a = base.loc[upto].select_dtypes(include=[np.number])
    b = pert.loc[upto, a.columns]
    same = ((a.isna() & b.isna()) | np.isclose(a, b, equal_nan=True))
    bad = (~same).sum()
    bad = bad[bad > 0]
    if verbose:
        print(f"  perturbed every source value after {cut.date()}, "
              f"rebuilt {a.shape[1]} predictors")
        if bad.empty:
            print(f"  [PASS] no predictor on or before {cut.date()} changed — "
                  f"predictors cannot see the future")
        else:
            print(f"  [FAIL] {len(bad)} predictor(s) changed:")
            print(bad.to_string())
    return bad.empty


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    print("=" * 76)
    print("LEAKAGE UNIT TEST")
    print("=" * 76)
    ok = test_no_leakage()
    if not ok:
        raise AssertionError("predictors read future data — fix before use")

    print("\n" + "=" * 76)
    print("BUILD")
    print("=" * 76)
    nat_panel = build_national()
    print(f"  national panel : {nat_panel.shape}")
    assert len(nat_panel) == C.EXPECTED_NATIONAL_DAYS, \
        f"{len(nat_panel)} rows, expected {C.EXPECTED_NATIONAL_DAYS}"
    assert nat_panel.index.is_monotonic_increasing
    assert nat_panel.index.is_unique

    reg_panel = build_region(nat_panel)
    print(f"  region panel   : {reg_panel.shape}")
    assert len(reg_panel) == C.EXPECTED_NATIONAL_DAYS * len(C.NEA_REGIONS)

    nat_panel.to_parquet(PROCESSED / "panel_national.parquet")
    reg_panel.to_parquet(PROCESSED / "panel_region.parquet", index=False)
    print(f"\n  saved -> data/processed/panel_national.parquet")
    print(f"  saved -> data/processed/panel_region.parquet")
    return nat_panel


if __name__ == "__main__":
    main()
