"""
Step 5 — exploratory analysis and empirical lag discovery.

The question this step exists to answer: **how long does smoke actually take
to arrive, and from where?** So far our lag windows came from geometry
(distance / typical wind speed). Geometry is a prior, not evidence.

RED FLAG 5 — WHY A RAW CROSS-CORRELATION WOULD LIE
--------------------------------------------------
Fires and PM2.5 both peak from August to October. Correlate them directly and
they agree strongly at *every* lag, because both are riding the same annual
cycle — not because one caused the other. Worse, each series is heavily
autocorrelated with itself, which inflates the apparent precision of any
correlation and manufactures smooth, convincing-looking peaks out of noise.

The textbook fix is Box-Jenkins **prewhitening**, in three stages:

  1. remove the seasonal cycle from BOTH series (day-of-year harmonics), so a
     shared calendar is no longer doing the work;
  2. fit an autoregressive model to the INPUT series (fires) and keep its
     filter coefficients;
  3. apply that same filter to BOTH series, and cross-correlate the results.

After step 3 the input is approximately white noise, so a peak in the
cross-correlation at lag k means "a shock to fires at time t−k is followed by
a shock to PM2.5 at time t" — which is the causal-ordering question we
actually care about — rather than "both series are high in September".

SIGNIFICANCE UNDER CLUSTERING
-----------------------------
The usual +/- 2/sqrt(n) band assumes independent observations. Haze arrives in
episodes, so we also compute a **moving-block bootstrap** band that resamples
contiguous 30-day blocks and preserves that clustering. Where the two bands
disagree, the bootstrap one is the honest one.

STATUS: EXPLORATORY
-------------------
Lag discovery is a search over 22 lags x several series. Nothing here is a
confirmed finding. Any lag window chosen on the strength of this must be
re-selected INSIDE cross-validation folds before it can support a forecasting
claim (ANALYSIS_PROTOCOL rule 2, gate C).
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

P = ROOT / "data" / "processed"
I = ROOT / "data" / "interim"
FIG = ROOT / "figures"

MAX_LAG = 21
AR_ORDER = 7
BLOCK = 30
N_BOOT = 1000
RNG = np.random.default_rng(630)


# ---------------------------------------------------------------------------
def deseasonalise(s: pd.Series, n_harmonics=3) -> pd.Series:
    """Residual of s after removing a day-of-year Fourier series.

    Three harmonics capture the annual cycle, the semi-annual monsoon
    asymmetry, and a little more shape besides. We regress rather than
    subtract a monthly mean so the result is smooth and does not introduce
    month-boundary steps of its own.
    """
    v = s.dropna()
    doy = v.index.dayofyear.to_numpy()
    X = [np.ones(len(v))]
    for k in range(1, n_harmonics + 1):
        X.append(np.sin(2 * np.pi * k * doy / 365.25))
        X.append(np.cos(2 * np.pi * k * doy / 365.25))
    X = np.column_stack(X)
    beta, *_ = np.linalg.lstsq(X, v.to_numpy(), rcond=None)
    return pd.Series(v.to_numpy() - X @ beta, index=v.index)


def ar_filter(s: pd.Series, phi: np.ndarray) -> pd.Series:
    """Apply (1 - phi1 L - phi2 L^2 - ...) to s, by DATE.

    `s` must sit on a complete daily index with NaN in the holes. `.shift(i)`
    is then a true i-day lag. Dropping the NaN first and shifting by POSITION
    would quietly step across a satellite outage and pair days that are not
    actually i days apart — our fire series has 89 such holes.
    """
    out = s.astype(float).copy()
    for i, ph in enumerate(phi, start=1):
        out = out - ph * s.shift(i)
    return out


def fit_ar_coefficients(s: pd.Series, order: int) -> np.ndarray:
    """AR(p) coefficients by OLS on date-shifted lags, gap-safe.

    statsmodels' AutoReg needs a contiguous series; ours has holes. Building
    the design matrix with date-aware shifts and dropping incomplete rows gives
    the same estimator without pretending the holes are not there.
    """
    cols = {f"L{i}": s.shift(i) for i in range(1, order + 1)}
    D = pd.DataFrame({"y": s, **cols}).dropna()
    X = sm.add_constant(D[[f"L{i}" for i in range(1, order + 1)]])
    return sm.OLS(D["y"], X).fit().params.to_numpy()[1:]


def prewhiten_pair(x: pd.Series, y: pd.Series, ar_order=AR_ORDER):
    """Deseasonalise both, fit AR to x, filter both with x's coefficients.

    Everything stays on one complete daily index throughout, so every lag is a
    real calendar lag.
    """
    full = pd.date_range(min(x.index.min(), y.index.min()),
                         max(x.index.max(), y.index.max()), freq="D")
    xd = deseasonalise(x.reindex(full)).reindex(full)
    yd = deseasonalise(y.reindex(full)).reindex(full)
    phi = fit_ar_coefficients(xd, ar_order)
    return ar_filter(xd, phi), ar_filter(yd, phi), phi


def ccf(xf: pd.Series, yf: pd.Series, max_lag=MAX_LAG) -> np.ndarray:
    """corr(x[t-k], y[t]) for k = 0..max_lag, pairing by DATE and using only
    days where both members of the pair exist."""
    out = []
    for k in range(max_lag + 1):
        pair = pd.DataFrame({"x": xf.shift(k), "y": yf}).dropna()
        out.append(np.corrcoef(pair["x"], pair["y"])[0, 1]
                   if len(pair) > 30 else np.nan)
    return np.array(out)


def block_bootstrap_band(xf: pd.Series, yf: pd.Series, max_lag=MAX_LAG,
                         block=BLOCK, n_boot=N_BOOT, alpha=0.05):
    """Null band with no cross-dependence, preserving the input's own
    clustering by resampling contiguous 30-day blocks of it."""
    x = xf.to_numpy()
    y = yf.to_numpy()
    n = len(x)
    nb = int(np.ceil(n / block))
    boots = np.empty((n_boot, max_lag + 1))
    for b in range(n_boot):
        starts = RNG.integers(0, max(n - block, 1), size=nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        xs = pd.Series(x[idx % n], index=xf.index)
        boots[b] = ccf(xs, yf, max_lag)
    lo = np.nanquantile(boots, alpha / 2, axis=0)
    hi = np.nanquantile(boots, 1 - alpha / 2, axis=0)
    return lo, hi


# ---------------------------------------------------------------------------
def load():
    nat = pd.read_parquet(I / "nea_daily_national.parquet").set_index("date")
    f1 = pd.read_parquet(I / "fires_daily_2013_2025.parquet")
    f2 = pd.read_parquet(I / "fires_daily_2026.parquet")
    fires = pd.concat([f1, f2[f1.columns.intersection(f2.columns)]])
    fires = fires[~fires.index.duplicated()].sort_index()
    fc = [c for c in fires.columns if c.startswith(("fire_count", "frp_"))]
    fires.loc[~fires["fire_observed"].fillna(False), fc] = np.nan
    fires = fires.loc[C.ANALYSIS_START:C.ANALYSIS_END]
    return nat, fires


def section_distributions(nat):
    print("=" * 78)
    print("1. DISTRIBUTIONS — does the log transform earn its place?")
    print("=" * 78)
    pm = nat["pm25_mean_regional"].dropna()
    from scipy import stats
    for lab, v in [("PM2.5 (raw)", pm), ("log PM2.5", np.log(pm))]:
        print(f"  {lab:<14} mean {v.mean():7.3f}  sd {v.std():6.3f}  "
              f"skew {stats.skew(v):+6.3f}  kurtosis {stats.kurtosis(v):+7.3f}")
    _, p_raw = stats.normaltest(pm)
    _, p_log = stats.normaltest(np.log(pm))
    print(f"\n  D'Agostino normality p: raw {p_raw:.2e}, log {p_log:.2e}")
    print("  Both reject normality at n=4,566 (any test does at that size);")
    print("  what matters is that skew falls from "
          f"{stats.skew(pm):+.2f} to {stats.skew(np.log(pm)):+.2f} and the")
    print("  extreme tail stops dominating the fit. The log scale is also the")
    print("  physically right one: the chain fires x wind x dryness is")
    print("  multiplicative, so it is additive in logs.")


def section_seasonality(nat, fires):
    print("\n" + "=" * 78)
    print("2. SEASONALITY — the confound that makes prewhitening necessary")
    print("=" * 78)
    pm = nat["pm25_mean_regional"]
    fc = fires["fire_count_total"]
    m = pd.DataFrame({"pm25": pm, "fires": fc})
    g = m.groupby(m.index.month).mean()
    print(f"  {'month':>6}{'mean PM2.5':>12}{'mean fires':>12}")
    for mo, r in g.iterrows():
        print(f"  {mo:>6}{r.pm25:>12.2f}{r.fires:>12.0f}")
    r = np.corrcoef(g.pm25, g.fires)[0, 1]
    print(f"\n  correlation of the two MONTHLY CLIMATOLOGIES: {r:.3f}")
    print("  That is the confound, in one number. Two series that share this")
    print("  much seasonal shape will correlate at every lag whether or not")
    print("  one drives the other. Hence prewhitening.")


def section_ccf(nat, fires):
    print("\n" + "=" * 78)
    print("3. PREWHITENED CROSS-CORRELATION — empirical lag discovery")
    print("=" * 78)
    y = np.log(nat["pm25_mean_regional"])
    series = {
        "total": fires["fire_count_total"],
        "sumatra": fires[["fire_count_riau",
                          "fire_count_s_sumatra"]].sum(axis=1, min_count=2),
        "kalimantan": fires[["fire_count_w_kalimantan",
                             "fire_count_cs_kalimantan"]].sum(axis=1,
                                                              min_count=2),
    }
    results = {}
    for name, s in series.items():
        x = np.log1p(s)
        xf, yf, phi = prewhiten_pair(x, y)
        c = ccf(xf, yf)
        lo, hi = block_bootstrap_band(xf, yf)
        n_eff = int(pd.DataFrame({"a": xf, "b": yf}).dropna().shape[0])
        naive = 2 / np.sqrt(n_eff)
        results[name] = dict(ccf=c, lo=lo, hi=hi, n=n_eff, naive=naive)

        sig = [k for k in range(len(c)) if c[k] > hi[k]]
        peak = int(np.argmax(c))
        print(f"\n  --- {name.upper()} (n={n_eff:,}, AR({AR_ORDER}) "
              f"prewhitening) ---")
        print(f"  {'lag':>4}{'CCF':>9}{'boot 95% hi':>14}{'':>4}")
        for k in range(0, 15):
            star = " *" if c[k] > hi[k] else ""
            bar = "#" * int(max(c[k], 0) * 200)
            print(f"  {k:>4}{c[k]:>9.4f}{hi[k]:>14.4f}{star:>3} {bar}")
        print(f"  peak at lag {peak} (CCF {c[peak]:.4f})")
        print(f"  lags exceeding the block-bootstrap band: "
              f"{sig if sig else 'NONE'}")
        print(f"  naive +/-2/sqrt(n) band would be +/-{naive:.4f} — "
              f"bootstrap band is {hi[:8].mean()/naive:.1f}x wider on average,")
        print(f"  which is exactly the clustering the naive band ignores.")
    return results


def section_kalimantan(results):
    print("\n" + "=" * 78)
    print("4. KALIMANTAN'S FAIR TEST")
    print("=" * 78)
    print("  SPEC §5b reported a null for Kalimantan at its GEOMETRIC lag")
    print("  window (3-7 days, from distance / wind speed). The prewhitened")
    print("  CCF tests every lag from 0 to 21 without that assumption.\n")
    k = results["kalimantan"]
    s = results["sumatra"]
    sig_k = [i for i in range(len(k["ccf"])) if k["ccf"][i] > k["hi"][i]]
    sig_s = [i for i in range(len(s["ccf"])) if s["ccf"][i] > s["hi"][i]]
    print(f"  Sumatra   : peak lag {int(np.argmax(s['ccf']))}, "
          f"significant lags {sig_s if sig_s else 'NONE'}")
    print(f"  Kalimantan: peak lag {int(np.argmax(k['ccf']))}, "
          f"significant lags {sig_k if sig_k else 'NONE'}")
    if not sig_k:
        print("\n  -> Kalimantan shows no significant lag ANYWHERE in 0-21 days")
        print("     once season and autocorrelation are removed. The §5b null")
        print("     was not an artefact of the geometric window.")
    else:
        print(f"\n  -> Kalimantan DOES show signal at lag(s) {sig_k}, which the")
        print("     geometric window (3-7) may have missed. This would revise")
        print("     the §5b null and must be re-tested under pre-registration.")


def section_episodes(nat):
    print("\n" + "=" * 78)
    print("5. EPISODE STRUCTURE — the effective sample size")
    print("=" * 78)
    d = nat[nat.exceed_psi100].index.to_series().sort_values()
    grp = (d.diff().dt.days > C.EPISODE_GAP_DAYS + 1).cumsum()
    eps = d.groupby(grp).agg(start="min", end="max", days="size")
    print(f"  91 exceedance days form {len(eps)} episodes")
    print(f"  episode lengths: {sorted(eps.days.tolist(), reverse=True)}")
    print(f"  longest: {eps.days.max()} days  median: {eps.days.median():.0f}")
    print(f"\n  The two 2015 episodes alone hold "
          f"{eps.days.nlargest(2).sum()} of the 91 days "
          f"({eps.days.nlargest(2).sum()/91:.0%}).")
    print("  EFFECTIVE sample for the decision we care about is nearer 17")
    print("  than 91, and that is what the block bootstrap and the per-fold")
    print("  event counts in SPEC §8 exist to respect.")
    return eps


def main():
    FIG.mkdir(exist_ok=True)
    nat, fires = load()
    section_distributions(nat)
    section_seasonality(nat, fires)
    res = section_ccf(nat, fires)
    section_kalimantan(res)
    section_episodes(nat)
    np.save(FIG / "ccf_results.npy", res, allow_pickle=True)
    print("\n" + "=" * 78)
    print("Step 5 analysis complete. Status: EXPLORATORY — any lag window")
    print("adopted from this must be re-selected inside CV folds before it")
    print("can support a forecasting claim.")
    print("=" * 78)
    return res


if __name__ == "__main__":
    main()
