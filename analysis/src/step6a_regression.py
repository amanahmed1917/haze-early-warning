"""
Step 6a — the distributed-lag regression (Model E) and its diagnostics.

Specification fixed in advance: audit/PREREGISTRATION_step6.md.
Nothing here is tuned after seeing output.

MODEL E ANSWERS AQ1 AND AQ3 — *why* haze happens. It deliberately contains NO
lagged response. Adding yesterday's PM2.5 would raise R2 a long way and reduce
every physical coefficient to whatever persistence left over; the model would
fit better and explain less. Prediction is Model P's job, and the classifier's.

Everything reported with HAC(14) standard errors. Naive OLS p-values appear
once, in the diagnostics block, purely to show the size of the gap.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C

P = ROOT / "data" / "processed"
pd.set_option("display.width", 220)

# --- the pre-registered specification -------------------------------------
FIRE = ["fires_sumatra_s6", "fires_kalimantan_s6"]
WIND = ["align_sumatra_s6", "fxa_sumatra_s6",
        "align_kalimantan_s6", "fxa_kalimantan_s6"]
MET = ["sg_rain", "sg_windspeed", "sg_blh"]
SEASON = ["doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2"]
CLIMATE = ["oni"]
MODEL_E = FIRE + WIND + MET + SEASON + CLIMATE

EXPECTED_SIGN = {
    "fires_sumatra_s6": "+", "fires_kalimantan_s6": "+",
    "fxa_sumatra_s6": "+", "fxa_kalimantan_s6": "+",
    "sg_rain": "-", "sg_windspeed": "-",
    "sg_blh": "-",          # expected, but §5b already found +; see prereg
    "oni": "+",
}


def load(response="logpm25_t", train_only=True, drop_2015=False):
    d = pd.read_parquet(P / "panel_national.parquet")
    if train_only:
        d = d[d.split == "train"]
    if drop_2015:
        d = d[d.index.year != 2015]
    cols = MODEL_E + [response]
    return d[cols].dropna()


def fit(d, response="logpm25_t", cols=MODEL_E):
    X = sm.add_constant(d[cols])
    ols = sm.OLS(d[response], X).fit()
    hac = ols.get_robustcov_results(cov_type="HAC",
                                    maxlags=C.NEWEY_WEST_MAXLAGS)
    return ols, hac, ["const"] + list(cols)


def report_coefficients(hac, names, ols=None, title=""):
    print(f"\n  {title}")
    print(f"  {'term':<22}{'coef':>10}{'HAC se':>9}{'t':>8}{'HAC p':>12}"
          f"{'sign':>7}")
    for n, c, se, t, p in zip(names, hac.params, hac.bse, hac.tvalues,
                              hac.pvalues):
        want = EXPECTED_SIGN.get(n, "")
        if want:
            ok = (c < 0) if want == "-" else (c > 0)
            mark = f"  {want} ok" if ok else f"  {want} NO"
        else:
            mark = ""
        print(f"  {n:<22}{c:>10.4f}{se:>9.4f}{t:>8.2f}{p:>12.3e}{mark:>9}")


def diagnostics(ols, hac, names, d, response):
    print("\n" + "=" * 78)
    print("DIAGNOSTICS (all mandatory per pre-registration §4)")
    print("=" * 78)

    # 1. VIF
    print("\n  1. VARIANCE INFLATION FACTORS")
    X = sm.add_constant(d[MODEL_E]).to_numpy()
    vifs = [(n, variance_inflation_factor(X, i))
            for i, n in enumerate(["const"] + MODEL_E)]
    worst = 0.0
    for n, v in vifs:
        if n == "const":
            continue
        worst = max(worst, v)
        flag = "  <-- ABOVE 10" if v > 10 else ""
        print(f"     {n:<22}{v:>8.2f}{flag}")
    print(f"     worst VIF {worst:.2f} — "
          f"{'ACCEPTABLE' if worst < 10 else 'NEEDS ACTION'}")

    # 2. Breusch-Godfrey
    print("\n  2. BREUSCH-GODFREY — residual serial correlation")
    for lag in (1, 7, 14):
        lm, lmp, f, fp = acorr_breusch_godfrey(ols, nlags=lag)
        print(f"     lags 1-{lag:<3} LM = {lm:9.2f}   p = {lmp:.3e}")
    print("     Serial correlation is EXPECTED and is why HAC is the default,")
    print("     not a fallback. A rejection here is a finding, not a failure:")
    print("     it tells us naive OLS p-values are not usable.")

    # 3. naive vs HAC — the size of the gap
    print("\n  3. NAIVE OLS vs HAC STANDARD ERRORS")
    print(f"     {'term':<22}{'naive se':>10}{'HAC se':>10}{'ratio':>8}"
          f"{'naive p':>12}{'HAC p':>12}")
    # ols.* are pandas Series keyed by term NAME; hac.* are plain numpy
    # arrays keyed by POSITION. Mixing the two silently indexes the wrong
    # coefficient, so keep the access styles separate and explicit.
    for n in ["fires_sumatra_s6", "fxa_sumatra_s6", "fires_kalimantan_s6",
              "fxa_kalimantan_s6", "sg_rain"]:
        i = names.index(n)
        nse, npv = float(ols.bse[n]), float(ols.pvalues[n])
        print(f"     {n:<22}{nse:>10.4f}{hac.bse[i]:>10.4f}"
              f"{hac.bse[i]/nse:>8.2f}{npv:>12.3e}"
              f"{hac.pvalues[i]:>12.3e}")
    ratios = [hac.bse[names.index(n)] / float(ols.bse[n]) for n in MODEL_E]
    print(f"     HAC errors are {np.mean(ratios):.2f}x the naive ones on "
          f"average. Reporting naive p-values would overstate every result.")

    # 4. heteroskedasticity
    print("\n  4. BREUSCH-PAGAN — heteroskedasticity")
    bp = het_breuschpagan(ols.resid, sm.add_constant(d[MODEL_E]))
    print(f"     LM = {bp[0]:.2f}, p = {bp[1]:.3e}  "
          f"({'present' if bp[1] < 0.05 else 'not detected'}) — HAC is "
          f"robust to it as well as to autocorrelation")

    # 5. residual structure
    print("\n  5. RESIDUAL STRUCTURE")
    r = ols.resid
    from scipy import stats
    print(f"     mean {r.mean():+.2e}  sd {r.std():.4f}  "
          f"skew {stats.skew(r):+.3f}  kurtosis {stats.kurtosis(r):+.3f}")
    acf = [pd.Series(r).autocorr(lag=k) for k in (1, 2, 7, 14, 30)]
    print(f"     residual ACF at lags 1,2,7,14,30: "
          + "  ".join(f"{a:+.3f}" for a in acf))
    print(f"     R2 {ols.rsquared:.4f}   adj R2 {ols.rsquared_adj:.4f}   "
          f"n {int(ols.nobs):,}")

    # 6. influence
    print("\n  6. INFLUENCE")
    infl = ols.get_influence()
    cook = infl.cooks_distance[0]
    thr = 4 / len(cook)
    hi = np.argsort(cook)[-8:][::-1]
    print(f"     Cook's D threshold 4/n = {thr:.5f}; "
          f"{int((cook > thr).sum()):,} points exceed it "
          f"({(cook > thr).mean():.1%})")
    print(f"     most influential days:")
    for i in hi:
        print(f"       {d.index[i].date()}  D = {cook[i]:.4f}  "
              f"resid {r.iloc[i]:+.3f}")
    y2015 = d.index.year == 2015
    print(f"     2015 holds {y2015.mean():.1%} of rows but "
          f"{cook[y2015].sum()/cook.sum():.1%} of total Cook's D")


def main():
    print("=" * 78)
    print("STEP 6a — MODEL E: WHY HAZE HAPPENS (AQ1, AQ3)")
    print("=" * 78)
    print("  Specification pre-registered in audit/PREREGISTRATION_step6.md")
    print("  Response: log PM2.5 on day t. NO lagged response by design.")
    print("  Training split only; the 2026 holdout is not touched in Step 6.")

    d = load()
    ols, hac, names = fit(d)
    print(f"\n  n = {int(ols.nobs):,}   "
          f"{d.index.min().date()} .. {d.index.max().date()}")
    print(f"  R2 = {ols.rsquared:.4f}")
    report_coefficients(hac, names, ols,
                        "COEFFICIENTS (HAC(14) throughout)")

    # the AQ2 interaction, in interpretable form
    print("\n" + "=" * 78)
    print("AQ2 — DOES WIND DIRECTION MATTER MORE WHEN FIRES ARE BURNING?")
    print("=" * 78)
    for corr in ("sumatra", "kalimantan"):
        a = hac.params[names.index(f"align_{corr}_s6")]
        b = hac.params[names.index(f"fxa_{corr}_s6")]
        pb = hac.pvalues[names.index(f"fxa_{corr}_s6")]
        print(f"\n  {corr.upper()}: d(logPM2.5)/d(align) = "
              f"{a:+.4f} {b:+.4f} x log1p(fires)   [interaction p = {pb:.3e}]")
        if b > 0:
            cross = np.expm1(-a / b)
            print(f"    crosses zero at {cross:,.0f} fires/day")
            for n in (0, 10, 100, 1000):
                print(f"      {n:>5,} fires/day -> effect "
                      f"{a + b*np.log1p(n):+.4f}")

    diagnostics(ols, hac, names, d, "logpm25_t")

    # ---- mandatory robustness ----------------------------------------
    print("\n" + "=" * 78)
    print("MANDATORY ROBUSTNESS (SPEC §8, prereg §4.6-4.7)")
    print("=" * 78)
    rows = []
    for lab, kw in [("full training record", {}),
                    ("EXCLUDING 2015", dict(drop_2015=True))]:
        dd = load(**kw)
        _, h, nm = fit(dd)
        rows.append((lab, len(dd), h, nm))
    # Keep the spatial aggregation sensitivity contemporaneous: changing from
    # regional mean to regional maximum must not also change the forecast lag.
    for lab, resp in [("response = MAX regional PM2.5 (same day)", "logpm25max_t")]:
        dd = load(response=resp)
        _, h, nm = fit(dd, response=resp)
        rows.append((lab, len(dd), h, nm))

    key = ["fires_sumatra_s6", "fires_kalimantan_s6", "fxa_sumatra_s6",
           "fxa_kalimantan_s6", "sg_rain", "sg_windspeed"]
    print(f"  {'variant':<30}{'n':>7}" + "".join(f"{k.replace('_s6','')[:13]:>15}"
                                                 for k in key))
    for lab, n, h, nm in rows:
        cells = []
        for k in key:
            i = nm.index(k)
            star = "*" if h.pvalues[i] < 0.05 else " "
            cells.append(f"{h.params[i]:+.4f}{star}")
        print(f"  {lab:<30}{n:>7,}" + "".join(f"{c:>15}" for c in cells))
    print("  (* = p < 0.05 under HAC)")
    return ols, hac, names, d


if __name__ == "__main__":
    main()
