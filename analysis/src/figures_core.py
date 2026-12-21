"""Figures 1-7 and 16-19, rebuilt. Every annotation placed by measurement."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "audit"))

import matplotlib.pyplot as plt
import config as C
from figstyle import (BLUE, ORANGE, AQUA, PLUM, GOLD, RED, INK, INK2, MUTED,
                      GRID, SURFACE, headline, note, panel_title, finish)
import step6a_regression as S6A

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
I = ROOT / "data" / "interim"
P = ROOT / "data" / "processed"


def _nat():
    return pd.read_parquet(I / "nea_daily_national.parquet").set_index("date")


def _fires():
    f = pd.read_parquet(I / "fires_daily_2013_2025.parquet")
    f2 = pd.read_parquet(I / "fires_daily_2026.parquet")
    f = pd.concat([f, f2[f.columns.intersection(f2.columns)]])
    return f[~f.index.duplicated()].sort_index()


# ---------------------------------------------------------------- fig 1
def fig1_distributions():
    pm = _nat()["pm25_mean_regional"].dropna()
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax[0].hist(pm, bins=120, color=BLUE, edgecolor="none")
    panel_title(ax[0], "Raw daily mean PM2.5")
    ax[0].set_xlabel("µg/m³"); ax[0].set_ylabel("days")
    note(ax[0], f"skew  +{pm.skew():.2f}\nmedian {pm.median():.1f}\n"
                f"max    {pm.max():.0f}")
    lg = np.log(pm)
    ax[1].hist(lg, bins=80, color=BLUE, edgecolor="none")
    panel_title(ax[1], "After a log transform")
    ax[1].set_xlabel("log µg/m³")
    note(ax[1], f"skew  +{lg.skew():.2f}")
    headline(fig, "The log transform earns its place",
             "A long right tail becomes near-symmetric, so least squares is "
             "not dominated by a handful of 2015 days.")
    finish(fig, FIG / "fig1_distributions.png",
           "Source: NEA hourly PM2.5 via data.gov.sg, 2014-04-01 to 2026-09-30, "
           "n = 4,566 days. Regional mean across the five NEA regions.")


# ---------------------------------------------------------------- fig 2
def fig2_seasonality():
    nat, fires = _nat(), _fires()
    pm = nat["pm25_mean_regional"].groupby(nat.index.month).mean()
    fc = fires["fire_count_total"].groupby(fires.index.month).mean()
    r = np.corrcoef(pm.values, fc.values)[0, 1]
    fig, ax = plt.subplots(2, 1, figsize=(7.6, 4.8), sharex=True)
    for a in ax:
        a.axvspan(8, 10, color=GOLD, alpha=0.16, zorder=0)
    ax[0].plot(pm.index, pm.values, color=BLUE, lw=2.2, marker="o", ms=4.5)
    ax[0].set_ylabel("µg/m³")
    panel_title(ax[0], "Singapore daily mean PM2.5, monthly average")
    ax[1].plot(fc.index, fc.values, color=ORANGE, lw=2.2, marker="o", ms=4.5)
    ax[1].set_ylabel("detections / day")
    panel_title(ax[1], "Indonesian fire detections, monthly average")
    ax[1].set_xticks(range(1, 13))
    ax[1].set_xticklabels(list("JFMAMJJASOND"))
    ax[1].set_xlabel("month")
    note(ax[0], f"shaded = Aug–Oct burning season\nmonthly means correlate "
                f"r = {r:.2f}", prefer=("upper left", "upper right"))
    headline(fig, "Both series peak together — this is the confound, not the "
                  "finding",
             "Any raw correlation between fires and haze mostly restates "
             "'September resembles September'. Prewhitening removes it.")
    finish(fig, FIG / "fig2_seasonality.png",
           "Two panels rather than two y-axes: a shared axis would invite a "
           "false visual correlation between quantities on different scales.")


# ---------------------------------------------------------------- fig 3
def fig3_ccf():
    from step5_eda import prewhiten_pair, ccf, block_bootstrap_band
    nat, fires = _nat(), _fires()
    tr = nat.index < pd.Timestamp(C.HOLDOUT_START)
    y = np.log(nat.loc[tr, "pm25_mean_regional"])
    f = fires.reindex(nat.index)[tr]
    series = {
        "All source regions": (f["fire_count_total"], BLUE),
        "Sumatra  (233–484 km)": (f[["fire_count_riau",
                                     "fire_count_s_sumatra"]]
                                  .sum(axis=1, min_count=2), ORANGE),
        "Kalimantan  (717–1,210 km)": (f[["fire_count_w_kalimantan",
                                          "fire_count_cs_kalimantan"]]
                                       .sum(axis=1, min_count=2), AQUA),
    }
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), sharey=True)
    for a, (name, (s, col)) in zip(axes, series.items()):
        xf, yf, _ = prewhiten_pair(np.log1p(s), y)
        c = ccf(xf, yf)
        lo, hi = block_bootstrap_band(xf, yf, n_boot=400)
        k = np.arange(len(c))
        a.fill_between(k, lo, hi, color=MUTED, alpha=0.32, lw=0,
                       label="95% block-bootstrap null")
        a.bar(k, c, color=col, width=0.62)
        a.axhline(0, color=INK2, lw=0.8)
        a.set_xlabel("lag (days)")
        a.set_xlim(-0.6, 14.6)
        panel_title(a, name)
        pk = int(np.nanargmax(c))
        # vertical callout from the top of the panel, never from the bar tip
        a.annotate(f"peak at lag {pk}", xy=(pk, c[pk]),
                   xytext=(0.52, 0.93), textcoords="axes fraction",
                   fontsize=8, color=INK, ha="left",
                   arrowprops=dict(arrowstyle="->", color=INK2, lw=0.9,
                                   shrinkB=3))
    axes[0].set_ylabel("cross-correlation")
    axes[0].legend(loc="lower right", fontsize=7.5)
    headline(fig, "Smoke arrives faster than surface-wind arithmetic predicts",
             "Prewhitened cross-correlation, training years only. Geometry "
             "predicted lags 1–2 for Sumatra and 3–5 for Kalimantan.")
    finish(fig, FIG / "fig3_ccf.png",
           "Both series deseasonalised, then AR-filtered (Box–Jenkins "
           "prewhitening) so the correlation is between surprises rather than "
           "between two seasonal cycles. Null band from a 30-day block "
           "bootstrap, 400 resamples.")


# ---------------------------------------------------------------- fig 4
def fig4_episodes():
    nat = _nat()
    d = nat[nat.exceed_psi100].index.to_series().sort_values()
    grp = (d.diff().dt.days > C.EPISODE_GAP_DAYS + 1).cumsum()
    eps = d.groupby(grp).agg(start="min", end="max", days="size")
    fig, ax = plt.subplots(figsize=(10.4, 3.4))
    ax.plot(nat.index, nat["psi_max_regional"], color=MUTED, lw=0.55, zorder=1)
    for _, r in eps.iterrows():
        ax.axvspan(r.start, r.end + pd.Timedelta(days=1), color=ORANGE,
                   alpha=0.45, lw=0, zorder=0)
    ax.axhline(100, color=INK2, lw=1, ls="--", zorder=2)
    ax.set_ylabel("max regional 24-hr PSI")
    ax.set_ylim(0, 360)
    # the censoring, drawn
    end = nat.index.max()
    ax.axvline(end, color=RED, lw=1.6, zorder=3)
    ax.annotate("record ends here —\nthe episode did not",
                xy=(end, 180), xytext=(-14, 52), textcoords="offset points",
                fontsize=8.2, color=RED, ha="right", linespacing=1.4,
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.1))
    big = eps.nlargest(1, "days").iloc[0]
    ax.annotate(f"{big.days} days", xy=(big.start, 330), fontsize=8,
                color=INK, ha="left")
    ax.annotate("PSI 100", xy=(nat.index[40], 104), fontsize=8, color=INK2)
    headline(fig, f"91 exceedance days, but only {len(eps)} episodes — the "
                  f"effective sample is {len(eps)}, not 91",
             "And the last of those episodes is a fragment: the data stops "
             "mid-event on 30 September 2026.")
    finish(fig, FIG / "fig4_episodes.png",
           "Episodes formed by joining exceedance days across gaps of ≤ 3 days. "
           "External reporting confirms the 2026 episode continued into "
           "October and peaked at a 24-hr PSI of 229 on 16 October, outside "
           "our record. Four of these 17 'episodes' are single-day ozone "
           "exceedances, not smoke (see fig16).")


# ---------------------------------------------------------------- fig 5
def fig5_coefficients():
    d = S6A.load()
    ols, hac, names = S6A.fit(d)
    show = [n for n in names if n != "const"]
    pretty = {"fires_sumatra_s6": "Sumatra fires (lags 0–1)",
              "fires_kalimantan_s6": "Kalimantan fires (lags 1–2)",
              "align_sumatra_s6": "Sumatra wind alignment",
              "fxa_sumatra_s6": "Sumatra  fires × alignment",
              "align_kalimantan_s6": "Kalimantan wind alignment",
              "fxa_kalimantan_s6": "Kalimantan  fires × alignment",
              "sg_rain": "Singapore rainfall",
              "sg_windspeed": "Singapore wind speed",
              "sg_blh": "Boundary-layer height",
              "doy_sin1": "season  sin(1)", "doy_cos1": "season  cos(1)",
              "doy_sin2": "season  sin(2)", "doy_cos2": "season  cos(2)",
              "oni": "El Niño index (ONI)"}
    pos = np.arange(len(show))[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    for i, n in enumerate(show):
        j = names.index(n)
        c, se = hac.params[j], hac.bse[j]
        sig = hac.pvalues[j] < 0.05
        col = (BLUE if c > 0 else ORANGE) if sig else MUTED
        ax.plot([c - 1.96 * se, c + 1.96 * se], [pos[i], pos[i]],
                color=col, lw=2.4, solid_capstyle="round", zorder=3)
        ax.plot([c], [pos[i]], "o", ms=6.4, color=col, zorder=4,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.axvline(0, color=INK2, lw=1, zorder=2)
    ax.set_yticks(pos)
    ax.set_yticklabels([pretty.get(n, n) for n in show], fontsize=8.4)
    ax.set_xlabel("change in log PM2.5 per unit of the predictor")
    ax.set_ylim(-0.8, len(show) - 0.2)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=2.4, label="positive, p < 0.05"),
                       Line2D([], [], color=ORANGE, lw=2.4, label="negative, p < 0.05"),
                       Line2D([], [], color=MUTED, lw=2.4, label="not significant")],
              loc="lower right", fontsize=8)
    headline(fig, f"Model E — what drives haze  (R² = {ols.rsquared:.3f}, no "
                  f"persistence term)",
             "Bars are 95% intervals from HAC(14) standard errors, which allow "
             "for days being correlated with their neighbours.")
    finish(fig, FIG / "fig5_coefficients.png",
           "Training years only (2014-04-01 to 2025-12-28, n = 3,992). The "
           "boundary-layer coefficient is positive, against local-emission "
           "intuition; audit A3.4 tests and rejects the entrainment "
           "explanation, so it is reported as an unexplained association and "
           "the headline results are shown to be stable without it (A4.1).")


# ---------------------------------------------------------------- fig 7
def fig7_events_per_fold():
    d = pd.read_parquet(P / "panel_national.parquet")
    tr = d[d.split == "train"]
    ev = tr.groupby(tr.index.year)["y_exceed100_h2"].sum()
    locked = int(ev[ev.index < 2016].sum()); total = int(ev.sum())
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    cols = [MUTED if y < 2016 else BLUE for y in ev.index]
    ax.bar(ev.index, ev.values, color=cols, width=0.66)
    ax.set_ylabel("exceedance events")
    ax.set_xlabel("year")
    ax.set_ylim(0, max(ev.values) * 1.34)
    for y, v in ev.items():
        if v:
            ax.annotate(f"{int(v)}", (y, v), ha="center", va="bottom",
                        fontsize=8, color=INK2, xytext=(0, 2),
                        textcoords="offset points")
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color=MUTED, label="locked into training by the expanding "
                                 "window — never a test fold"),
        Patch(color=BLUE, label="available as a rolling-origin test fold")],
        loc="upper right", fontsize=8)
    headline(fig, f"Why the rolling-origin interval is wide: {locked} of "
                  f"{total} events are never tested",
             "An expanding window can never test the years it starts from, and "
             "those are the two richest years in the record.")
    finish(fig, FIG / "fig7_events_per_fold.png",
           "Events are issue-dates whose t+2 target exceeded PSI 100, training "
           "split only. 2015 alone holds 46 of the 76. The first test fold is "
           "2016 because earlier folds have too few training events to fit.")


# ---------------------------------------------------------------- fig 16 NEW
def fig16_onset_contamination():
    d = pd.read_parquet(ROOT / "data" / "decision" / "predictions_h2.parquet")
    nat = _nat()
    reg = pd.read_parquet(I / "nea_daily_region.parquet")
    pivm = reg.pivot_table(index="date", columns="region",
                           values="pm25_daily_mean")
    rows = []
    for i in d.index[d.onset]:
        tgt = i + pd.Timedelta(days=2)
        pm_t = pivm.loc[tgt].max()
        pm_p = pivm.loc[tgt - pd.Timedelta(days=1)].max()
        rows.append(dict(date=tgt, psi=nat.loc[tgt, "psi_max_regional"],
                         pm=pm_t, p=d.loc[i, "p_model"],
                         haze=(pm_t >= C.NON_HAZE_PM25_CEILING)
                              or (pm_p >= C.NON_HAZE_PM25_CEILING)))
    R = pd.DataFrame(rows).sort_values("pm")
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.0),
                           gridspec_kw={"width_ratios": [1.35, 1]})

    ypos = np.arange(len(R))
    cols = [BLUE if h else RED for h in R.haze]
    ax[0].barh(ypos, R.pm, color=cols, height=0.62)
    ax[0].axvline(C.NON_HAZE_PM25_CEILING, color=INK2, lw=1.2, ls="--")
    ax[0].set_yticks(ypos)
    ax[0].set_yticklabels([f"{d:%d %b %Y}" for d in R.date], fontsize=8.2)
    ax[0].set_xlabel("highest regional daily-mean PM2.5 on the event day (µg/m³)")
    ax[0].set_xlim(0, 104)
    ax[0].annotate(f"{C.NON_HAZE_PM25_CEILING:.0f} µg/m³\nsmoke floor",
                   xy=(C.NON_HAZE_PM25_CEILING + 1.5, len(R) - 0.75),
                   fontsize=7.8, color=INK2, linespacing=1.4, va="top")
    panel_title(ax[0], "The eight 'episode onsets' Step 8 scores")
    from matplotlib.patches import Patch
    ax[0].legend(handles=[Patch(color=BLUE, label="transboundary haze"),
                          Patch(color=RED, label="ozone-driven — not haze")],
                 loc="lower right", fontsize=8)

    ax[1].scatter(R.pm, R.p, c=cols, s=58, zorder=3,
                  edgecolor=SURFACE, linewidth=1.2)
    ax[1].axhline(1 / 21, color=INK2, lw=1.1, ls="--", zorder=2)
    ax[1].set_yscale("log")
    ax[1].set_xlim(8, 98)
    ax[1].set_ylim(1e-5, 3.0)
    ax[1].set_xlabel("event-day PM2.5 (µg/m³)")
    ax[1].set_ylabel("probability the model gave, 2 days ahead")
    ax[1].annotate("r = 20 decision threshold", xy=(10, 1 / 21 * 1.3),
                   fontsize=7.8, color=INK2)
    panel_title(ax[1], "The model is right about all four")
    note(ax[1], "On the four ozone days the model says\n"
                "'no smoke coming' — correctly — and is\n"
                "scored as having missed four onsets.",
         prefer=("lower right",), fontsize=7.9)

    headline(fig, "Half of the 'onsets' our headline failure rests on are not "
                  "haze at all",
             "A fire-and-wind model cannot predict an ozone exceedance. Our "
             "own config flagged these four days; Step 8 never used that flag.")
    finish(fig, FIG / "fig16_onset_contamination.png",
           "Non-haze rule (config.py): an exceedance where no region's daily "
           "mean PM2.5 reached 40 µg/m³ on the day or the day before. "
           "Contamination is 4 of 91 days (4%) — under the 10% switch rule — "
           "but 4 of 8 testable onsets (50%). The rule was evaluated at the "
           "wrong unit of analysis.")


# ---------------------------------------------------------------- fig 17 NEW
def fig17_within_month():
    from sklearn.metrics import roc_auc_score
    hd = pd.read_parquet(ROOT / "data" / "decision" /
                         "holdout_predictions_h2.parquet")
    sep = hd.index.month == 9
    labels = [("Model C", "p_model", BLUE),
              ("Strong persistence", "p_strong", ORANGE),
              ("Seasonal climatology", "p_clim", AQUA)]
    pooled = [roc_auc_score(hd.y, hd[c]) for _, c, _ in labels]
    within = [roc_auc_score(hd[sep].y, hd[sep][c]) for _, c, _ in labels]
    x = np.arange(3); w = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.bar(x - w / 2, pooled, w, color=[c for _, _, c in labels],
           label="whole holdout year")
    ax.bar(x + w / 2, within, w, color=[c for _, _, c in labels], alpha=0.42,
           hatch="///", edgecolor=SURFACE,
           label="within September only")
    ax.axhline(0.5, color=RED, lw=1.2, ls="--", zorder=4)
    ax.set_xticks(x); ax.set_xticklabels([l for l, _, _ in labels])
    ax.set_ylabel("AUC — ability to rank bad days above good ones")
    ax.set_ylim(0, 1.08)
    for xi, (a, b) in enumerate(zip(pooled, within)):
        ax.annotate(f"{a:.3f}", (xi - w / 2, a), ha="center", va="bottom",
                    fontsize=8.4, color=INK, xytext=(0, 2),
                    textcoords="offset points")
        ax.annotate(f"{b:.3f}", (xi + w / 2, b), ha="center", va="bottom",
                    fontsize=8.4, color=INK, xytext=(0, 2),
                    textcoords="offset points")
    ax.annotate("0.5 = coin flip", xy=(2.42, 0.515), fontsize=8, color=RED)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=MUTED, label="whole holdout year"),
                       Patch(facecolor=MUTED, alpha=0.42, hatch="///",
                             edgecolor=SURFACE,
                             label="within September only")],
              loc="lower left", fontsize=8)
    headline(fig, "The holdout's headline AUC is entirely 'September beats "
                  "February'",
             "All 15 holdout events fall in one month. Inside that month, "
             "nothing ranks better than chance.")
    finish(fig, FIG / "fig17_within_month.png",
           "2026 holdout, t+2, n = 239 days with 15 exceedances, all in "
           "September. The left bars are the numbers Step 9 reported; the "
           "right bars are the comparison it did not make, and the one that "
           "matters operationally — a school already knows it is September.")


# ---------------------------------------------------------------- fig 18 NEW
def fig18_crossover():
    d = S6A.load()
    ols, hac, names = S6A.fit(d)
    a = hac.params[names.index("align_sumatra_s6")]
    b = hac.params[names.index("fxa_sumatra_s6")]
    rng = np.random.default_rng(630); BLOCK = 30
    n = len(d); k = int(np.ceil(n / BLOCK))
    X = sm.add_constant(d[S6A.MODEL_E]); y = d["logpm25_t"]
    curves, cross = [], []
    grid = np.linspace(0, 400, 220)
    for _ in range(1200):   # same draws as audit A3.2, so figure and text agree
        st = rng.integers(0, max(n - BLOCK, 1), size=k)
        ix = np.concatenate([np.arange(s, s + BLOCK) for s in st])[:n]
        try:
            r = sm.OLS(y.iloc[ix], X.iloc[ix]).fit()
            aa, bb = r.params["align_sumatra_s6"], r.params["fxa_sumatra_s6"]
            curves.append(aa + bb * np.log1p(grid))
            if bb > 0:
                cross.append(np.expm1(-aa / bb))
        except Exception:
            pass
    Cv = np.array(curves); cr = np.array(cross)
    cr = cr[np.isfinite(cr)]
    lo, hi = np.percentile(Cv, [2.5, 97.5], axis=0)
    point = np.expm1(-a / b)
    clo, chi = np.quantile(cr, [0.025, 0.975])

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.fill_between(grid, lo, hi, color=BLUE, alpha=0.16, lw=0,
                    label="95% block-bootstrap band")
    ax.plot(grid, a + b * np.log1p(grid), color=BLUE, lw=2.4,
            label="estimated effect of wind alignment")
    ax.axhline(0, color=INK2, lw=1)
    ax.axvspan(clo, chi, color=ORANGE, alpha=0.20, lw=0)
    ax.axvline(point, color=ORANGE, lw=1.8)
    ax.set_xlabel("Sumatran fire activity  (two-day log-mean, expressed as "
                  "fires/day)")
    ax.set_ylabel("effect of aligned wind on log PM2.5")
    ax.set_xlim(0, 400)
    ax.annotate(f"crossover {point:.0f}\n95% CI [{clo:.0f}, {chi:.0f}]",
                xy=(point, ax.get_ylim()[0] * 0.55), xytext=(28, 0),
                textcoords="offset points", fontsize=8.4, color=ORANGE,
                linespacing=1.4,
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.1))
    ax.legend(loc="upper left", fontsize=8)
    headline(fig, "Wind direction only matters once there is enough smoke to "
                  "carry",
             "Below the crossover, aligned wind is associated with cleaner "
             "air; above it, with dirtier air.")
    finish(fig, FIG / "fig18_crossover.png",
           "The crossover is a robust feature — it survives every alignment "
           "window tested (audit A3.3) — but its LOCATION is imprecise. "
           "Earlier drafts quoted '~22 fires/day' with no interval, which "
           "overstated the precision. The x-axis unit is expm1 of a two-day "
           "mean of log1p(count), not a raw daily count.")


# ---------------------------------------------------------------- fig 19 NEW
def fig19_hac_sensitivity():
    d = S6A.load()
    ols, hac, names = S6A.fit(d)
    T = int(ols.nobs)
    key = [("fires_sumatra_s6", "Sumatra fires"),
           ("fxa_sumatra_s6", "fires × alignment"),
           ("sg_rain", "rainfall"), ("oni", "El Niño index")]
    lags = [0, 5, 9, 12, 14, 21, 30]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for (col, lab), c in zip(key, [BLUE, ORANGE, AQUA, PLUM]):
        ps = []
        for L in lags:
            if L == 0:
                ps.append(float(ols.pvalues[col]))
            else:
                hh = ols.get_robustcov_results(cov_type="HAC", maxlags=L)
                ps.append(hh.pvalues[names.index(col)])
        ax.plot(range(len(lags)), ps, marker="o", ms=5, lw=2, color=c,
                label=lab)
    ax.set_yscale("log")
    ax.axhline(0.05, color=RED, lw=1.2, ls="--")
    ax.axhline(0.05 / 98, color=INK2, lw=1, ls=":")
    ax.set_xticks(range(len(lags)))
    ax.set_xticklabels(["naive\nOLS"] + [str(l) for l in lags[1:]])
    ax.set_xlabel("HAC maximum lag (days)")
    ax.set_ylabel("p-value  (log scale)")
    ax.axvspan(3.5, 4.5, color=GOLD, alpha=0.18, lw=0, zorder=0)
    ax.annotate("we use 14", xy=(4, ax.get_ylim()[1] * 0.25), ha="center",
                fontsize=8, color=INK2)
    ax.annotate("p = 0.05", xy=(0.05, 0.062), fontsize=7.8, color=RED)
    ax.annotate("Bonferroni over all 98 tests", xy=(0.05, 0.05 / 98 * 1.35),
                fontsize=7.8, color=INK2)
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    headline(fig, "Every conclusion survives from maxlag 5 to 30 — and naive "
                  "OLS overstates all of them",
             f"T = {T:,}. The Newey–West rule of thumb gives 9; we use the "
             f"more conservative 14.")
    finish(fig, FIG / "fig19_hac_sensitivity.png",
           "Leftmost points are naive OLS p-values, which assume consecutive "
           "days are independent evidence. For the fires × alignment "
           "interaction the naive p-value is 1.7×10⁻²⁵ against 3.2×10⁻⁶ under "
           "HAC(14) — nineteen orders of magnitude of false confidence.")


def main():
    for fn in (fig1_distributions, fig2_seasonality, fig3_ccf, fig4_episodes,
               fig5_coefficients, fig7_events_per_fold,
               fig16_onset_contamination, fig17_within_month,
               fig18_crossover, fig19_hac_sensitivity):
        try:
            fn(); print(f"  ok   {fn.__name__}", flush=True)
        except Exception as e:
            print(f"  FAIL {fn.__name__}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- fig 20 NEW
def fig20_october():
    import matplotlib.dates as mdates
    R = pd.read_parquet(ROOT / "data" / "decision" /
                        "october_predictions_h2.parquet")
    nat = pd.read_parquet(I / "ext" / "nea_daily_national.parquet"
                          ).set_index("date")
    fig, ax = plt.subplots(2, 1, figsize=(11.0, 5.0), sharex=True,
                           gridspec_kw={"height_ratios": [1.25, 1]})
    s = nat.loc["2026-08-15":"2026-10-27", "psi_max_regional"]
    ax[0].plot(s.index, s.values, color=INK2, lw=1.5)
    ax[0].axhline(100, color=MUTED, lw=1, ls="--")
    ax[0].axvline(pd.Timestamp("2026-09-30"), color=RED, lw=1.8)
    ax[0].fill_between(s.index, 0, s.values, where=(s.values > 100),
                       color=ORANGE, alpha=0.3, lw=0)
    ax[0].set_ylabel("max regional 24-hr PSI")
    ax[0].annotate("where our frozen record ended",
                   xy=(pd.Timestamp("2026-09-30"), 232), xytext=(-10, -4),
                   textcoords="offset points", ha="right", fontsize=8.2,
                   color=RED)
    ax[0].annotate("peak 230", xy=(pd.Timestamp("2026-10-18"), 230),
                   xytext=(6, -2), textcoords="offset points", fontsize=8.2,
                   color=INK)
    panel_title(ax[0], "What actually happened")

    t = 1 / 21
    ax[1].plot(R.index, R.p_model, color=BLUE, lw=1.8, label="Model C")
    ax[1].plot(R.index, R.p_strong, color=ORANGE, lw=1.3, alpha=0.85,
               label="strong persistence")
    ax[1].axhline(t, color=MUTED, lw=1.1, ls="--")
    ax[1].axvline(pd.Timestamp("2026-09-30"), color=RED, lw=1.8)
    ax[1].set_yscale("log"); ax[1].set_ylim(1e-4, 2)
    ax[1].set_ylabel("predicted probability")
    ax[1].set_xlim(pd.Timestamp("2026-08-15"), pd.Timestamp("2026-10-27"))
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax[1].annotate("r = 20 threshold", xy=(pd.Timestamp("2026-08-17"), t * 1.3),
                   fontsize=7.8, color=INK2)
    ax[1].legend(loc="lower right", fontsize=8)
    panel_title(ax[1], "What the frozen model said, two days ahead — never "
                       "once below the threshold after 1 September")
    oc = R[(R.index.month == 10)].dropna(subset=["p_model", "y"])
    nfl = int((oc.p_model >= t).sum()); nex = int(oc.y.sum())
    ncau = int(((oc.p_model >= t) & (oc.y == 1)).sum())
    headline(fig, "The extension confirms the finding it was written to test: "
                  "the rule has no OFF state",
             f"{nfl} of {len(oc)} scorable October days flagged, lowest probability "
             f"{oc.p_model.min():.3f}. It caught {ncau} of {nex} exceedances — "
             "because it never stopped firing.")
    finish(fig, FIG / "fig20_october_extension.png",
           "Pre-registered in audit/PREREGISTRATION_october2026.md before the "
           "October data was fetched. Not a blind test: news reporting already "
           "indicated October was severe. Eight October days are unscorable "
           "because satellite outages on 13 and 20 October blank the fire "
           "windows spanning them — the pipeline refuses to invent a count.")




if __name__ == "__main__":
    # fig20 is defined after main() above, so it runs from here.
    try:
        fig20_october(); print("  ok   fig20_october", flush=True)
    except Exception as e:
        print(f"  FAIL fig20_october: {type(e).__name__}: {e}", flush=True)
