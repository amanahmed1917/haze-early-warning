"""Draw every chart in figures/ from the data files, in one style.

Rules (CLAUDE.md): one message per chart; the title is the takeaway with its
numbers taken from data/headline_numbers.json, and an assert recomputes each
title number from the data actually plotted, so a title cannot disagree with
its chart. Teal highlights, grey gives context, amber only marks a warning.

Run from the project root, after make_numbers.py:  python make_charts.py
"""
from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA, FIG = ROOT / "data", ROOT / "figures"
LOGS = ROOT / "analysis" / "audit" / "runlogs"
FIG.mkdir(exist_ok=True)

# ---- style -----------------------------------------------------------------
TEAL, SLATE, COAL = "#0f766e", "#1f2937", "#374151"
GREY, LIGHT, AMBER = "#9ca3af", "#d1d5db", "#b45309"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "sans-serif"],
    "font.size": 13, "axes.titlesize": 13, "axes.labelsize": 13,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
    "text.color": SLATE, "axes.labelcolor": COAL, "xtick.color": COAL,
    "ytick.color": COAL, "axes.edgecolor": LIGHT, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": LIGHT, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})
W, H = 10, 6.2          # inches; shown at ~100% width, so 12 pt stays 12 pt

N = json.loads((DATA / "headline_numbers.json").read_text())
assert N["all_pass"], "make_numbers.py reports a FAIL; fix that before drawing"
V = {k: r["value"] for k, r in N["numbers"].items()}
SRC = {k: r["source"] for k, r in N["numbers"].items()}


def short(src: str) -> str:
    return src.replace("analysis/audit/runlogs/", "runlog ")


def finish(fig, title, read, source, name, extra=0.0, left=0.09):
    """Title (the takeaway), one 'how to read' line, source line, save."""
    fig.text(0.02, 0.975, textwrap.fill(title, 72), ha="left", va="top",
             fontsize=17, fontweight="bold", color=SLATE)
    n_lines = textwrap.fill(title, 72).count("\n") + 1
    fig.text(0.02, 0.975 - 0.058 * n_lines, textwrap.fill(read, 105), ha="left",
             va="top", fontsize=12.5, color=COAL)
    fig.text(0.02, 0.015, textwrap.fill("Source: " + source, 120), ha="left",
             va="bottom", fontsize=12, color=COAL)
    n_read = textwrap.fill(read, 105).count("\n") + 1
    top = 0.975 - 0.058 * n_lines - 0.042 * n_read - 0.035 - extra
    fig.subplots_adjust(top=top, bottom=0.2 if len(source) > 120 else 0.16,
                        left=left, right=0.97)
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print("saved figures/" + name + ".png")


# ---- data --------------------------------------------------------------------
daily = pd.read_csv(DATA / "haze_daily.csv", parse_dates=["date"], index_col="date")
panel = pd.read_parquet(DATA / "panel_national_ext.parquet")
pred = pd.read_parquet(DATA / "predictions_h2.parquet")
hold = pd.read_parquet(DATA / "holdout_predictions_h2.parquet")
octo = pd.read_parquet(DATA / "october_predictions_h2.parquet")
ccf = np.load(DATA / "ccf_results.npy", allow_pickle=True).item()
reg = pd.read_parquet(DATA / "regime_probabilities.parquet")
RECORD_END = pd.Timestamp("2026-09-30")
R20 = 1 / 21
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


# =============================================================================
# 1. Monthly PM2.5 and fires (two panels, never two y-axes)
# =============================================================================
def chart1():
    rec = daily.loc[:RECORD_END]
    pm = rec.groupby(rec.index.month).pm25_t.mean()
    # fires: 2014-2025 only; 2026 uses a different product (DATA_DICTIONARY.md)
    f = rec.loc[:"2025-12-31"]
    fires = f.groupby(f.index.month).fire_count_total.mean()   # NaN days skipped
    assert pm.idxmax() == 9 and fires.idxmax() == 9, "the title says both peak in September"
    fig, axes = plt.subplots(1, 2, figsize=(W, H))
    for ax, s, lab in [(axes[0], pm, "Mean PM2.5 (µg/m³)"),
                       (axes[1], fires, "Mean fire detections per day")]:
        ax.bar(range(1, 13), s.values, color=[TEAL if m == 9 else GREY for m in s.index],
               width=0.78)
        ax.set_xticks(range(1, 13), [m[0] for m in MONTHS])
        ax.set_title(lab, loc="left", color=SLATE, fontsize=13.5, fontweight="bold")
        ax.grid(axis="x", visible=False)
    finish(fig,
           "PM2.5 and fires both peak in September, so a seasonal match alone proves nothing",
           "Each bar is a calendar month averaged over the record. Any two things that rise in "
           "September will look related; the lag and regression charts test whether fires actually drive PM2.5.",
           "NEA via data.gov.sg (PM2.5, Apr 2014 to Sep 2026); NASA FIRMS VIIRS (fires, 2014 to 2025; "
           "2026 excluded because the fire product changes mid-year). Unobserved fire days left out, not zero.",
           "01_monthly_pm25_fires", extra=0.04)


# =============================================================================
# 2. Episode timeline
# =============================================================================
def chart2():
    rec = daily.loc[:RECORD_END]
    ex = rec.index[rec.psi_t > 100]
    eps = [[ex[0]]]
    for d in ex[1:]:
        (eps[-1].append(d) if (d - eps[-1][-1]).days <= 4 else eps.append([d]))
    assert len(ex) == V["exceed_days"] and len(eps) == V["episodes"]
    assert sum(len(e) for e in eps) == V["exceed_days"]
    octx = daily.loc["2026-10-01":].query("psi_t > 100")
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(W, H + 1.2),
                                  gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.55))
    ax.plot(daily.index, daily.psi_t, color=LIGHT, lw=0.7, zorder=1)
    ax.axhline(100, color=COAL, lw=1, ls="--", zorder=2)
    ax.text(pd.Timestamp("2017-06-01"), 108, "PSI 100: unhealthy", color=COAL, fontsize=12)
    ax.scatter(ex, rec.loc[ex, "psi_t"], s=14, color=TEAL, zorder=3)
    if len(octx):
        ax.scatter(octx.index, octx.psi_t, s=18, facecolor="white", edgecolor=TEAL, lw=1.2, zorder=3)
        ax.text(pd.Timestamp("2026-09-20"), 300, "Oct 2026\n(hollow; not\nin the 91)",
                fontsize=12, color=COAL, ha="right", va="top")
    ax.set_ylabel("Daily PSI")
    ax.set_xlim(pd.Timestamp("2014-03-01"), pd.Timestamp("2026-12-15"))
    ax.set_ylim(0, 345)
    ax.grid(axis="x", visible=False)
    ax.set_title("Highest regional 24-hr PSI each day; teal = above 100", loc="left",
                 fontsize=13.5, fontweight="bold")
    lens = [len(e) for e in eps]
    longest = max(eps, key=len)
    ax2.bar(range(1, len(eps) + 1), lens, color=TEAL, width=0.7)
    for i, n_ in enumerate(lens, start=1):
        ax2.text(i, n_ + 0.8, str(i), ha="center", va="bottom", fontsize=12, color=COAL)
    ax2.set_ylim(0, max(lens) + 9)
    ax2.set_xticks(range(1, len(eps) + 1), [e[0].strftime("%b\n’%y") for e in eps], fontsize=12)
    ax2.set_ylabel("Days")
    ax2.grid(axis="x", visible=False)
    ax2.set_title(f"The {len(eps)} episodes, numbered, by start month: days above 100 in each", loc="left",
                  fontsize=13.5, fontweight="bold")
    finish(fig,
           f"{V['exceed_days']} unhealthy days formed just {V['episodes']} episodes, "
           f"so there are {V['episodes']} events to learn from, not {V['exceed_days']}",
           "Days within 3 days of each other count as one episode. The longest, starting "
           f"{longest[0].strftime('%b %Y')}, holds {len(longest)} of the {V['exceed_days']} days.",
           f"NEA via data.gov.sg; counts verified in {short(SRC['exceed_days'])} and {short(SRC['episodes'])}. "
           "Record Apr 2014 to Sep 2026.",
           "02_episode_timeline", extra=0.04)


# =============================================================================
# 3. Fire-to-PM2.5 lag (prewhitened CCF)
# =============================================================================
def chart3():
    lags = np.arange(8)
    assert int(np.argmax(ccf["sumatra"]["ccf"])) == V["lag_sumatra"] == 0
    assert int(np.argmax(ccf["kalimantan"]["ccf"])) == V["lag_kalimantan"] == 1
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
    for ax, k, lab in [(axes[0], "sumatra", "Sumatra"), (axes[1], "kalimantan", "Kalimantan")]:
        c, hi, lo = (np.asarray(ccf[k][x])[: len(lags)] for x in ("ccf", "hi", "lo"))
        ax.fill_between(lags, lo, hi, color=LIGHT, alpha=0.6, lw=0, step="mid",
                        label="95% band if no link")
        ax.bar(lags, c, width=0.62, color=[TEAL if i == np.argmax(c) else GREY for i in lags])
        ax.axhline(0, color=COAL, lw=0.8)
        ax.set_xticks(lags)
        ax.set_xlabel("Fires this many days before the PM2.5 day")
        ax.set_title(lab, loc="left", fontweight="bold", fontsize=13.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Correlation (after prewhitening)")
    axes[0].legend(frameon=False, loc="upper right")
    k = np.asarray(ccf["kalimantan"]["ccf"])
    assert 0 < k[1] - max(k[0], k[2]) < 0.02, "title says Kalimantan's one-day peak is only slight"
    for reg_ in ("sumatra", "kalimantan"):   # the subtitle says some grey bars are above the band
        c_, hi_ = np.asarray(ccf[reg_]["ccf"])[:8], np.asarray(ccf[reg_]["hi"])[:8]
        assert sum(c_[i] > hi_[i] for i in range(8) if i != np.argmax(c_)) >= 1
    finish(fig,
           "Sumatran fires track PM2.5 most strongly on the same day; Kalimantan's peak is "
           "one day earlier, but only slightly",
           "Bar height: correlation between fire counts and PM2.5 at each delay, after prewhitening. "
           "Teal = strongest lag; grey bars above the band are also real, just weaker.",
           f"data/ccf_results.npy (step 5); window choice logged in {short(SRC['lag_sumatra'])}. Lags 0 to 7 of 21 shown.",
           "03_fire_pm25_lag", extra=0.04)


# =============================================================================
# 4. Wind-by-fires crossover
# =============================================================================
MODEL_E = ["fires_sumatra_s6", "fires_kalimantan_s6", "align_sumatra_s6", "fxa_sumatra_s6",
           "align_kalimantan_s6", "fxa_kalimantan_s6", "sg_rain", "sg_windspeed", "sg_blh",
           "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2", "oni"]


def chart4():
    tr = panel[panel.split == "train"][MODEL_E + ["logpm25_t"]].dropna()
    ols = sm.OLS(tr.logpm25_t, sm.add_constant(tr[MODEL_E])).fit()
    a, b = ols.params["align_sumatra_s6"], ols.params["fxa_sumatra_s6"]
    cross = float(np.expm1(-a / b))
    assert round(cross) == round(V["crossover"]) == 16
    lo, hi = V["crossover_lo"], V["crossover_hi"]
    # x axis is log(1 + fires), the scale the model uses, labelled in fires/day
    F = np.linspace(0, np.log1p(1000), 300)
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axvspan(np.log1p(lo), np.log1p(hi), color=LIGHT, alpha=0.55, lw=0)
    ax.axhline(0, color=COAL, lw=0.8)
    ax.plot(F, a + b * F, color=TEAL, lw=2.4)
    ax.scatter([np.log1p(cross)], [0], s=60, color=TEAL, zorder=3, edgecolor="white", lw=2)
    ax.text(np.log1p(cross) - 0.15, 0.05, f"≈{round(cross)} fires/day\n95% interval {lo:.0f} to {hi:.0f}",
            fontsize=12.5, color=SLATE, ha="right")
    ax.text(1.2, -0.305, "Below zero: wind from Sumatra\nbrings cleaner air", fontsize=12, color=COAL)
    ax.text(5.3, 0.05, "Above zero: it\nbrings smoke", fontsize=12, color=COAL)
    ticks = [0, 1, 10, 100, 1000]
    ax.set_xticks(np.log1p(ticks), ["0", "1", "10", "100", "1,000"])
    ax.set_xlim(0, np.log1p(1000))
    ax.set_ylim(-0.32, 0.34)
    ax.set_xlabel("Sumatran fires per day (two-day log-mean, log scale)")
    ax.set_ylabel("Effect of wind alignment on log PM2.5")
    finish(fig,
           f"Wind from Sumatra raises PM2.5 only once fires pass about {round(cross)} a day "
           f"(95% interval {lo:.0f} to {hi:.0f})",
           "The line shows how much wind blowing from Sumatra toward Singapore changes PM2.5, "
           "at each fire level. The shaded band is the uncertainty in where it crosses zero.",
           f"OLS refit of the pre-registered model on data/panel_national_ext.parquet (R² {V['r2']}, "
           f"HAC errors); interval from 1,200 block-bootstrap refits, {short(SRC['crossover_lo'])} (not re-run).",
           "04_wind_crossover")


# =============================================================================
# 5. Two-day AUC
# =============================================================================
def chart5():
    m, cl, sp = (roc_auc_score(pred.y, pred.p_model), V["auc_clim"],
                 roc_auc_score(pred.y, pred.p_persist))
    assert round(m, 3) == V["auc_model"] and round(sp, 3) == V["auc_strong_persist"]
    rows = [("Strong persistence\n(today's air only)", V["auc_strong_persist"], GREY),
            ("Model (fires, wind,\nweather, today's air)", V["auc_model"], TEAL),
            ("Calendar alone\n(climatology)", cl, GREY)]
    fig, ax = plt.subplots(figsize=(W, H))
    for i, (lab, v, c) in enumerate(rows):
        ax.plot([0.5, v], [i, i], color=LIGHT, lw=2, zorder=1)
        ax.scatter(v, i, s=170, color=c, zorder=3, edgecolor="white", lw=2)
        ax.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=13, fontweight="bold")
    ax.scatter(V["auc_fold_mean"], 1, s=120, facecolor="white", edgecolor=TEAL, lw=2, zorder=3)
    ax.annotate(f"{V['auc_fold_mean']:.3f}: average of the yearly scores", xy=(V["auc_fold_mean"], 1),
                xytext=(V["auc_fold_mean"] - 0.15, 1.38), fontsize=12, color=COAL,
                arrowprops=dict(arrowstyle="-", color=GREY))
    ax.set_yticks(range(3), [r[0] for r in rows])
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(-0.6, 2.6)
    ax.invert_yaxis()
    ax.set_xlabel("AUC, two days ahead (0.5 = coin toss, 1 = perfect ranking)")
    ax.grid(axis="y", visible=False)
    finish(fig,
           f"Two days ahead, the model (AUC {V['auc_model']:.3f}) does not beat "
           f"today's air quality alone ({V['auc_strong_persist']:.3f})",
           "AUC is the chance a randomly chosen haze day is ranked above a randomly chosen clear day. "
           "The hollow dot scores each year separately and averages them.",
           f"Rolling-origin predictions 2016 to 2025, data/predictions_h2.parquet; "
           f"{short(SRC['auc_model'])}, {short(SRC['auc_strong_persist'])}, {short(SRC['auc_fold_mean'])}.",
           "05_two_day_auc", left=0.25)


# =============================================================================
# 6. Cost-ratio trade-off
# =============================================================================
def log_onset_table():
    lines = (LOGS / "08_step8.txt").read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if "--- ONSET (" in l)
    rows = {}
    for l in lines[i + 2:i + 10]:
        p = l.split()
        rows[int(p[0])] = (int(p[2]), int(p[3]))   # flagged, caught
    return rows


def chart6():
    ons = pred[~pred.continuation]
    years = V["onset_subset_years"]
    logged = log_onset_table()
    pts = []
    for r, (fl, ca) in logged.items():
        f = ons.p_model > 1 / (1 + r)
        assert (int(f.sum()), int((f & ons.onset).sum())) == (fl, ca), f"r={r} differs from 08_step8.txt"
        pts.append((r, fl / years, ca))
    assert (logged[20][0], logged[20][1]) == (V["r20_flagged"], V["r20_onsets_caught"])
    fig, ax = plt.subplots(figsize=(W, H))
    xs, ys = [p[1] for p in pts], [p[2] for p in pts]
    ax.plot(xs, ys, color=GREY, lw=1.6, zorder=1)
    for r, x, y in pts:
        hl = r == 20
        ax.scatter(x, y, s=150 if hl else 70, color=TEAL if hl else GREY, zorder=3,
                   edgecolor="white", lw=2)
        dx, dy, va = {2: (1.08, 0.12, "bottom"), 3: (0.92, 0.15, "bottom")}.get(r, (1.08, -0.08, "top"))
        ax.text(x * dx, y + dy, f"r = {r}", fontsize=12, color=SLATE if hl else COAL,
                fontweight="bold" if hl else "normal", va=va, ha="right" if r == 3 else "left")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100], ["0.5", "1", "2", "5", "10", "20", "50", "100"])
    ax.set_yticks(range(0, 9))
    ax.set_ylim(-0.3, 8.7)
    ax.axhline(V["onsets_total"], color=COAL, lw=1, ls="--")
    ax.text(0.55, V["onsets_total"] + 0.08, f"all {V['onsets_total']} onsets", fontsize=12, color=COAL, va="bottom")
    ax.set_xlabel("Cancelled days per year (derived: flagged days ÷ 9.2 years)")
    ax.set_ylabel(f"Episode onsets caught (of {V['onsets_total']})")
    finish(fig,
           f"At r = 20 the rule cancels about {V['r20_cancel_per_year']:.1f} days a year "
           f"to catch {V['r20_onsets_caught']} of {V['onsets_total']} onsets: "
           f"{V['r20_cancel_per_onset']:.1f} cancellations per onset caught",
           "r is how many cancelled days you would trade to avoid one missed haze day. It is HYPOTHETICAL: "
           "a school's value judgement, not data. Each dot is one r; the rule cancels when p > 1/(1+r).",
           f"Onset subset of data/predictions_h2.parquet ({V['onset_subset_days']:,} days); every point asserted "
           f"against {short(SRC['r20_flagged'])}. Per-year figures derived. Counting every day, r = 20 raises "
           f"{V['r20_flagged_pooled']} alerts (≈{V['r20_alerts_per_year_pooled']:.1f} a year, derived).",
           "06_cost_ratio_tradeoff")


# =============================================================================
# 7. 2026 holdout timeline
# =============================================================================
def chart7():
    d = octo.copy()
    d["target"] = d.index + pd.Timedelta(days=2)
    sep = hold[hold.index.month == 9]
    assert len(sep) == V["sep_days"] and int((sep.p_model >= R20).sum()) == V["sep_flagged_r20"]
    # October file must reproduce the sealed holdout on the shared 239 days
    # (they differ only by float rounding, ~1e-16).
    assert np.allclose(hold.p_model.values, octo.loc[hold.index, "p_model"].values, atol=1e-12, rtol=0)
    # Gaps: a forecast issued on day t needs fire counts for days t-2..t. If any of
    # those days has no fire observation the row has no features and the scoring
    # script drops it (analysis/audit/recheck/oct_score.py, dropna). Assert that
    # this explains every missing date and no scored one.
    issue_all = pd.date_range(octo.index.min(), octo.index.max())
    unobs = set(daily.index[~daily.fire_observed.astype(bool)])
    needs_gap = pd.Series([any(t - pd.Timedelta(days=j) in unobs for j in range(3)) for t in issue_all],
                          index=issue_all)
    assert set(issue_all[needs_gap]) == set(issue_all.difference(octo.index)), "gap rule does not explain the gaps"
    lo, hi = pd.Timestamp("2026-08-15"), daily.index.max()
    days = pd.date_range(lo, hi)
    dd = d.set_index("target").reindex(days)            # NaN on unscored days: lines break, no interpolation
    actual = (daily.loc[days, "psi_t"] > 100)
    scored = dd.p_model.notna()
    assert (actual[scored].astype(int).values == dd.y[scored].astype(int).values).all()
    gap_days = days[~scored & (days <= octo.index.max() + pd.Timedelta(days=2))]
    runs = []
    for g in gap_days:
        (runs[-1].append(g) if runs and (g - runs[-1][-1]).days == 1 else runs.append([g]))
    calls = scored & (dd.p_model >= R20)
    sep_t = sep.index + pd.Timedelta(days=2)
    fig, (ax, axb, axc) = plt.subplots(3, 1, figsize=(W, H + 0.9), sharex=True,
                                       gridspec_kw=dict(height_ratios=[5, 0.8, 0.8], hspace=0.12))
    for a in (ax, axb, axc):
        a.axvspan(sep_t.min() - pd.Timedelta(hours=12), sep_t.max() + pd.Timedelta(hours=12),
                  color=AMBER, alpha=0.07, lw=0)
        for r in runs:
            a.axvspan(r[0] - pd.Timedelta(hours=12), r[-1] + pd.Timedelta(hours=12),
                      facecolor="white", edgecolor=LIGHT, hatch="///", lw=0, zorder=0.5)
        a.axvline(pd.Timestamp("2026-10-01") - pd.Timedelta(hours=12), color=COAL, lw=0.9)
        a.grid(axis="x", visible=False)
    ax.plot(days, dd.p_strong, color=GREY, lw=1.6, label="Strong persistence")
    ax.plot(days, dd.p_model, color=TEAL, lw=2.4, label="Model")
    ax.axhline(R20, color=COAL, lw=1, ls="--")
    ax.text(hi, R20 + 0.02, "cancel line, r = 20", fontsize=12, color=COAL, ha="right", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=4)
    for r in runs:
        mid = r[0] + (r[-1] - r[0]) / 2
        ax.text(mid, 0.5, "no scored forecast", rotation=90, ha="center", va="center", fontsize=12,
                color=COAL, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.text(sep_t.min() + pd.Timedelta(days=1), 0.99,
            f"The rule never says go ahead:\ncancel on all {V['sep_flagged_r20']} of {V['sep_days']}\n"
            "forecasts issued in September", fontsize=12, color=AMBER, fontweight="bold", va="top")
    div = pd.Timestamp("2026-10-01") - pd.Timedelta(hours=12)
    ax.text(div - pd.Timedelta(days=1), 1.04, "Sealed holdout", ha="right", va="bottom", fontsize=12.5,
            color=SLATE, fontweight="bold")
    ax.text(div + pd.Timedelta(days=1), 1.04, "October extension\n(scored afterwards)", ha="left",
            va="bottom", fontsize=12.5, color=SLATE, fontweight="bold")
    ax.set_ylim(0, 1.03)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Probability PSI > 100\ntwo days ahead")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.8))
    for a, mask, lab, col in [(axb, actual, "Actual PSI > 100", SLATE),
                              (axc, calls, "Rule says cancel\n(r = 20)", TEAL)]:
        a.bar(days[mask.values], 0.7, bottom=0.15, width=0.75, color=col, zorder=3)
        a.set_ylim(0, 1)
        a.set_yticks([0.5], [lab])
        a.grid(axis="y", visible=False)
        a.spines["left"].set_visible(False)
    axc.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axc.set_xlim(lo - pd.Timedelta(days=1), hi + pd.Timedelta(days=1))
    finish(fig,
           f"The rule called cancel for all {V['sep_flagged_r20']} of {V['sep_days']} September 2026 "
           "forecasts: it ranked the season, not the days",
           "Lines: probability issued two days before each date. Strips: days that went above PSI 100, and "
           "days the r = 20 rule would cancel (r is hypothetical). Hatched: fire data missing, so no forecast.",
           f"data/october_predictions_h2.parquet (holdout + October extension); {short(SRC['sep_flagged_r20'])}. "
           "Every holdout event falls after the 1 Jul 2026 fire-product switch.",
           "07_holdout_2026_timeline", extra=0.07, left=0.19)


# =============================================================================
# 8. Calendar effect: whole year vs inside September
# =============================================================================
def chart8():
    sep = hold[hold.index.month == 9]
    rows = [("Model", "p_model", "auc_holdout_model", "auc_sep_model"),
            ("Strong persistence", "p_strong", "auc_holdout_strong", "auc_sep_strong"),
            ("Calendar (climatology)", "p_clim", "auc_holdout_clim", "auc_sep_clim")]
    fig, ax = plt.subplots(figsize=(W, H))
    for i, (lab, col, kw, ks) in enumerate(rows):
        w, s = roc_auc_score(hold.y, hold[col]), roc_auc_score(sep.y, sep[col])
        assert round(w, 3) == V[kw] and round(s, 3) == V[ks]
        c = TEAL if col == "p_model" else GREY
        ax.annotate("", xy=(s, i), xytext=(w, i),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=2, mutation_scale=18))
        ax.scatter([w], [i], s=120, facecolor="white", edgecolor=c, lw=2, zorder=3)
        ax.scatter([s], [i], s=120, color=c, zorder=3)
        ax.text(w, i - 0.17, f"{w:.3f}", fontsize=12.5, color=COAL, ha="center", va="bottom")
        ax.text(s, i - 0.17, f"{s:.3f}", fontsize=12.5, color=SLATE, ha="center", va="bottom",
                fontweight="bold")
    assert len(sep) == V["sep_days"] and int(sep.y.sum()) == V["holdout_events_in_sep"] == V["holdout_events"]
    ax.axvline(0.5, color=COAL, lw=1, ls="--")
    ax.text(0.505, 2.45, "coin toss", fontsize=12, color=COAL)
    ax.set_yticks(range(3), [r[0] for r in rows])
    ax.set_xlim(0.3, 1.02)
    ax.set_ylim(-0.6, 2.6)
    ax.invert_yaxis()
    ax.set_xlabel("AUC on the sealed 2026 holdout (hollow = whole year, filled = inside September)")
    ax.grid(axis="y", visible=False)
    finish(fig,
           f"Over 2026 the model scores AUC {V['auc_holdout_model']:.3f}; inside September, "
           f"where decisions are made, {V['auc_sep_model']:.3f}, below the calendar's {V['auc_sep_clim']:.3f}",
           f"September: {len(sep)} days, {int(sep.y.sum())} events. "
           f"All {V['holdout_events']} holdout events fell in September, so 'September is risky' wins the "
           "whole-year score. Inside the month, no method can tell which days will be bad.",
           f"data/holdout_predictions_h2.parquet ({V['holdout_days']} days); "
           f"{short(SRC['auc_holdout_model'])}, {short(SRC['auc_sep_model'])}.",
           "08_calendar_effect", left=0.25)


# =============================================================================
# 9. The ozone onsets
# =============================================================================
def chart9():
    on = pred.index[pred.onset]
    pm = panel.loc[on, "y_pm25max_h2"]
    psi = panel.loc[on, "y_psi_h2"]
    ozone = pm < 40
    assert int(ozone.sum()) == V["ozone_onsets"] and len(on) == V["onsets_total"]
    fig, ax = plt.subplots(figsize=(W, H))
    x = np.arange(len(on))
    ax.bar(x, pm.values, width=0.6, color=[GREY if o else TEAL for o in ozone])
    ax.axhline(40, color=COAL, lw=1, ls="--")
    ax.text(len(on) - 0.5, 42, "40 µg/m³", ha="right", fontsize=12, color=COAL)
    for i, (p, s, o) in enumerate(zip(pm.values, psi.values, ozone)):
        ax.text(i, p + 2, f"PSI {s:.0f}\n{'ozone' if o else 'smoke'}", ha="center", fontsize=12,
                color=COAL if o else SLATE, fontweight="normal" if o else "bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xticks(x, [(d + pd.Timedelta(days=2)).strftime("%d %b\n%Y") for d in on])
    ax.set_ylabel("Highest regional PM2.5 that day (µg/m³)")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    finish(fig,
           f"{V['ozone_onsets']} of the {V['onsets_total']} haze 'onsets' were ozone, not smoke: "
           f"for those {V['ozone_onsets']}, no region's PM2.5 reached 40 µg/m³",
           "Each bar is the first day of an episode in 2016 to 2025. All went above PSI 100, but grey bars "
           "had low PM2.5, so ozone pushed PSI up. A fire-and-wind model cannot predict those.",
           f"Found in a post-hoc audit ({short(SRC['ozone_onsets'])}); rule: no region's PM2.5 reached "
           "40 µg/m³. NEA via data.gov.sg.",
           "09_ozone_onsets")


# =============================================================================
# 10. Bayesian regime model (appendix)
# =============================================================================
def chart10():
    smoke = reg.p_smoke > 0.5
    assert int(smoke.sum()) == V["smoke_regime_days"] and len(reg) == V["regime_days_total"]
    share = smoke.groupby(reg.index.year).mean() * 100
    top2 = share.nlargest(2).index.tolist()
    fig, ax = plt.subplots(figsize=(W, H))
    ax.bar(share.index, share.values, width=0.7, color=[TEAL if y in top2 else GREY for y in share.index])
    for y in top2:
        ax.text(y, share[y] + 1, f"{share[y]:.0f}%", ha="center", fontsize=12.5, fontweight="bold")
    ax.set_xticks(share.index, [str(y) for y in share.index], rotation=0)
    ax.set_ylabel("Days in the smoke regime (%)")
    ax.grid(axis="x", visible=False)
    pct = 100 * V["smoke_regime_days"] / V["regime_days_total"]
    finish(fig,
           f"The Bayesian model puts {V['smoke_regime_days']} of {V['regime_days_total']:,} days "
           f"({pct:.1f}%) in a smoke regime, concentrated in {top2[0]} and {top2[1]}",
           "A two-regime model splits days into normal air and smoke-affected air. "
           "A day counts as smoke when its posterior probability is above 0.5. 2014 covers April to December only.",
           f"data/regime_probabilities.parquet from PyMC (step 7, not re-run); {short(SRC['smoke_regime_days'])}.",
           "10_bayes_smoke_regime")


def contact_sheet():
    """All ten charts on one page, for review (figures/contact_sheet.png)."""
    import matplotlib.image as mpimg
    files = sorted(p for p in FIG.glob("[01][0-9]_*.png"))
    assert len(files) == 10
    fig, axes = plt.subplots(5, 2, figsize=(16, 26))
    for ax, p in zip(axes.flat, files):
        ax.imshow(mpimg.imread(p))
        ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.005, wspace=0.03, hspace=0.03)
    fig.savefig(FIG / "contact_sheet.png", dpi=110)
    plt.close(fig)
    print("saved figures/contact_sheet.png")


if __name__ == "__main__":
    for f in (chart1, chart2, chart3, chart4, chart5, chart6, chart7, chart8, chart9, chart10, contact_sheet):
        f()
