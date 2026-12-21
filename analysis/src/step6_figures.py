"""Step 6 figures. Same validated palette as Step 5; every series direct-
labelled, no dual axes, legend present wherever >= 2 series are drawn."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_curve, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C
from step6b_classifier import rolling_origin
from step6b_validation2 import leave_one_season_out
import step6a_regression as S6A

FIG = ROOT / "figures"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#b8b7b2"
SURFACE = "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e8e7e3", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 130,
})


def fig5_coefficients():
    d = S6A.load()
    ols, hac, names = S6A.fit(d)
    show = [n for n in names if n != "const"]
    pos = np.arange(len(show))[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    for i, n in enumerate(show):
        j = names.index(n)
        c, se = hac.params[j], hac.bse[j]
        sig = hac.pvalues[j] < 0.05
        col = BLUE if c > 0 else ORANGE
        ax.plot([c - 1.96 * se, c + 1.96 * se], [pos[i], pos[i]],
                color=col if sig else MUTED, lw=2,
                solid_capstyle="round")
        ax.plot([c], [pos[i]], "o", ms=6,
                color=col if sig else MUTED,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(pos)
    ax.set_yticklabels([n.replace("_s6", "") for n in show], fontsize=8)
    ax.set_xlabel("coefficient on log PM2.5  (95% HAC interval)")
    ax.annotate("filled = p < 0.05 under HAC(14);  grey = not significant",
                xy=(0.5, -0.13), xycoords="axes fraction", ha="center",
                color=INK2, fontsize=8)
    fig.suptitle("Model E — what drives haze "
                 f"(R² = {ols.rsquared:.3f}, no persistence term)",
                 color=INK, x=0.005, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_coefficients.png", bbox_inches="tight")
    plt.close(fig)


def fig6_roc_calibration(h=2):
    Rr, yr, pr, _ = rolling_origin(h, verbose=False)
    Rl, yl, pl, _ = leave_one_season_out(h)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))

    for a, (lab, y, p) in zip(ax[:2], [
            (f"Rolling origin (primary) — {int(yr.sum())} events", yr, pr),
            (f"Leave-one-season-out — {int(yl.sum())} events", yl, pl)]):
        for key, col, nm in [("model", BLUE, "Model C"),
                             ("persist", ORANGE, "persistence"),
                             ("clim", AQUA, "climatology")]:
            fpr, tpr, _ = roc_curve(y, p[key])
            a.plot(fpr, tpr, color=col, lw=2,
                   label=f"{nm}  AUC {roc_auc_score(y, p[key]):.3f}")
        a.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
        a.set_xlabel("false positive rate")
        a.set_title(lab, color=INK, loc="left", fontsize=9.5)
        a.legend(frameon=False, fontsize=8, loc="lower right")
    ax[0].set_ylabel("true positive rate")

    # calibration, LOSO (enough events to be readable)
    # Exceedance is rare, so predicted probabilities are heavily skewed and
    # quantile bins on a linear axis pile five of six points onto the origin.
    # Log-log axes make the low-probability bins readable, which is where a
    # miscalibrated rare-event model usually goes wrong.
    p = pl["model"]
    q = np.quantile(p, np.linspace(0, 1, 6)); q[0], q[-1] = -np.inf, np.inf
    xs, ys, ns = [], [], []
    for i in range(5):
        m = (p > q[i]) & (p <= q[i + 1])
        if m.sum() and yl[m].sum() >= 0:
            xs.append(max(p[m].mean(), 1e-5))
            ys.append(max(yl[m].mean(), 1e-5))
            ns.append(int(m.sum()))
    lim = [5e-5, 0.3]
    ax[2].plot(lim, lim, color=MUTED, lw=1, ls="--")
    ax[2].plot(xs, ys, "-o", color=BLUE, lw=2, ms=6,
               markeredgecolor=SURFACE, markeredgewidth=1.5,
               label="Model C")
    for x, y, n in zip(xs, ys, ns):
        ax[2].annotate(f"{n}", (x, y), textcoords="offset points",
                       xytext=(6, -10), fontsize=7, color=INK2)
    ax[2].set_xscale("log"); ax[2].set_yscale("log")
    ax[2].set_xlim(*lim); ax[2].set_ylim(*lim)
    ax[2].set_xlabel("mean predicted probability")
    ax[2].set_ylabel("observed frequency")
    ax[2].set_title("Calibration (LOSO, quintiles, log–log)", color=INK,
                    loc="left", fontsize=9.5)
    ax[2].legend(frameon=False, fontsize=8, loc="upper left")
    ax[2].annotate("above the line = under-predicting", xy=(0.97, 0.06),
                   xycoords="axes fraction", ha="right", fontsize=7.5,
                   color=INK2)
    fig.suptitle(f"Model C at t+{h}: ranks well, and the paired Brier "
                 f"advantage over persistence excludes zero",
                 color=INK, x=0.005, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_roc_calibration.png", bbox_inches="tight")
    plt.close(fig)


def fig7_events_per_fold():
    d = pd.read_parquet(ROOT / "data" / "processed" / "panel_national.parquet")
    tr = d[d.split == "train"]
    ev = tr.groupby(tr.index.year)["y_exceed100_h2"].sum()
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    cols = [MUTED if y < 2016 else BLUE for y in ev.index]
    ax.bar(ev.index, ev.values, color=cols, width=0.68)
    ax.set_ylabel("exceedance events")
    for y, v in ev.items():
        if v:
            ax.annotate(f"{int(v)}", (y, v), ha="center", va="bottom",
                        fontsize=8, color=INK2)
    ax.annotate("grey = locked into training by the expanding window,\n"
                "never available as a rolling-origin test fold",
                xy=(2014.6, 38), fontsize=8, color=INK2)
    fig.suptitle("Why the rolling-origin interval is wide: 55 of 76 events "
                 "are never tested", color=INK, x=0.005, ha="left",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_events_per_fold.png", bbox_inches="tight")
    plt.close(fig)


def main():
    fig5_coefficients()
    fig6_roc_calibration()
    fig7_events_per_fold()
    for p in sorted(FIG.glob("fig[567]*.png")):
        print(f"  {p.stat().st_size/1024:6.0f} KB  {p.name}")


if __name__ == "__main__":
    main()
