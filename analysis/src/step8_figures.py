"""Step 8 figures. Same validated palette; direct labels; no dual axes.

Net benefit is rescaled to "per 1,000 days" throughout — the raw numbers are
1e-4 to 1e-2 and unreadable on an axis, and per-1,000-days is also the unit a
school can reason about (roughly three school years).
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "audit"))
import config as C
from step8_decision import subset, net_benefit, nb_ci

FIG = ROOT / "figures"
OUT = ROOT / "data" / "decision"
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
K = 1000.0          # net benefit per 1,000 days


def fig11_decision_curves():
    d = pd.read_parquet(OUT / "predictions_h2.parquet")
    thr = np.linspace(0.005, 0.30, 40)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=False)
    for ax, kind in zip(axes, ("onset", "pooled")):
        s = subset(d, kind)
        y = s.t.to_numpy()
        pm = s.p_model.to_numpy(); pp = s.p_persist.to_numpy()
        prev = y.mean()
        nb_m = np.array([net_benefit(y, pm, t) for t in thr]) * K
        nb_p = np.array([net_benefit(y, pp, t) for t in thr]) * K
        nb_all = np.array([prev - (1 - prev) * (t / (1 - t))
                           for t in thr]) * K
        lo = np.array([nb_ci(y, pm, t, n_boot=400)[0] for t in thr]) * K
        hi = np.array([nb_ci(y, pm, t, n_boot=400)[1] for t in thr]) * K

        ax.fill_between(thr, lo, hi, color=BLUE, alpha=0.15, lw=0)
        ax.plot(thr, nb_m, color=BLUE, lw=2.2, label="model")
        ax.plot(thr, nb_p, color=ORANGE, lw=2, label="strong persistence")
        ax.plot(thr, nb_all, color=AQUA, lw=1.6, ls=":",
                label="cancel every day")
        ax.axhline(0, color=INK2, lw=1.2, ls="--")
        ax.annotate("cancel nothing", xy=(0.29, 0.12), ha="right",
                    fontsize=7.5, color=INK2)
        ax.set_ylim(min(-2.2, nb_m.min() - 0.6), max(5.0, hi.max() * 1.05))
        ax.set_xlabel("threshold probability   (= 1 / (1 + cost ratio))")
        for r in (5, 20, 100):
            ax.axvline(1 / (1 + r), color=MUTED, lw=0.8)
            ax.annotate(f"r={r}", xy=(1 / (1 + r), ax.get_ylim()[1]),
                        xytext=(2, -10), textcoords="offset points",
                        fontsize=7, color=INK2)
        ax.set_title(f"{kind.upper()}  —  {int(y.sum())} events, "
                     f"prevalence {prev:.2%}", color=INK, loc="left",
                     fontsize=9.5)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    axes[0].set_ylabel("net benefit per 1,000 days")
    fig.suptitle("Decision curves: at episode ONSET the model does not "
                 "clear 'cancel nothing' at moderate cost ratios",
                 color=INK, x=0.005, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig11_decision_curves.png", bbox_inches="tight")
    plt.close(fig)


def fig12_what_a_school_experiences():
    d = pd.read_parquet(OUT / "predictions_h2.parquet")
    s = subset(d, "onset")
    y = s.t.to_numpy(); p = s.p_model.to_numpy()
    yrs = len(y) / 365.25
    rs = [5, 10, 20, 50, 100, 200]
    canc, caught, missed = [], [], []
    for r in rs:
        f = p >= 1 / (1 + r)
        canc.append(f.sum() / yrs)
        caught.append(int((f & (y == 1)).sum()) / yrs)
        missed.append(int((~f & (y == 1)).sum()) / yrs)

    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    x = np.arange(len(rs))
    ax.bar(x - 0.21, canc, width=0.42, color=ORANGE,
           label="days cancelled per year")
    ax.bar(x + 0.21, caught, width=0.42, color=BLUE,
           label="episode onsets caught per year")
    for i, (c, k) in enumerate(zip(canc, caught)):
        ax.annotate(f"{c:.0f}", (i - 0.21, c), ha="center", va="bottom",
                    fontsize=8, color=INK2)
        ax.annotate(f"{k:.2f}", (i + 0.21, k), ha="center", va="bottom",
                    fontsize=8, color=INK2)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"r={r}" for r in rs])
    ax.set_ylabel("days per year (log scale)")
    ax.axhline(8 / yrs, color=AQUA, lw=1.6, ls="--",
               label=f"actual onsets: {8/yrs:.2f}/year")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("The cost of the rule: at r=20, 7 cancellations a year to "
                 "catch one onset every three years",
                 color=INK, x=0.005, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig12_school_experience.png", bbox_inches="tight")
    plt.close(fig)


def fig13_bayesian_decision():
    """Which flagged days are genuinely decided, and which are not."""
    import arviz as az
    import step7_bayes as B
    idata = az.from_netcdf(str(ROOT / "data" / "bayes" / "idata_7a.nc"))
    X, y, idx = B.load_national()
    Z, _, _ = B.standardise(X)
    a = idata.posterior["alpha"].stack(d=("chain", "draw")).values
    b = idata.posterior["beta"].stack(d=("chain", "draw")).values
    sel = np.linspace(0, a.shape[0] - 1, 600).astype(int)
    p_post = 1 / (1 + np.exp(-(a[sel][None, :] + Z @ b[:, sel])))
    pm = p_post.mean(axis=1)
    t = 1 / 21
    pa = (p_post > t).mean(axis=1)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].scatter(pm, pa, s=9, color=BLUE, alpha=0.35, edgecolors="none")
    ax[0].axvline(t, color=ORANGE, lw=1.6, ls="--")
    ax[0].axhspan(0.2, 0.8, color=MUTED, alpha=0.25, lw=0)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("posterior mean probability")
    ax[0].set_ylabel("P(p > threshold)")
    ax[0].annotate("plug-in rule\nswitches here", xy=(t, 0.05),
                   xytext=(t * 2.2, 0.12), fontsize=7.5, color=INK2,
                   arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    ax[0].annotate("genuinely undecided band", xy=(0.5, 0.5),
                   xycoords="axes fraction", fontsize=7.5, color=INK2,
                   ha="center")
    ax[0].set_title("Decision certainty, r = 20", color=INK, loc="left",
                    fontsize=9.5)

    rs = [10, 20, 50]
    flagged, undec = [], []
    for r in rs:
        tt = 1 / (1 + r)
        q = (p_post > tt).mean(axis=1)
        flagged.append(int((pm > tt).sum()))
        undec.append(int(((q > 0.2) & (q < 0.8)).sum()))
    x = np.arange(len(rs))
    ax[1].bar(x - 0.2, flagged, width=0.4, color=BLUE,
              label="flagged by plug-in rule")
    ax[1].bar(x + 0.2, undec, width=0.4, color=ORANGE,
              label="genuinely undecided")
    for i, (f_, u) in enumerate(zip(flagged, undec)):
        ax[1].annotate(f"{f_}", (i - 0.2, f_), ha="center", va="bottom",
                       fontsize=8, color=INK2)
        ax[1].annotate(f"{u}  ({u/f_:.0%})", (i + 0.2, u), ha="center",
                       va="bottom", fontsize=8, color=INK2)
    ax[1].set_xticks(x); ax[1].set_xticklabels([f"r={r}" for r in rs])
    ax[1].set_ylabel("days")
    ax[1].legend(frameon=False, fontsize=8, loc="upper left")
    ax[1].set_title("A large share of 'decisions' are not decided",
                    color=INK, loc="left", fontsize=9.5)
    fig.suptitle("What the Bayesian layer adds to a decision: honesty about "
                 "which calls are close", color=INK, x=0.005, ha="left",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig13_bayesian_decision.png", bbox_inches="tight")
    plt.close(fig)


def main():
    fig11_decision_curves()
    fig12_what_a_school_experiences()
    fig13_bayesian_decision()
    for p in sorted(FIG.glob("fig1[123]*.png")):
        print(f"  {p.stat().st_size/1024:6.0f} KB  {p.name}")


if __name__ == "__main__":
    main()
