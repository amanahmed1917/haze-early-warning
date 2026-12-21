"""Step 9 figures — the holdout, told honestly."""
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


def fig14_holdout_timeline():
    d = pd.read_parquet(OUT / "holdout_predictions_h2.parquet")
    fig, ax = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True,
                           gridspec_kw={"height_ratios": [2.4, 1]})

    ax[0].plot(d.index, d.p_model, color=BLUE, lw=1.6, label="model")
    ax[0].plot(d.index, d.p_strong, color=ORANGE, lw=1.2, alpha=0.8,
               label="strong persistence")
    for r, st in [(20, "--"), (100, ":")]:
        t = 1 / (1 + r)
        ax[0].axhline(t, color=MUTED, lw=1.1, ls=st)
        ax[0].annotate(f"r={r} threshold", xy=(d.index[3], t),
                       xytext=(0, 3), textcoords="offset points",
                       fontsize=7, color=INK2)
    ev = d.index[d.y == 1]
    ax[0].plot(ev, np.full(len(ev), 1.02), "|", color=ORANGE, ms=8,
               label="actual PSI>100 day")
    on = d.index[d.onset]
    ax[0].plot(on, np.full(len(on), 1.02), "v", color=INK, ms=6,
               label="episode onset")
    ax[0].set_yscale("symlog", linthresh=0.01)
    ax[0].set_ylabel("predicted probability")
    ax[0].legend(frameon=False, fontsize=7.5, ncol=4, loc="upper left")
    ax[0].set_title("2026 holdout, two days ahead", color=INK, loc="left",
                    fontsize=9.5)

    flag20 = (d.p_model >= 1 / 21).astype(int)
    ax[1].fill_between(d.index, 0, flag20, step="mid", color=ORANGE,
                       alpha=0.55, lw=0, label="r=20 rule says CANCEL")
    ax[1].fill_between(d.index, 0, (d.y == 1).astype(int) * 0.45, step="mid",
                       color=BLUE, alpha=0.8, lw=0, label="actually exceeded")
    ax[1].set_ylim(0, 1.15); ax[1].set_yticks([])
    ax[1].legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    ax[1].annotate("the rule has no OFF state in September:\n"
                   "28 of 28 days flagged",
                   xy=(pd.Timestamp("2026-09-14"), 0.62),
                   xytext=(pd.Timestamp("2026-06-20"), 0.60),
                   fontsize=8, color=INK,
                   arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
    fig.suptitle("The holdout looks like a win until you look at when the "
                 "rule fires", color=INK, x=0.005, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig14_holdout_timeline.png", bbox_inches="tight")
    plt.close(fig)


def fig15_calibration_shift():
    d = pd.read_parquet(OUT / "holdout_predictions_h2.parquet")
    tr = pd.read_parquet(OUT / "predictions_h2.parquet")
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    bands = [(0.0, 0.01), (0.01, 0.05), (0.05, 0.15), (0.15, 0.40),
             (0.40, 1.01)]
    for lab, df, col, mk in [("training (rolling origin)", tr, BLUE, "o"),
                             ("2026 holdout", d, ORANGE, "s")]:
        xs, ys = [], []
        p = df.p_model.to_numpy(); y = df.y.to_numpy()
        for lo, hi in bands:
            m = (p >= lo) & (p < hi)
            if m.sum() >= 5:
                xs.append(max(p[m].mean(), 1e-4))
                ys.append(max(y[m].mean(), 1e-4))
        ax.plot(xs, ys, marker=mk, color=col, lw=2, ms=7,
                markeredgecolor=SURFACE, markeredgewidth=1.4, label=lab)
    lim = [8e-4, 1.0]
    ax.plot(lim, lim, color=MUTED, lw=1.2, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed frequency")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.annotate("above the line =\nunder-predicting", xy=(0.004, 0.35),
                fontsize=8, color=INK2)
    fig.suptitle("Calibration does not transfer to an unusually bad year",
                 color=INK, x=0.005, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig15_calibration_shift.png", bbox_inches="tight")
    plt.close(fig)


def main():
    fig14_holdout_timeline()
    fig15_calibration_shift()
    for p in sorted(FIG.glob("fig1[45]*.png")):
        print(f"  {p.stat().st_size/1024:6.0f} KB  {p.name}")


if __name__ == "__main__":
    main()
