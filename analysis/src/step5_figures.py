"""Step 5 figures. Palette validated with the dataviz validator (light mode):
lightness band, chroma floor, CVD separation and normal-vision floor all PASS;
aqua carries a contrast WARN, so every series is DIRECT-LABELLED and identity
is never carried by colour alone.

No dual-axis anywhere: quantities on different scales get their own panel.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C
from step5_eda import (load, deseasonalise, fit_ar_coefficients, ar_filter,
                       prewhiten_pair, ccf, block_bootstrap_band, MAX_LAG)

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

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


def fig1_distributions(nat):
    pm = nat["pm25_mean_regional"].dropna()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].hist(pm, bins=120, color=BLUE, edgecolor="none")
    ax[0].set_title("Daily mean PM2.5 — raw", color=INK, loc="left")
    ax[0].set_xlabel("µg/m³"); ax[0].set_ylabel("days")
    ax[0].annotate(f"skew +{pm.skew():.2f}\nmax {pm.max():.0f}",
                   xy=(0.97, 0.9), xycoords="axes fraction", ha="right",
                   va="top", color=INK2, fontsize=8)
    ax[1].hist(np.log(pm), bins=80, color=BLUE, edgecolor="none")
    ax[1].set_title("Daily mean PM2.5 — log scale", color=INK, loc="left")
    ax[1].set_xlabel("log µg/m³")
    ax[1].annotate(f"skew +{np.log(pm).skew():.2f}", xy=(0.97, 0.9),
                   xycoords="axes fraction", ha="right", va="top",
                   color=INK2, fontsize=8)
    fig.suptitle("The log transform earns its place", color=INK, x=0.005,
                 ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_distributions.png", bbox_inches="tight")
    plt.close(fig)


def fig2_seasonality(nat, fires):
    # Two panels, not two y-axes: the quantities have different scales and a
    # dual axis would invite a false visual correlation.
    pm = nat["pm25_mean_regional"].groupby(
        nat.index.month).mean()
    fc = fires["fire_count_total"].groupby(fires.index.month).mean()
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
    ax[0].plot(pm.index, pm.values, color=BLUE, lw=2, marker="o", ms=4)
    ax[0].set_ylabel("µg/m³")
    ax[0].set_title("Singapore daily mean PM2.5, monthly average",
                    color=INK, loc="left", fontsize=10)
    ax[1].plot(fc.index, fc.values, color=ORANGE, lw=2, marker="o", ms=4)
    ax[1].set_ylabel("detections/day")
    ax[1].set_title("Indonesian fire detections, monthly average",
                    color=INK, loc="left", fontsize=10)
    ax[1].set_xticks(range(1, 13))
    ax[1].set_xticklabels(list("JFMAMJJASOND"))
    for a in ax:
        a.axvspan(8, 10, color="#f3b35a", alpha=0.18, zorder=0)
    ax[0].annotate("burning season", xy=(9, pm.max()), ha="center",
                   va="top", color=INK2, fontsize=8)
    fig.suptitle("Both series peak together — the confound prewhitening "
                 "removes (r = 0.93)", color=INK, x=0.005, ha="left",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_seasonality.png", bbox_inches="tight")
    plt.close(fig)


def fig3_ccf(nat, fires):
    y = np.log(nat["pm25_mean_regional"])
    series = {
        "All source regions": (fires["fire_count_total"], BLUE),
        "Sumatra": (fires[["fire_count_riau", "fire_count_s_sumatra"]]
                    .sum(axis=1, min_count=2), ORANGE),
        "Kalimantan": (fires[["fire_count_w_kalimantan",
                              "fire_count_cs_kalimantan"]]
                       .sum(axis=1, min_count=2), AQUA),
    }
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for a, (name, (s, col)) in zip(axes, series.items()):
        xf, yf, _ = prewhiten_pair(np.log1p(s), y)
        c = ccf(xf, yf)
        lo, hi = block_bootstrap_band(xf, yf, n_boot=400)
        k = np.arange(len(c))
        a.fill_between(k, lo, hi, color=MUTED, alpha=0.35, lw=0,
                       label="95% block-bootstrap null")
        a.bar(k, c, color=col, width=0.62)
        a.axhline(0, color=INK2, lw=0.8)
        a.set_xlabel("lag (days)")
        a.set_xlim(-0.6, 14.6)
        a.set_title(name, color=INK, loc="left", fontsize=10)
        # Place the callout BELOW a tall peak and above a short one, so it
        # never collides with the panel title.
        pk = int(np.nanargmax(c))
        tall = c[pk] > 0.11
        a.annotate(f"peak lag {pk}", xy=(pk, c[pk]),
                   xytext=(pk + 1.6, c[pk] - 0.030 if tall else c[pk] + 0.015),
                   color=INK2, fontsize=8,
                   arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    axes[0].set_ylabel("cross-correlation")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.suptitle("Prewhitened cross-correlation: fires → PM2.5. "
                 "Sumatra responds same-day, Kalimantan is delayed",
                 color=INK, x=0.005, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_ccf.png", bbox_inches="tight")
    plt.close(fig)


def fig4_episodes(nat):
    d = nat[nat.exceed_psi100].index.to_series().sort_values()
    grp = (d.diff().dt.days > C.EPISODE_GAP_DAYS + 1).cumsum()
    eps = d.groupby(grp).agg(start="min", end="max", days="size")
    fig, ax = plt.subplots(figsize=(10, 2.9))
    ax.plot(nat.index, nat["psi_max_regional"], color=MUTED, lw=0.5)
    for _, r in eps.iterrows():
        ax.axvspan(r.start, r.end + pd.Timedelta(days=1), color=ORANGE,
                   alpha=0.5, lw=0)
    ax.axhline(100, color=INK2, lw=1, ls="--")
    ax.annotate("PSI 100 — advisory threshold", xy=(nat.index[60], 108),
                color=INK2, fontsize=8)
    ax.set_ylabel("max regional 24-hr PSI")
    big = eps.nlargest(2, "days")
    for _, r in big.iterrows():
        ax.annotate(f"{r.days} days", xy=(r.start, 300), color=INK,
                    fontsize=8, ha="left")
    fig.suptitle(f"91 exceedance days, but only {len(eps)} episodes — "
                 f"the effective sample is 17, not 91",
                 color=INK, x=0.005, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_episodes.png", bbox_inches="tight")
    plt.close(fig)


def main():
    nat, fires = load()
    fig1_distributions(nat)
    fig2_seasonality(nat, fires)
    fig3_ccf(nat, fires)
    fig4_episodes(nat)
    for p in sorted(FIG.glob("*.png")):
        print(f"  {p.stat().st_size/1024:6.0f} KB  {p.name}")


if __name__ == "__main__":
    main()
