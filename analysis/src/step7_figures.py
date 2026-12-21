"""Step 7 figures. Same validated palette; direct labels throughout."""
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

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C
import step7_bayes as B

FIG = ROOT / "figures"
BAY = ROOT / "data" / "bayes"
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


def load_idata(name):
    import arviz as az
    return az.from_netcdf(str(BAY / name))


def draws(idata, v):
    return idata.posterior[v].stack(d=("chain", "draw")).values


def fig8_shrinkage():
    idata = load_idata("idata_7b.nc")
    X, y, ridx, regions, _ = B.load_region()
    Z, _, _ = B.standardise(X)
    a_r = draws(idata, "alpha_region")
    # The no-pooling comparator must be a CONDITIONAL intercept from a separate
    # per-region fit with the same predictors — not the raw marginal log-odds,
    # which is a different quantity and produced nonsensical shrinkage.
    a_all = float(sm.Logit(y, sm.add_constant(Z)).fit(disp=0).params[0])

    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    xs = np.arange(len(regions))
    for i, r in enumerate(regions):
        m = ridx == i
        f = sm.Logit(y[m], sm.add_constant(Z[m])).fit(disp=0)
        nopool, nose = float(f.params[0]), float(f.bse[0])
        ax.plot([i, i], [nopool - 1.96 * nose, nopool + 1.96 * nose],
                color=ORANGE, lw=2, alpha=0.45, solid_capstyle="round",
                zorder=1)
        pp = a_r[i]
        lo, hi = np.percentile(pp, [2.5, 97.5])
        ax.plot([i, i], [lo, hi], color=BLUE, lw=2, solid_capstyle="round",
                zorder=2)
        ax.plot([i], [nopool], "o", ms=8, color=ORANGE,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3,
                label="no pooling (region alone)" if i == 0 else None)
        ax.plot([i], [pp.mean()], "o", ms=8, color=BLUE,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4,
                label="partial pooling (posterior)" if i == 0 else None)
        ax.annotate("", xy=(i, pp.mean()), xytext=(i, nopool),
                    arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2),
                    zorder=1)
    ax.axhline(a_all, color=AQUA, lw=2, ls="--",
               label="complete pooling (all regions as one)")
    ax.set_xticks(xs); ax.set_xticklabels(regions)
    ax.set_ylabel("conditional intercept (log-odds)")
    ax.annotate("faint orange bars = 95% interval of the separate per-region\n"
                "fit; several run off the scale because maximum likelihood\n"
                "is running out of data",
                xy=(0.02, 0.03), xycoords="axes fraction",
                fontsize=7.5, color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Partial pooling rescues estimates that separate fits cannot make", color=INK, x=0.005, ha="left",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig8_shrinkage.png", bbox_inches="tight")
    plt.close(fig)


def fig9_posteriors():
    idata = load_idata("idata_7a.nc")
    X, y, idx = B.load_national()
    Z, _, _ = B.standardise(X)
    mle = sm.Logit(y, sm.add_constant(Z)).fit(disp=0)
    conf = mle.conf_int(alpha=0.05)
    b = draws(idata, "beta")

    show = ["logpm25_w0_2", "fires_sumatra_s6", "fires_kalimantan_s6",
            "fxa_sumatra_s6", "sg_rain", "oni"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.0))
    for a, nm in zip(axes.ravel(), show):
        j = B.FEATURES.index(nm)
        v = b[j]
        a.hist(v, bins=60, color=BLUE, alpha=0.75, edgecolor="none",
               density=True)
        lo, hi = np.percentile(v, [2.5, 97.5])
        a.axvspan(lo, hi, color=BLUE, alpha=0.12, lw=0)
        lo_c, hi_c = conf[j + 1]
        yl = a.get_ylim()[1]
        a.plot([lo_c, hi_c], [yl * 0.92, yl * 0.92], color=ORANGE, lw=2.5,
               solid_capstyle="round")
        a.plot([mle.params[j + 1]], [yl * 0.92], "o", ms=6, color=ORANGE,
               markeredgecolor=SURFACE, markeredgewidth=1.2)
        a.axvline(0, color=INK2, lw=1, ls="--")
        a.set_title(nm.replace("_s6", ""), color=INK, loc="left", fontsize=9)
        a.set_yticks([])
        a.annotate(f"P(β>0) = {(v>0).mean():.3f}", xy=(0.97, 0.80),
                   xycoords="axes fraction", ha="right", fontsize=7.5,
                   color=INK2)
    axes[0, 0].annotate("posterior (blue)\n95% confidence interval (orange)",
                        xy=(0.03, 0.62), xycoords="axes fraction",
                        fontsize=7.5, color=INK2)
    fig.suptitle("Posterior distributions vs maximum-likelihood intervals — "
                 "the prior regularises where events are few",
                 color=INK, x=0.005, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig9_posteriors.png", bbox_inches="tight")
    plt.close(fig)


def fig10_regimes():
    idata = load_idata("idata_7c.nc")
    pr = pd.read_parquet(BAY / "regime_probabilities.parquet")
    d = pd.read_parquet(ROOT / "data" / "processed" / "panel_national.parquet")
    d = d.loc[pr.index]
    mu1 = draws(idata, "mu_baseline").mean()
    mu2 = draws(idata, "mu_smoke").mean()
    s1 = draws(idata, "sigma_baseline").mean()
    s2 = draws(idata, "sigma_smoke").mean()

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5),
                           gridspec_kw={"width_ratios": [1, 1.7]})
    yv = d["logpm25_t"].to_numpy()
    ax[0].hist(yv, bins=80, density=True, color=MUTED, alpha=0.55,
               edgecolor="none", label="observed log PM2.5")
    xs = np.linspace(yv.min(), yv.max(), 400)
    w = pr.p_smoke.mean()
    g = lambda x, m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    ax[0].plot(xs, (1 - w) * g(xs, mu1, s1), color=BLUE, lw=2,
               label="local baseline regime")
    ax[0].plot(xs, w * g(xs, mu2, s2), color=ORANGE, lw=2,
               label="transboundary smoke regime")
    ax[0].set_xlabel("log PM2.5"); ax[0].set_yticks([])
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    ax[0].set_title("Two regimes, not one process", color=INK, loc="left",
                    fontsize=9.5)

    ax[1].plot(pr.index, pr.p_smoke, color=BLUE, lw=0.6)
    exc = d.index[d["exceed_t"] == 1]
    ax[1].plot(exc, np.full(len(exc), 1.04), "|", color=ORANGE, ms=7,
               label="actual PSI>100 day")
    ax[1].set_ylim(-0.03, 1.12)
    ax[1].set_ylabel("P(smoke regime)")
    ax[1].legend(frameon=False, fontsize=7.5, loc="center left")
    ax[1].set_title("Regime probability over time, against observed "
                    "exceedance days", color=INK, loc="left", fontsize=9.5)
    fig.suptitle(f"Regime mixture: the smoke component sits "
                 f"{np.exp(mu2-mu1):.1f}x higher than the baseline",
                 color=INK, x=0.005, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig10_regimes.png", bbox_inches="tight")
    plt.close(fig)


def main():
    fig8_shrinkage()
    fig9_posteriors()
    fig10_regimes()
    for p in sorted(FIG.glob("fig1[0]*.png")) + sorted(FIG.glob("fig[89]*.png")):
        print(f"  {p.stat().st_size/1024:6.0f} KB  {p.name}")


if __name__ == "__main__":
    main()
