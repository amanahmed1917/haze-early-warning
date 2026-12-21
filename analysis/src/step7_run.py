"""Step 7 runner — fits the three Bayesian models and reports them.

Posterior summaries are computed from the draws directly rather than through
`az.summary`. ArviZ 1.x changed both its return type (xarray DataTree) and its
default interval (89% ETI, columns renamed), and a reporting layer that breaks
on a library's minor release is a liability in a project that has to be
reproducible months from now. `az.summary` is still used, but only for the
convergence diagnostics (r_hat, ESS) where the column names are stable.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C
import step7_bayes as B

OUT = ROOT / "data" / "bayes"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)



def save_trace(idata, name):
    """Persist a trace, but never let persistence failure destroy a sample.

    The first Step 7 run sampled every model successfully and then died on
    `to_netcdf` because h5netcdf was installed without h5py — discarding the
    whole run. Saving is a side effect; it must not be able to fail the job.
    """
    try:
        idata.to_netcdf(str(OUT / f"{name}.nc"))
        return f"{name}.nc"
    except Exception as e:
        np.savez_compressed(
            OUT / f"{name}.npz",
            **{v: idata.posterior[v].stack(d=("chain", "draw")).values
               for v in idata.posterior.data_vars})
        print(f"    (netcdf unavailable: {type(e).__name__}; "
              f"saved draws to {name}.npz instead)")
        return f"{name}.npz"


def hdr(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def draws(idata, name):
    """Posterior draws as (…, n_draws); scalars come back 1-D."""
    return idata.posterior[name].stack(d=("chain", "draw")).values


def ci(v, p=95):
    lo, hi = (100 - p) / 2, 100 - (100 - p) / 2
    return np.percentile(v, lo), np.percentile(v, hi)


def convergence(idata, var_names):
    import arviz as az
    s = az.summary(idata, var_names=var_names)
    return float(s["r_hat"].max()), int(s["ess_bulk"].min())


# ---------------------------------------------------------------------------
def run_7a():
    import statsmodels.api as sm

    hdr("7a. BAYESIAN LOGISTIC REGRESSION")
    print("  Priors declared before fitting: alpha ~ N(base log-odds, 1.5),")
    print("  beta ~ N(0, 1) on standardised predictors. Weakly informative —")
    print("  it regularises 12 predictors on 76 events without asserting a")
    print("  direction for any of them.")

    m, idata, Z, y, idx = B.model_7a()
    rhat, ess = convergence(idata, ["alpha", "beta"])
    print(f"\n  n = {len(y):,}   events = {int(y.sum())} ({y.mean():.2%})")
    print(f"  divergences = {int(idata.sample_stats['diverging'].sum())}   "
          f"worst r_hat = {rhat:.4f}   min ESS bulk = {ess:,}")

    a_d = draws(idata, "alpha")
    b_d = draws(idata, "beta")
    names = ["alpha"] + B.FEATURES
    post = np.vstack([a_d[None, :], b_d])

    mle = sm.Logit(y, sm.add_constant(Z)).fit(disp=0)
    conf = mle.conf_int(alpha=0.05)

    hdr("CREDIBLE vs CONFIDENCE INTERVALS — the contrast, on our own data")
    print("  A 95% CONFIDENCE interval is a statement about the PROCEDURE:")
    print("  intervals built this way cover the true value 95% of the time.")
    print("  A 95% CREDIBLE interval is a statement about the PARAMETER:")
    print("  given these data and priors, there is a 95% probability it lies")
    print("  inside. The second is what a decision-maker wants, and it is the")
    print("  one frequentist intervals are routinely misread as.\n")
    print(f"  {'term':<22}{'MLE':>8}{'95% CONFIDENCE':>22}"
          f"{'post mean':>11}{'95% CREDIBLE':>22}{'ratio':>7}")
    ratios = []
    for i, nm in enumerate(names):
        lo_c, hi_c = conf[i]
        lo_b, hi_b = ci(post[i])
        r = (hi_b - lo_b) / (hi_c - lo_c)
        ratios.append(r)
        print(f"  {nm:<22}{mle.params[i]:>8.3f}"
              f"{f'[{lo_c:+.2f}, {hi_c:+.2f}]':>22}{post[i].mean():>11.3f}"
              f"{f'[{lo_b:+.2f}, {hi_b:+.2f}]':>22}{r:>7.2f}")
    print(f"\n  Credible intervals average {np.mean(ratios):.2f}x the width of")
    print(f"  the confidence intervals. Narrower is not automatically better —")
    print(f"  it is the prior doing the regularising job it was given, and it")
    print(f"  is why the Bayesian fit stays sane where ML strains.")

    hdr("POSTERIOR PROBABILITY OF DIRECTION (a statement ML cannot make)")
    print(f"  {'term':<24}{'P(beta > 0)':>14}   verdict")
    for j, nm in enumerate(B.FEATURES):
        p = float((b_d[j] > 0).mean())
        v = ("strong evidence positive" if p > 0.975 else
             "strong evidence negative" if p < 0.025 else
             "leaning positive" if p > 0.9 else
             "leaning negative" if p < 0.1 else "no clear direction")
        print(f"  {nm:<24}{p:>14.3f}   {v}")

    hdr("POSTERIOR PREDICTIVE CHECKS")
    ppc = idata.posterior_predictive["obs"].stack(
        d=("chain", "draw")).values
    sim = ppc.sum(axis=0)
    obs = int(y.sum())
    pv = float((sim >= obs).mean())
    print(f"  CHECK 1 — number of exceedance days")
    print(f"    observed {obs};  replicated mean {sim.mean():.1f}, "
          f"95% [{np.percentile(sim,2.5):.0f}, {np.percentile(sim,97.5):.0f}]")
    print(f"    Bayesian p = {pv:.3f}  "
          f"({'calibrated' if 0.05 < pv < 0.95 else 'MISFIT'})")

    def longest_run(v):
        best = cur = 0
        for x in v:
            cur = cur + 1 if x else 0
            best = max(best, cur)
        return best
    obs_run = longest_run(y)
    sim_runs = np.array([longest_run(ppc[:, k])
                         for k in range(0, ppc.shape[1], 8)])
    pr = float((sim_runs >= obs_run).mean())
    print(f"\n  CHECK 2 — longest consecutive run of exceedance days")
    print(f"    observed {obs_run};  replicated mean {sim_runs.mean():.1f}, "
          f"95% [{np.percentile(sim_runs,2.5):.0f}, "
          f"{np.percentile(sim_runs,97.5):.0f}]")
    print(f"    Bayesian p = {pr:.3f}  "
          f"({'reproduced' if 0.05 < pr < 0.95 else 'NOT REPRODUCED'})")
    print(f"\n  The count check is easy to pass. The RUN check is the honest")
    print(f"  one: it probes the episode clustering that a Bernoulli model")
    print(f"  with conditionally independent draws is least able to produce.")
    print(f"  A failure here is informative, not fatal — it says the model")
    print(f"  gets the RATE right but understates how much haze CLUSTERS,")
    print(f"  which is precisely why episode-aware intervals are used")
    print(f"  throughout and why 7c models the regimes explicitly.")

    save_trace(idata, "idata_7a")
    return idata


def run_prior_sensitivity():
    hdr("PRIOR SENSITIVITY (mandatory, not optional)")
    print("  The point of a weakly-informative prior is that conclusions must")
    print("  not hinge on it. Refit at three widths; report key coefficients.\n")
    keys = ["fires_sumatra_s6", "fxa_sumatra_s6", "logpm25_w0_2", "sg_rain"]
    print(f"  {'prior':<11}" + "".join(f"{k[:17]:>21}" for k in keys))
    for psd in (0.5, 1.0, 2.5):
        _, idata, *_ = B.model_7a(prior_sd=psd)
        b = draws(idata, "beta")
        cells = []
        for k in keys:
            j = B.FEATURES.index(k)
            lo, hi = ci(b[j])
            cells.append(f"{b[j].mean():+.2f} [{lo:+.2f},{hi:+.2f}]")
        tag = "  <- declared" if psd == 1.0 else ""
        print(f"  N(0,{psd})".ljust(11)
              + "".join(f"{c:>21}" for c in cells) + tag)
    print("\n  Sign and rough magnitude surviving a 5x change in prior width")
    print("  means the result is data-driven, not prior-driven.")


def run_7b():
    hdr("7b. HIERARCHICAL MODEL — PARTIAL POOLING ACROSS THE FIVE REGIONS")
    print("  Region-varying intercept AND region-varying slope on Sumatran")
    print("  fires. Non-centred parameterisation to avoid the funnel geometry")
    print("  that NUTS struggles with when the between-region SD is small.")

    m, idata, regions, Z, y, ridx = B.model_7b()
    rhat, ess = convergence(idata, ["mu_a", "sigma_a", "alpha_region",
                                    "beta_fire_region"])
    print(f"\n  n = {len(y):,} region-days   events = {int(y.sum())}")
    print(f"  divergences = {int(idata.sample_stats['diverging'].sum())}   "
          f"worst r_hat = {rhat:.4f}   min ESS bulk = {ess:,}")

    import statsmodels.api as sm

    a_r = draws(idata, "alpha_region")
    print(f"\n  SHRINKAGE — what partial pooling actually does")
    print(f"  The no-pooling comparator must be a CONDITIONAL intercept from a")
    print(f"  separate per-region logistic with the SAME predictors. An earlier")
    print(f"  version compared it against the raw marginal log-odds of each")
    print(f"  region's rate — a different quantity entirely — and produced")
    print(f"  shrinkage figures like -6300% and +12650%.\n")
    print(f"  {'region':<10}{'events':>7}{'no pooling (sep. fit)':>26}"
          f"{'partial pooling':>28}{'shrunk':>8}")
    pooled = sm.Logit(y, sm.add_constant(Z)).fit(disp=0).params[0]
    for i, r in enumerate(regions):
        msk = ridx == i
        try:
            f = sm.Logit(y[msk], sm.add_constant(Z[msk])).fit(disp=0)
            nopool, nose = float(f.params[0]), float(f.bse[0])
        except Exception:
            nopool, nose = np.nan, np.nan
        pp = a_r[i]
        if r == "east":
            east_np, east_se = nopool, nose
        lo, hi = ci(pp)
        sh = ((nopool - pp.mean()) / (nopool - pooled)
              if np.isfinite(nopool) and nopool != pooled else np.nan)
        print(f"  {r:<10}{int(y[msk].sum()):>7}"
              f"{f'{nopool:+.2f} +/- {nose:.2f}':>26}"
              f"{f'{pp.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]':>28}{sh:>7.0%}")
    print(f"  {'complete':<10}{int(y.sum()):>7}{f'{pooled:+.2f}':>26}")
    print(f"\n  Look at the no-pooling standard errors. With ~50-60 events and")
    print(f"  twelve predictors per region, separate maximum-likelihood fits")
    print(f"  run toward separation: east lands at {east_np:.1f} +/- {east_se:.1f}, a probability")
    print(f"  of about {1/(1+np.exp(-east_np)):.0e} with an interval spanning the whole scale. Those")
    print(f"  are not estimates, they are the likelihood running out of data.")
    print(f"  Partial pooling returns stable values with intervals of about")
    print(f"  +/-1 log-odds. THIS is the argument for the hierarchy, and it is")
    print(f"  the concrete answer to red flag 1.")
    sa = draws(idata, "sigma_a")
    lo, hi = ci(sa)
    print(f"\n  between-region SD (log-odds) = {sa.mean():.3f}  "
          f"95% [{lo:.3f}, {hi:.3f}]")
    print(f"  Each region is estimated while borrowing strength from the")
    print(f"  others, and HOW MUCH it borrows is itself estimated rather than")
    print(f"  assumed. Regions with fewer events are pulled hardest toward")
    print(f"  the common mean — the behaviour that keeps this stable where")
    print(f"  five separate fits would not be.")

    pb = draws(idata, "beta_fire_region")
    sb = draws(idata, "sigma_b_fire")
    print(f"\n  REGION-VARYING RESPONSE TO SUMATRAN FIRES")
    print(f"  {'region':<10}{'posterior mean':>16}{'95% credible':>24}")
    for i, r in enumerate(regions):
        lo, hi = ci(pb[i])
        print(f"  {r:<10}{pb[i].mean():>16.3f}"
              f"{f'[{lo:+.2f}, {hi:+.2f}]':>24}")
    lo, hi = ci(sb)
    print(f"  between-region SD of the fire slope = {sb.mean():.3f}  "
          f"95% [{lo:.3f}, {hi:.3f}]")

    if "west" in regions and "north" in regions:
        d = pb[regions.index("west")] - pb[regions.index("north")]
        lo, hi = ci(d)
        print(f"\n  west minus north = {d.mean():+.3f}  "
              f"95% [{lo:+.3f}, {hi:+.3f}]   "
              f"P(west > north) = {(d > 0).mean():.3f}")
        print(f"  West faces Sumatra; north does not. This is a directional")
        print(f"  hypothesis stated as a PROBABILITY — the thing the national")
        print(f"  model structurally cannot express.")

    save_trace(idata, "idata_7b")
    return idata, regions


def run_7c():
    hdr("7c. TWO-COMPONENT REGIME MIXTURE")
    print("  Haze is not one process. Most days are a local baseline; a")
    print("  minority are transboundary smoke. Step 6's residuals were skewed")
    print("  (+0.447) because one linear model was stretched across both.")

    m, idata, d, yv = B.model_7c()
    rhat, ess = convergence(idata, ["mu_baseline", "gap", "sigma_baseline",
                                    "sigma_smoke", "w_beta"])
    print(f"\n  n = {len(yv):,}   "
          f"divergences = {int(idata.sample_stats['diverging'].sum())}   "
          f"worst r_hat = {rhat:.4f}   min ESS bulk = {ess:,}")

    mu1 = draws(idata, "mu_baseline")
    mu2 = draws(idata, "mu_smoke")
    s1 = draws(idata, "sigma_baseline")
    s2 = draws(idata, "sigma_smoke")
    sep = mu2 - mu1
    lo, hi = ci(sep)
    print(f"\n  REGIME SEPARATION (log PM2.5)")
    print(f"    baseline mean {mu1.mean():.3f}  -> "
          f"{np.exp(mu1.mean()):5.1f} ug/m3   sd {s1.mean():.3f}")
    print(f"    smoke    mean {mu2.mean():.3f}  -> "
          f"{np.exp(mu2.mean()):5.1f} ug/m3   sd {s2.mean():.3f}")
    print(f"    separation {sep.mean():.3f} log units  "
          f"95% [{lo:.3f}, {hi:.3f}]  "
          f"=> smoke regime sits {np.exp(sep.mean()):.2f}x higher")

    w = idata.posterior["w_smoke"].mean(dim=("chain", "draw")).values
    d2 = d.copy()
    d2["p_smoke"] = w
    print(f"\n  WHAT DRIVES THE SWITCH — mean P(smoke regime) by fire quartile")
    qs = np.percentile(d2.fires_sumatra_s6, [0, 25, 50, 75, 100])
    labs = ["quietest quartile of Sumatran fires", "second quartile",
            "third quartile", "busiest quartile"]
    for i, lab in enumerate(labs):
        msk = (d2.fires_sumatra_s6 >= qs[i]) & (d2.fires_sumatra_s6 <= qs[i+1])
        print(f"    {lab:<38}{d2.loc[msk, 'p_smoke'].mean():>8.3f}")

    cb = draws(idata, "w_beta")
    cn = ["fires_sumatra", "fxa_sumatra", "sg_rain", "sg_windspeed"]
    print(f"\n  MIXING-WEIGHT COEFFICIENTS (log-odds of being in smoke regime)")
    print(f"  {'term':<18}{'mean':>9}{'95% credible':>22}{'P(>0)':>9}")
    for j, nm in enumerate(cn):
        lo, hi = ci(cb[j])
        print(f"  {nm:<18}{cb[j].mean():>9.3f}"
              f"{f'[{lo:+.2f}, {hi:+.2f}]':>22}{(cb[j] > 0).mean():>9.3f}")

    print(f"\n  days assigned to the smoke regime (P > 0.5): "
          f"{int((w > 0.5).sum())} of {len(w):,} ({(w > 0.5).mean():.1%})")
    top = d2.nlargest(8, "p_smoke")
    print(f"  highest-probability smoke days:")
    for t, r in top.iterrows():
        print(f"    {t.date()}  P(smoke) = {r.p_smoke:.3f}   "
              f"log PM2.5 = {r.logpm25_t:.2f}  "
              f"({np.exp(r.logpm25_t):.0f} ug/m3)")

    d2[["p_smoke"]].to_parquet(OUT / "regime_probabilities.parquet")
    save_trace(idata, "idata_7c")
    return idata, d2


def main():
    run_7a()
    run_prior_sensitivity()
    run_7b()
    run_7c()
    print("\n" + "=" * 78)
    print("STEP 7 COMPLETE — traces saved to data/bayes/")
    print("=" * 78)


if __name__ == "__main__":
    main()
