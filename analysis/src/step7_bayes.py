"""
Step 7 — the Bayesian layer.

WHY BAYESIAN HERE, SPECIFICALLY
-------------------------------
Not because it is fashionable, and not merely because the rubric asks. Step 6
produced a concrete problem that this layer is the right tool for:

    rolling-origin AUC 0.872, 95% CI [0.568, 0.981]

That interval is wide because 76 exceedance events cluster into ~17 episodes,
four rolling folds contain zero events, and the two biggest haze years are
locked into training by the expanding window. Maximum likelihood has nothing
to say about a fold with no events; it either refuses to fit or fits something
absurd with enormous standard errors.

Three things follow, and each maps to a model below:

  **7a — regularisation by prior.** A weakly-informative Normal(0, 1) prior on
  standardised coefficients does the job an L1 penalty did in Step 6, but it is
  stated as a belief we can interrogate and vary, rather than a tuning constant
  chosen by inner CV. It also yields an honest posterior rather than a point
  estimate with a bootstrap stapled on.

  **7b — partial pooling.** The decision target is regional, and the five NEA
  regions do not exceed together: west has 71 exceedance days, north 62. Fitting
  five separate models wastes data; pooling them into one ignores real regional
  structure. Partial pooling estimates each region while borrowing strength from
  the others, and the amount of borrowing is itself estimated. This is the step
  that converts 91 national days into 327 region-days *with the right dependence
  structure* rather than by pretending five regions are five independent
  observations (red flag 1).

  **7c — the regime mixture.** Haze is not one process. Most days are a local
  baseline driven by traffic, industry and weather; a minority are a
  transboundary smoke regime. Forcing one linear model across both is why the
  Step 6 residuals are skewed (+0.447). A two-component mixture lets the data
  say which regime each day belongs to and what drives the switch.

PRIORS ARE DECLARED BEFORE FITTING, and prior sensitivity is reported.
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

P = ROOT / "data" / "processed"
OUT = ROOT / "data" / "bayes"
pd.set_option("display.width", 220)

HORIZON = 2          # the pre-registered headline horizon

# Same candidate pool as Step 6. In Step 6 an L1 penalty selected from it
# inside each fold; here the prior shrinks, so all candidates stay in and the
# posterior reports how sure we are about each.
FEATURES = [
    "logpm25_w0_2", "exceed_t",
    "fires_sumatra_s6", "fires_kalimantan_s6",
    "align_sumatra_s6", "fxa_sumatra_s6",
    "sg_rain", "sg_windspeed", "sg_blh",
    "doy_sin1", "doy_cos1", "oni",
]

# --- PRIORS, DECLARED BEFORE FITTING --------------------------------------
# Predictors are standardised, so a coefficient is "change in log-odds per
# one SD of the predictor". Normal(0, 1) says: an effect of one log-odds per SD
# is plausible, three is surprising. That is weakly informative - it regularises
# a 12-predictor model on 76 events without asserting a direction.
PRIOR_SD_BETA = 1.0
# The intercept is centred on the empirical log-odds of the base rate so the
# prior does not fight the data about how rare exceedance is.
PRIOR_SD_ALPHA = 1.5
# Region spread: HalfNormal(1) on the log-odds scale allows substantial
# between-region variation while ruling out the absurd.
PRIOR_SD_REGION = 1.0

SAMPLE_KW = dict(draws=1500, tune=1500, chains=4, target_accept=0.99,
                 random_seed=630, progressbar=False)


def load_national(h=HORIZON, train_only=True):
    d = pd.read_parquet(P / "panel_national.parquet")
    if train_only:
        d = d[d.split == "train"]
    cols = FEATURES + [f"y_exceed100_h{h}"]
    d = d[cols].dropna()
    y = d[f"y_exceed100_h{h}"].astype(int).to_numpy()
    X = d[FEATURES]
    return X, y, d.index


def load_region(h=HORIZON, train_only=True):
    d = pd.read_parquet(P / "panel_region.parquet")
    if train_only:
        d = d[d.split == "train"]
    cols = FEATURES + [f"y_exceed100_h{h}", "region", "date"]
    d = d[cols].dropna()
    y = d[f"y_exceed100_h{h}"].astype(int).to_numpy()
    regions = sorted(d.region.unique())
    ridx = d.region.map({r: i for i, r in enumerate(regions)}).to_numpy()
    return d[FEATURES], y, ridx, regions, d["date"]


def standardise(X: pd.DataFrame):
    mu, sd = X.mean(), X.std().replace(0, 1.0)
    return ((X - mu) / sd).to_numpy(), mu, sd


# ---------------------------------------------------------------------------
def model_7a(prior_sd=PRIOR_SD_BETA, label="baseline"):
    import pymc as pm
    import arviz as az

    X, y, idx = load_national()
    Z, mu, sd = standardise(X)
    base = float(y.mean())
    a0 = float(np.log(base / (1 - base)))

    with pm.Model() as m:
        alpha = pm.Normal("alpha", mu=a0, sigma=PRIOR_SD_ALPHA)
        beta = pm.Normal("beta", mu=0.0, sigma=prior_sd, shape=Z.shape[1])
        eta = alpha + pm.math.dot(Z, beta)
        pm.Bernoulli("obs", logit_p=eta, observed=y)
        idata = pm.sample(**SAMPLE_KW)
        # ArviZ 1.x returns an xarray DataTree, not an InferenceData, so the
        # old `idata.extend(...)` is gone; the sampler attaches the group
        # itself with extend_inferencedata=True.
        pm.sample_posterior_predictive(idata, extend_inferencedata=True,
                                       progressbar=False)
    return m, idata, Z, y, idx


def model_7b():
    """Partial pooling across the five NEA regions.

    Region-varying INTERCEPT and a region-varying SLOPE on Sumatran fires.
    The intercept lets some regions be dirtier than others; the slope lets the
    west — which faces Sumatra — respond more strongly to the same fires than
    the north does. Both are drawn from a common distribution whose spread is
    estimated, so the data decide how much the regions are allowed to differ.

    Non-centred parameterisation (z * sigma rather than Normal(mu, sigma))
    because a centred one leaves a funnel geometry that NUTS struggles with
    whenever sigma is small — which is exactly the case we care about.
    """
    import pymc as pm

    X, y, ridx, regions, dates = load_region()
    Z, mu, sd = standardise(X)
    base = float(y.mean())
    a0 = float(np.log(base / (1 - base)))
    j_fire = FEATURES.index("fires_sumatra_s6")
    nR = len(regions)

    with pm.Model() as m:
        mu_a = pm.Normal("mu_a", mu=a0, sigma=PRIOR_SD_ALPHA)
        sig_a = pm.HalfNormal("sigma_a", sigma=PRIOR_SD_REGION)
        z_a = pm.Normal("z_a", 0.0, 1.0, shape=nR)
        alpha_r = pm.Deterministic("alpha_region", mu_a + z_a * sig_a)

        mu_b = pm.Normal("mu_b_fire", mu=0.0, sigma=PRIOR_SD_BETA)
        sig_b = pm.HalfNormal("sigma_b_fire", sigma=0.5)
        z_b = pm.Normal("z_b", 0.0, 1.0, shape=nR)
        beta_fire_r = pm.Deterministic("beta_fire_region", mu_b + z_b * sig_b)

        beta = pm.Normal("beta", 0.0, PRIOR_SD_BETA, shape=Z.shape[1])

        eta = (alpha_r[ridx]
               + pm.math.dot(Z, beta)
               + (beta_fire_r[ridx] - beta[j_fire]) * Z[:, j_fire])
        pm.Bernoulli("obs", logit_p=eta, observed=y)
        idata = pm.sample(**SAMPLE_KW)
    return m, idata, regions, Z, y, ridx


def model_7c():
    """Two-component regime mixture on log PM2.5.

    Component 1 — local baseline: lower mean, tighter spread.
    Component 2 — transboundary smoke: higher mean, wider spread.

    The MIXING WEIGHT is modelled, not fixed: logit(w) depends on fire activity
    and transport alignment, so the model estimates what makes a day a smoke
    day rather than assuming a threshold.

    Ordering is enforced on the two means (via a positive offset) to prevent
    label switching, which otherwise makes the chains uninterpretable.
    """
    import pymc as pm

    d = pd.read_parquet(P / "panel_national.parquet")
    d = d[d.split == "train"]
    cols = ["fires_sumatra_s6", "fxa_sumatra_s6", "sg_rain",
            "sg_windspeed", "doy_sin1", "doy_cos1", "logpm25_t"]
    d = d[cols].dropna()
    yv = d["logpm25_t"].to_numpy()
    Zm, _, _ = standardise(d[["fires_sumatra_s6", "fxa_sumatra_s6",
                              "sg_rain", "sg_windspeed"]])
    Zr, _, _ = standardise(d[["sg_rain", "sg_windspeed",
                              "doy_sin1", "doy_cos1"]])

    with pm.Model() as m:
        mu1 = pm.Normal("mu_baseline", mu=float(np.percentile(yv, 40)),
                        sigma=0.5)
        gap = pm.HalfNormal("gap", sigma=1.0)          # enforces mu2 > mu1
        mu2 = pm.Deterministic("mu_smoke", mu1 + gap)
        s1 = pm.HalfNormal("sigma_baseline", sigma=0.5)
        s2 = pm.HalfNormal("sigma_smoke", sigma=1.0)

        b_reg = pm.Normal("beta_baseline", 0.0, 0.5, shape=Zr.shape[1])
        c0 = pm.Normal("w_intercept", mu=-2.0, sigma=1.5)
        c = pm.Normal("w_beta", 0.0, 1.0, shape=Zm.shape[1])
        w = pm.Deterministic("w_smoke",
                             pm.math.sigmoid(c0 + pm.math.dot(Zm, c)))

        pm.Mixture(
            "obs",
            w=pm.math.stack([1 - w, w], axis=1),
            comp_dists=[
                pm.Normal.dist(mu=mu1 + pm.math.dot(Zr, b_reg), sigma=s1),
                pm.Normal.dist(mu=mu2, sigma=s2),
            ],
            observed=yv,
        )
        idata = pm.sample(**SAMPLE_KW)
    return m, idata, d, yv


if __name__ == "__main__":
    print("module — run step7_run.py")
