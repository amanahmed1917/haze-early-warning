"""
Step 9 — open the 2026 holdout. Once.

Specification frozen in audit/PREREGISTRATION_step9.md before this ran.

Everything the model needs — feature selection, the L1 penalty, the
standardisation means and SDs, every baseline parameter — is computed on the
TRAINING SPLIT ONLY and then applied, unchanged, to 2026. `assert_no_leakage`
below checks that claim rather than asserting it in a comment.

WHAT THIS HOLDOUT CAN AND CANNOT SETTLE
---------------------------------------
273 days, 15 exceedance days, **2 episodes**, **2 onset days**. It is
effectively two observations, 3.1x more event-dense than training, and part of
its fire data comes from the near-real-time product. A good score here is weak
evidence; so is a bad one. The rolling-origin estimate remains the headline and
this is a sanity check on a single weather system.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "audit"))
import config as C
from step6b_classifier import (CANDIDATES, MAX_FEATURES, climatology_baseline,
                               persistence_baseline)
from step8_decision import net_benefit, nb_ci, BLOCK

OUT = ROOT / "data" / "decision"
FIG = ROOT / "figures"
PERSIST_FEATURES = ["logpm25_w0_2", "exceed_t"]
RNG = np.random.default_rng(630)
pd.set_option("display.width", 220)


def hdr(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def load_split(h: int):
    d = pd.read_parquet(ROOT / "data" / "processed" / "panel_national.parquet")
    cols = CANDIDATES + [f"y_exceed100_h{h}", "split"]
    d = d[cols].dropna(subset=CANDIDATES + [f"y_exceed100_h{h}"])
    tr = d[d.split == "train"]
    ho = d[d.split == "holdout"]
    return (tr[CANDIDATES], tr[f"y_exceed100_h{h}"].astype(int).to_numpy(),
            tr.index,
            ho[CANDIDATES], ho[f"y_exceed100_h{h}"].astype(int).to_numpy(),
            ho.index)


def fit_final(Xtr, ytr, features=None):
    """Fit once on ALL training data. Nothing here sees 2026."""
    cols = features or list(Xtr.columns)
    sc = StandardScaler().fit(Xtr[cols])
    Ztr = sc.transform(Xtr[cols])
    inner = LogisticRegressionCV(
        Cs=np.logspace(-3, 1, 15), cv=5, penalty="l1", solver="liblinear",
        scoring="neg_log_loss", max_iter=5000, refit=True,
    ).fit(Ztr, ytr)
    keep = np.flatnonzero(inner.coef_[0] != 0)
    if len(keep) > MAX_FEATURES:
        keep = keep[np.argsort(-np.abs(inner.coef_[0][keep]))][:MAX_FEATURES]
    if len(keep) == 0:
        keep = np.array([cols.index("logpm25_w0_2")])
    final = LogisticRegression(C=float(inner.C_[0]), penalty="l2",
                               solver="lbfgs", max_iter=5000
                               ).fit(Ztr[:, keep], ytr)
    sel = [cols[i] for i in keep]
    return dict(scaler=sc, cols=cols, keep=keep, model=final, selected=sel,
                C=float(inner.C_[0]))


def predict(fit, X):
    Z = fit["scaler"].transform(X[fit["cols"]])
    return fit["model"].predict_proba(Z[:, fit["keep"]])[:, 1]


def assert_no_leakage(fit, Xtr, Xho):
    """Verify the claim that nothing from 2026 touched the fit.

    The scaler's means must equal the TRAINING means exactly. If 2026 had been
    included anywhere in fitting, they would not.
    """
    mu_fit = fit["scaler"].mean_
    mu_train = Xtr[fit["cols"]].mean().to_numpy()
    mu_both = pd.concat([Xtr, Xho])[fit["cols"]].mean().to_numpy()
    ok_train = np.allclose(mu_fit, mu_train, rtol=1e-10)
    ok_not_both = not np.allclose(mu_fit, mu_both, rtol=1e-6)
    print(f"  [{'PASS' if ok_train else 'FAIL'}] scaler means equal the "
          f"TRAINING means exactly")
    print(f"  [{'PASS' if ok_not_both else 'FAIL'}] scaler means differ from "
          f"train+holdout means (so 2026 was not included)")
    print(f"      max |diff| vs train  : {np.abs(mu_fit-mu_train).max():.2e}")
    print(f"      max |diff| vs pooled : {np.abs(mu_fit-mu_both).max():.2e}")
    return ok_train and ok_not_both


def episodes_of(idx, y):
    ev = idx[y == 1]
    if len(ev) == 0:
        return [], set()
    grp = (pd.Series(ev).diff().dt.days > C.EPISODE_GAP_DAYS + 1).cumsum()
    eps = [(g.min(), g.max(), len(g)) for _, g in pd.Series(ev).groupby(grp)]
    onset = {e[0] for e in eps}
    return eps, onset


def auc_ci(y, p, n_boot=2000):
    n = len(y); nb = int(np.ceil(n / BLOCK)); v = []
    for _ in range(n_boot):
        st = RNG.integers(0, max(n - BLOCK, 1), size=nb)
        ix = np.concatenate([np.arange(s, s + BLOCK) for s in st])[:n]
        yy = y[ix]
        if yy.sum() == 0 or (1 - yy).sum() == 0:
            continue
        v.append(roc_auc_score(yy, p[ix]))
    v = np.array(v)
    return (np.quantile(v, 0.025), np.quantile(v, 0.975)) if len(v) else (np.nan, np.nan)


# ---------------------------------------------------------------------------
def main():
    print("STEP 9 — THE HOLDOUT, OPENED ONCE")
    print("Spec frozen in audit/PREREGISTRATION_step9.md\n")

    results = {}
    for h in C.FORECAST_HORIZONS:
        Xtr, ytr, itr, Xho, yho, iho = load_split(h)

        if h == C.FORECAST_HORIZONS[0]:
            hdr("1. STRUCTURAL INTEGRITY")
            print(f"  training rows {len(Xtr):,}  ({itr.min().date()} .. "
                  f"{itr.max().date()}),  {int(ytr.sum())} events")
            print(f"  holdout  rows {len(Xho):,}  ({iho.min().date()} .. "
                  f"{iho.max().date()}),  {int(yho.sum())} events")
            full = pd.date_range(C.HOLDOUT_START, C.ANALYSIS_END, freq="D")
            print(f"  holdout days available {len(Xho)} of {len(full)} "
                  f"({len(full)-len(Xho)} lost to missing predictors)")

        fit = fit_final(Xtr, ytr)
        if h == C.FORECAST_HORIZONS[0]:
            print(f"\n  FINAL MODEL (fitted on training only)")
            print(f"  selected {len(fit['selected'])} of {len(CANDIDATES)} "
                  f"candidates, C = {fit['C']:.4f}")
            for nm, co in zip(fit["selected"], fit["model"].coef_[0]):
                print(f"     {nm:<24}{co:>+8.3f}")
            print()
            ok = assert_no_leakage(fit, Xtr, Xho)
            if not ok:
                raise AssertionError("holdout leaked into the fit — STOP")

        fit_p = fit_final(Xtr, ytr, features=PERSIST_FEATURES)
        p_m = predict(fit, Xho)
        p_s = predict(fit_p, Xho)
        p_w = persistence_baseline(Xtr, ytr, Xho)
        p_c = climatology_baseline(itr, ytr, iho)
        results[h] = dict(y=yho, idx=iho, model=p_m, strong=p_s,
                          weak=p_w, clim=p_c, fit=fit)

    # ------------------------------------------------------------------
    h = C.HEADLINE_HORIZON
    r = results[h]
    y, idx, iho = r["y"], r["idx"], r["idx"]
    eps, onset = episodes_of(idx, y)

    hdr(f"2. WHAT THE HOLDOUT ACTUALLY CONTAINS (h = t+{h})")
    print(f"  {len(idx)} days, {int(y.sum())} exceedance days, "
          f"{len(eps)} episodes:")
    for a, b, n in eps:
        print(f"    {a.date()} .. {b.date()}   {n} days")
    print(f"  onset days: {len(onset)}  -> any onset conclusion here is")
    print(f"  DESCRIPTIVE, not evidence (pre-registered).")
    print(f"  event rate {y.mean():.2%} vs training 1.77% "
          f"({y.mean()/0.0177:.1f}x denser)")

    hdr(f"3. DISCRIMINATION (h = t+{h})")
    print(f"  {'scorer':<26}{'AUC':>8}{'95% CI (block boot)':>24}"
          f"{'Brier':>10}{'log loss':>11}")
    for key, lab in [("model", "Model C (final)"),
                     ("strong", "strong persistence"),
                     ("weak", "weak persistence"),
                     ("clim", "seasonal climatology")]:
        p = r[key]
        lo, hi = auc_ci(y, p)
        print(f"  {lab:<26}{roc_auc_score(y, p):>8.3f}"
              f"{f'[{lo:.3f}, {hi:.3f}]':>24}"
              f"{brier_score_loss(y, p):>10.5f}{log_loss(y, p):>11.5f}")

    print(f"\n  BY SUBSET")
    is_on = np.array([i in onset for i in idx])
    is_cont = (y == 1) & ~is_on
    for lab, mask, tgt in [("onset vs quiet", ~is_cont, is_on.astype(int)),
                           ("continuation vs quiet", ~is_on,
                            is_cont.astype(int))]:
        t = tgt[mask]
        if t.sum() and (1 - t).sum():
            print(f"    {lab:<24}n={int(mask.sum()):>4}  events={int(t.sum()):>3}"
                  f"  AUC={roc_auc_score(t, r['model'][mask]):.3f}"
                  f"   persistence={roc_auc_score(t, r['strong'][mask]):.3f}")

    hdr(f"4. CALIBRATION ON THE HOLDOUT (h = t+{h})")
    p = r["model"]
    print(f"  {'band':<18}{'n':>6}{'predicted':>12}{'observed':>11}{'ratio':>9}")
    for lo_, hi_ in [(0, .01), (.01, .05), (.05, .15), (.15, .40), (.40, 1.01)]:
        m = (p >= lo_) & (p < hi_)
        if m.sum() >= 3:
            pr, ob = p[m].mean(), y[m].mean()
            print(f"  [{lo_:.2f}, {hi_:.2f}){'':<6}{int(m.sum()):>6}"
                  f"{pr:>12.4f}{ob:>11.4f}{ob/pr if pr>0 else np.nan:>9.2f}")
    band = (p >= 0.01) & (p < 0.25)
    if band.sum():
        print(f"\n  decision-relevant band [0.01, 0.25): n={int(band.sum())}, "
              f"predicted {p[band].mean():.4f}, observed {y[band].mean():.4f}")

    hdr(f"5. NET BENEFIT ON THE HOLDOUT (h = t+{h})")
    print(f"  {'subset':<14}{'r':>5}{'threshold':>11}{'model NB':>24}"
          f"{'persistence':>14}")
    for lab, mask, tgt in [("pooled", np.ones(len(y), bool), y),
                           ("onset", ~is_cont, is_on.astype(int))]:
        yy = np.asarray(tgt)[mask]
        pm_, ps_ = r["model"][mask], r["strong"][mask]
        # A block bootstrap needs events in most resamples to produce a
        # meaningful interval. With 2 onset events, 62% of 30-day block
        # resamples contain ZERO events, so the quantiles are degenerate and
        # can exclude the point estimate. Reporting that as a CI would be
        # worse than reporting none.
        estimable = yy.sum() >= 5
        for rr in (5, 20, 100):
            t = 1 / (1 + rr)
            if estimable:
                lo, hi = nb_ci(yy, pm_, t, n_boot=800)
                cell = f"{net_benefit(yy, pm_, t):+.5f} [{lo:+.5f},{hi:+.5f}]"
            else:
                cell = f"{net_benefit(yy, pm_, t):+.5f}  (CI not estimable)"
            print(f"  {lab:<14}{rr:>5}{t:>11.4f}{cell:>26}"
                  f"{net_benefit(yy, ps_, t):>14.5f}")
        if not estimable:
            print(f"  {'':<14}  only {int(yy.sum())} events — no interval is "
                  f"meaningful here; the point estimate is descriptive only")
        print()

    hdr("6. THE SP/NRT FIRE SEAM (red flag 8, tested at last)")
    pre = idx < pd.Timestamp("2026-07-01")
    print(f"  fire product switches from standard processing to near-real-time")
    print(f"  on 2026-07-01. If the seam mattered, performance should differ.")
    print(f"  {'period':<28}{'n':>6}{'events':>8}{'Brier':>10}{'AUC':>9}")
    for lab, m in [("Jan-Jun (SP product)", pre),
                   ("Jul-Sep (NRT product)", ~pre)]:
        yy, pp = y[m], r["model"][m]
        a = (roc_auc_score(yy, pp) if yy.sum() and (1 - yy).sum() else np.nan)
        print(f"  {lab:<28}{int(m.sum()):>6}{int(yy.sum()):>8}"
              f"{brier_score_loss(yy, pp):>10.5f}{a:>9.3f}")
    print(f"  NOTE: every holdout event falls in the NRT half, so the two")
    print(f"  periods are not comparable on event-based metrics. The SP half")
    print(f"  tells us only whether the model stays quiet when it should.")
    print(f"  mean predicted probability: SP half "
          f"{r['model'][pre].mean():.5f}, NRT half "
          f"{r['model'][~pre].mean():.5f}")

    hdr("7. DAY BY DAY THROUGH SEPTEMBER 2026")
    print(f"  What the model said each evening, two days ahead.\n")
    print(f"  {'target day':<13}{'actual':>8}{'model p':>10}{'persist p':>11}"
          f"{'r=20 call':>11}{'r=100 call':>12}")
    sep = (idx >= pd.Timestamp("2026-09-01")) & (idx <= pd.Timestamp("2026-09-30"))
    for i in np.flatnonzero(sep):
        d0 = idx[i]
        tag = "EXCEED" if y[i] == 1 else ""
        if d0 in onset:
            tag = "ONSET"
        c20 = "cancel" if r["model"][i] >= 1/21 else "-"
        c100 = "cancel" if r["model"][i] >= 1/101 else "-"
        print(f"  {str(d0.date()):<13}{tag:>8}{r['model'][i]:>10.4f}"
              f"{r['strong'][i]:>11.4f}{c20:>11}{c100:>12}")

    hdr("8. ALL HORIZONS")
    print(f"  {'h':>3}{'AUC model':>11}{'AUC strong':>12}{'Brier model':>13}"
          f"{'Brier strong':>14}")
    for hh in C.FORECAST_HORIZONS:
        rr = results[hh]
        print(f"  {hh:>3}{roc_auc_score(rr['y'], rr['model']):>11.3f}"
              f"{roc_auc_score(rr['y'], rr['strong']):>12.3f}"
              f"{brier_score_loss(rr['y'], rr['model']):>13.5f}"
              f"{brier_score_loss(rr['y'], rr['strong']):>14.5f}")

    out = pd.DataFrame({"y": y, "p_model": r["model"],
                        "p_strong": r["strong"], "p_clim": r["clim"]},
                       index=idx)
    out["onset"] = is_on
    out.to_parquet(OUT / "holdout_predictions_h2.parquet")
    print(f"\n  saved -> data/decision/holdout_predictions_h2.parquet")
    print("\n" + "=" * 78)
    print("HOLDOUT SPENT. No second run.")
    print("=" * 78)


if __name__ == "__main__":
    main()
