"""Verify every headline number against the final run logs, then save them.

For each number this script:
  1. finds the line in analysis/audit/runlogs/ that prints it (no line -> FAIL),
  2. checks the logged value against the claim in CLAUDE.md, allowing only
     for the rounding the claim uses (disagreement -> FAIL),
  3. where the data files allow it, recomputes the number independently and
     checks it against the log at the precision the log printed (-> FAIL).

A number is PASS only if a log line holds it and nothing disagrees.
The value stored in data/headline_numbers.json is the LOGGED value (the final
run), with its source file:line, the recomputed value and the status.

Not re-run here (too slow, or the inputs are not in this repository); these are
checked against their log line only and marked "log only":
  - the crossover's 95% bootstrap interval (1,200 block-bootstrap refits, 14_a3.txt)
  - weak persistence AUC on the holdout (no weak-persistence column is saved)
  - plain persistence and climatology AUC in training (no per-day columns saved;
    cross-checked against step6b_summary.csv from the same run instead)

Run from the project root:  python make_numbers.py
Exit code is 1 if any number FAILs.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LOGS = ROOT / "analysis" / "audit" / "runlogs"

R20 = 1 / (1 + 20)                  # threshold at hypothetical cost ratio r = 20
RECORD_END = pd.Timestamp("2026-09-30")   # config.ANALYSIS_END in analysis/src/config.py
EPISODE_GAP_DAYS = 3                # config.EPISODE_GAP_DAYS
OZONE_PM25_LINE = 40.0              # 13_a2.txt: "no region's PM2.5 reached 40.0 ug/m3"

# Model E terms, copied from analysis/src/step6a_regression.py (MODEL_E)
MODEL_E = ["fires_sumatra_s6", "fires_kalimantan_s6",
           "align_sumatra_s6", "fxa_sumatra_s6",
           "align_kalimantan_s6", "fxa_kalimantan_s6",
           "sg_rain", "sg_windspeed", "sg_blh",
           "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2", "oni"]
HAC_MAXLAGS = 14                    # config.NEWEY_WEST_MAXLAGS


# --------------------------------------------------------------------------
# Reading the logs
# --------------------------------------------------------------------------
def find_in_log(fname: str, pattern: str, after: str | None = None):
    """First line in LOGS/fname matching `pattern` (searching only after the
    first line matching `after`, if given). Returns (groups, line_no, text)
    or None. Line numbers are 1-based, as in `cat -n`."""
    lines = (LOGS / fname).read_text().splitlines()
    start = 0
    if after is not None:
        hits = [i for i, l in enumerate(lines) if re.search(after, l)]
        if not hits:
            return None
        start = hits[0] + 1
    for i in range(start, len(lines)):
        m = re.search(pattern, lines[i])
        if m:
            return m.groups(), i + 1, lines[i].strip()
    return None


def decimals(s: str) -> int:
    return len(s.split(".")[1]) if "." in s else 0


# --------------------------------------------------------------------------
# The checks
# --------------------------------------------------------------------------
RESULTS: dict[str, dict] = {}


def check(key, label, *, log, pattern, after=None, group=0,
          claim=None, claim_tol=None, recomputed=None, recompute_from=None,
          recompute_tol=None, unit=None, note=None):
    """Record one number. `claim` is the CLAUDE.md figure (None if CLAUDE.md
    gives none); `claim_tol` is the rounding it allows."""
    rec = dict(label=label, unit=unit, claim=claim, note=note,
               source=None, log_line=None, value=None,
               recomputed=recomputed, recomputed_from=recompute_from)
    problems = []
    hit = find_in_log(log, pattern, after)
    if hit is None:
        problems.append(f"no line in {log} matches")
    else:
        groups, ln, text = hit
        raw = groups[group].replace(",", "")
        val = float(raw)
        rec.update(source=f"analysis/audit/runlogs/{log}:{ln}", log_line=text,
                   value=int(val) if val.is_integer() and "." not in raw else val)
        if claim is not None:
            tol = claim_tol if claim_tol is not None else 0.0
            if abs(val - claim) > tol + 1e-12:
                problems.append(f"log says {raw}, CLAUDE.md says {claim}")
        if recomputed is not None:
            tol = (recompute_tol if recompute_tol is not None
                   else 0.5 * 10 ** -decimals(raw) + 1e-9)
            if abs(recomputed - val) > tol:
                problems.append(f"recomputed {recomputed:.6g} != logged {raw}")
    rec["status"] = "FAIL" if problems else "PASS"
    rec["problems"] = problems
    if recomputed is None and not problems:
        rec["status_detail"] = "log only"
    RESULTS[key] = rec


def derived(key, label, *, formula, inputs, fn, claim=None, claim_tol=None,
            unit=None, note=None):
    """A number that no log line prints but that is pure arithmetic on numbers
    that DO have a log line. Status DERIVED (never PASS). Every input must
    itself be PASS, and must carry a file:line source."""
    ins, problems = [], []
    for k in inputs:
        r = RESULTS[k]
        if r["status"] != "PASS" or r["source"] is None:
            problems.append(f"input {k} is not a logged PASS")
        ins.append(dict(key=k, value=r["value"], source=r["source"]))
    val = fn(*[RESULTS[k]["value"] for k in inputs]) if not problems else None
    if val is not None and claim is not None and abs(val - claim) > (claim_tol or 0) + 1e-12:
        problems.append(f"derived {val:.4g} disagrees with CLAUDE.md {claim}")
    RESULTS[key] = dict(label=label, unit=unit, claim=claim, note=note,
                        source=None, log_line=None, value=val,
                        formula=formula, inputs=ins,
                        recomputed=None, recomputed_from=None,
                        status="FAIL" if problems else "DERIVED",
                        problems=problems)


def auc(y, p):
    return float(roc_auc_score(y, p))


# --------------------------------------------------------------------------
def main() -> int:
    daily = pd.read_csv(DATA / "haze_daily.csv", parse_dates=["date"],
                        index_col="date")
    panel = pd.read_parquet(DATA / "panel_national_ext.parquet")
    pred = pd.read_parquet(DATA / "predictions_h2.parquet")          # issue-date index
    hold = pd.read_parquet(DATA / "holdout_predictions_h2.parquet")  # issue-date index
    s6b = pd.read_csv(DATA / "step6b_summary.csv").set_index("h")
    ccf = np.load(DATA / "ccf_results.npy", allow_pickle=True).item()
    mask = json.loads((DATA / "fires_2026_mask_meta.json").read_text())

    # Prediction files are indexed by ISSUE date: y equals "PSI > 100 two days later".
    for d in (pred, hold):
        assert (d.y.values == panel.loc[d.index, "y_exceed100_h2"].values).all()

    # ---- 1. The record ---------------------------------------------------
    rec_days = daily.loc[:RECORD_END]
    check("record_days", "Days in the record, 1 Apr 2014 to 30 Sep 2026",
          log="12_a1.txt", pattern=r"national \((\d+), 10\)",
          claim=4566, recomputed=len(rec_days),
          recompute_from="data/haze_daily.csv rows to 2026-09-30", unit="days")
    check("record_days_ext", "Days with the October 2026 extension (to 27 Oct)",
          log="10_oct_build.txt", pattern=r"extended panel \((\d+), 97\)",
          claim=4593, recomputed=len(daily),
          recompute_from="data/haze_daily.csv rows", unit="days")

    exceed = rec_days.psi_t > 100
    check("exceed_days", "Days with max regional 24-hr PSI above 100",
          log="12_a1.txt", pattern=r"PSI>100 days total\s+:\s+(\d+)",
          claim=91, recomputed=int(exceed.sum()),
          recompute_from="data/haze_daily.csv psi_t > 100", unit="days")

    ex_dates = list(rec_days.index[exceed])
    episodes = [[ex_dates[0]]]
    for d in ex_dates[1:]:          # same rule as audit/recheck/a1_data_layer.py
        if (d - episodes[-1][-1]).days <= EPISODE_GAP_DAYS + 1:
            episodes[-1].append(d)
        else:
            episodes.append([d])
    check("episodes", "Episodes those days form (gaps of 3 days or fewer joined)",
          log="12_a1.txt", pattern=r"episodes with gap<= 3\+1 days : (\d+)",
          claim=17, recomputed=len(episodes),
          recompute_from="data/haze_daily.csv, episode rule of a1_data_layer.py",
          unit="episodes")

    # ---- 2. Lags ----------------------------------------------------------
    # Claim: PM2.5 correlates most strongly with Sumatran fires on the same day
    # and with Kalimantan fires one day earlier (prewhitened CCF). The peak lag
    # is recomputed from ccf_results.npy; the log line is the fire window Step 6
    # chose from that CCF, whose start must equal the peak.
    peak_s = int(np.argmax(ccf["sumatra"]["ccf"]))
    peak_k = int(np.argmax(ccf["kalimantan"]["ccf"]))
    check("lag_sumatra", "Lag of strongest Sumatra fire-PM2.5 correlation",
          log="14_a3.txt", pattern=r"sumatra fires lags \((\d+),(\d+)\)", group=0,
          claim=0, recomputed=peak_s, recompute_from="argmax of data/ccf_results.npy['sumatra']",
          unit="days", note="Log line gives the fire window chosen from the CCF, lags (0,1).")
    check("lag_kalimantan", "Lag of strongest Kalimantan fire-PM2.5 correlation",
          log="14_a3.txt", pattern=r"kalimantan fires lags \((\d+),(\d+)\)", group=0,
          claim=1, recomputed=peak_k, recompute_from="argmax of data/ccf_results.npy['kalimantan']",
          unit="days", note="Log line gives the fire window chosen from the CCF, lags (1,2).")

    # ---- 3. Regression (Model E), refit from the panel ---------------------
    tr = panel[panel.split == "train"][MODEL_E + ["logpm25_t"]].dropna()
    X = sm.add_constant(tr[MODEL_E])
    ols = sm.OLS(tr["logpm25_t"], X).fit()
    hac = ols.get_robustcov_results(cov_type="HAC", maxlags=HAC_MAXLAGS)
    names = ["const"] + MODEL_E
    ratio = float(np.mean([hac.bse[names.index(n)] / ols.bse[n] for n in MODEL_E]))
    a = ols.params["align_sumatra_s6"]
    b = ols.params["fxa_sumatra_s6"]
    crossover = float(np.expm1(-a / b))

    check("n_regression", "Regression sample (training days)",
          log="03_step6a.txt", pattern=r"n = ([\d,]+)\s",
          recomputed=len(tr), recompute_from="refit on panel train rows", unit="days")
    check("r2", "Regression R-squared (Model E)",
          log="03_step6a.txt", pattern=r"R2 = ([\d.]+)",
          claim=0.48, claim_tol=0.005, recomputed=float(ols.rsquared),
          recompute_from="OLS refit, data/panel_national_ext.parquet")
    check("hac_ratio", "HAC standard errors vs naive, mean over the 14 terms",
          log="03_step6a.txt", pattern=r"HAC errors are ([\d.]+)x",
          claim=1.77, recomputed=ratio,
          recompute_from="OLS refit, HAC(14)", unit="times")
    check("crossover", "Wind-by-fires crossover (Sumatra), fires per day",
          log="14_a3.txt", pattern=r"crossover point estimate ([\d.]+)",
          claim=16, claim_tol=0.5, recomputed=crossover,
          recompute_from="expm1(-a/b) from the OLS refit", unit="fires/day",
          note="Unit is a two-day log-mean of daily counts, not a raw daily count (14_a3.txt A3.1).")
    check("crossover_lo", "Crossover 95% interval, lower",
          log="14_a3.txt", pattern=r"95% block-bootstrap CI\s+\[([\d.]+), ([\d.]+)\]",
          group=0, claim=7, claim_tol=0.5, unit="fires/day",
          note="1,200 block-bootstrap refits; not re-run here.")
    check("crossover_hi", "Crossover 95% interval, upper",
          log="14_a3.txt", pattern=r"95% block-bootstrap CI\s+\[([\d.]+), ([\d.]+)\]",
          group=1, claim=29, claim_tol=0.5, unit="fires/day",
          note="1,200 block-bootstrap refits; not re-run here.")

    # ---- 4. Two-day-ahead AUC, training years (rolling origin) -------------
    after_h2 = r"POOLED SCORES, h = 2"
    check("auc_model", "Two-day AUC, model (pooled across folds)",
          log="04_step6b.txt", pattern=r"Model C\s+([\d.]+)", after=after_h2,
          claim=0.871, recomputed=auc(pred.y, pred.p_model),
          recompute_from="data/predictions_h2.parquet p_model")
    check("auc_clim", "Two-day AUC, seasonal climatology",
          log="04_step6b.txt", pattern=r"seasonal climatology\s+([\d.]+)", after=after_h2,
          claim=0.820, recomputed=float(s6b.loc[2, "auc_clim"]),
          recompute_from="data/step6b_summary.csv (same run; no per-day column saved)")
    check("auc_plain_persist", "Two-day AUC, plain persistence",
          log="04_step6b.txt", pattern=r"^\s*persistence\s+([\d.]+)", after=after_h2,
          claim=0.670, recomputed=float(s6b.loc[2, "auc_persist"]),
          recompute_from="data/step6b_summary.csv (same run; no per-day column saved)")
    check("auc_strong_persist", "Two-day AUC, strong persistence (2 features)",
          log="06_pre_step8.txt", pattern=r"persistence ONLY\s+2\s+([\d.]+)",
          claim=0.883, recomputed=auc(pred.y, pred.p_persist),
          recompute_from="data/predictions_h2.parquet p_persist")

    folds = []
    for yr, g in pred.groupby(pred.index.year):     # as audit/recheck/a5_classifier.py
        if 0 < g.y.sum() < len(g):
            folds.append((len(g), auc(g.y, g.p_model)))
    wmean = sum(n * v for n, v in folds) / sum(n for n, _ in folds)
    check("auc_fold_mean", "Two-day AUC, mean of per-fold AUCs (n-weighted)",
          log="16_a5.txt", pattern=r"MEAN of per-fold AUCs \(n-weighted\)\s+([\d.]+)",
          claim=0.692, recomputed=wmean,
          recompute_from="data/predictions_h2.parquet, by issue year, scorable folds")
    check("n_scorable_folds", "Scorable folds behind that mean",
          log="16_a5.txt", pattern=r"over (\d+) scorable folds",
          recomputed=len(folds), recompute_from="data/predictions_h2.parquet", unit="folds")

    # ---- 5. Decision rule at r = 20 (training years) ----------------------
    ons = pred[~pred.continuation]                   # onset subset, step8 'onset'
    flag = ons.p_model > R20
    after_onset = r"--- ONSET \(8 events"
    r20_line = r"^\s+20\s+0\.0476\s+(\d+)\s+(\d+)\s+(\d+)"
    check("onsets_total", "Episode onsets in the training years",
          log="08_step8.txt", pattern=r"--- ONSET \((\d+) events in ([\d,]+) days",
          claim=8, recomputed=int(ons.onset.sum()),
          recompute_from="data/predictions_h2.parquet onset", unit="onsets")
    check("onset_subset_days", "Days in the onset subset (continuation days removed)",
          log="08_step8.txt", pattern=r"--- ONSET \((\d+) events in ([\d,]+) days",
          group=1, recomputed=len(ons),
          recompute_from="data/predictions_h2.parquet", unit="days")
    check("r20_flagged", "Days flagged at r=20, onset subset",
          log="08_step8.txt", pattern=r20_line, after=after_onset, group=0,
          claim=69, recomputed=int(flag.sum()),
          recompute_from="p_model > 1/21 on the onset subset", unit="days")
    check("r20_onsets_caught", "Onsets caught at r=20",
          log="08_step8.txt", pattern=r20_line, after=after_onset, group=1,
          claim=2, recomputed=int((flag & ons.onset).sum()),
          recompute_from="p_model > 1/21 on onset days", unit="onsets")
    check("r20_flagged_pooled", "Days flagged at r=20, all days (pooled)",
          log="08_step8.txt", pattern=r20_line, after=r"--- POOLED \(21 events",
          group=0, recomputed=int((pred.p_model > R20).sum()),
          recompute_from="p_model > 1/21 on all 3,361 days", unit="days",
          note="CLAUDE.md gives no figure for this; it is the count a school would actually see.")
    check("pooled_days", "Days scored, all days (pooled)",
          log="08_step8.txt", pattern=r"--- POOLED \((\d+) events in ([\d,]+) days",
          group=1, recomputed=len(pred), recompute_from="data/predictions_h2.parquet",
          unit="days")
    derived("onset_subset_years", "Years spanned by the onset subset",
            formula="onset_subset_days / 365.25", inputs=["onset_subset_days"],
            fn=lambda d: d / 365.25, unit="years")
    derived("r20_cancel_per_onset", "Flagged days per onset caught at r=20",
            formula="r20_flagged / r20_onsets_caught",
            inputs=["r20_flagged", "r20_onsets_caught"], fn=lambda f, c: f / c,
            claim=35, claim_tol=0.5, unit="days/onset")
    derived("r20_cancel_per_year", "Flagged days per year at r=20, onset subset",
            formula="r20_flagged / (onset_subset_days / 365.25)",
            inputs=["r20_flagged", "onset_subset_days"], fn=lambda f, d: f / (d / 365.25),
            claim=7.5, claim_tol=0.05, unit="days/year")
    derived("r20_alerts_per_year_pooled", "Alerts per year at r=20, every day",
            formula="r20_flagged_pooled / (pooled_days / 365.25)",
            inputs=["r20_flagged_pooled", "pooled_days"], fn=lambda f, d: f / (d / 365.25),
            unit="days/year")

    # ---- 6. Ozone onsets and the AUC on real haze onsets -----------------
    onset_days = pred.index[pred.onset]
    target_pm25max = panel.loc[onset_days, "y_pm25max_h2"]   # max regional PM2.5 on target day
    ozone = target_pm25max < OZONE_PM25_LINE
    check("ozone_onsets", "Onsets that were ozone-driven, not smoke",
          log="13_a2.txt", pattern=r"(\d+) of (\d+) testable onsets are NOT transboundary haze",
          claim=4, recomputed=int(ozone.sum()),
          recompute_from="target-day max regional PM2.5 < 40 ug/m3 (panel y_pm25max_h2)",
          unit="onsets")
    haze = pred[~pred.continuation & ~pred.index.isin(onset_days[ozone])]
    check("auc_haze_onsets_model", "AUC on the 4 real haze onsets, model",
          log="13_a2.txt", pattern=r"AUC model ([\d.]+)\s+AUC persistence ([\d.]+)",
          after=r"HAZE ONSETS ONLY", group=0,
          recomputed=auc(haze.onset, haze.p_model),
          recompute_from="data/predictions_h2.parquet, ozone onsets and continuations removed",
          note="CLAUDE.md asked for this to be re-verified; it gives no figure. 4 events only.")
    check("auc_haze_onsets_persist", "AUC on the 4 real haze onsets, strong persistence",
          log="13_a2.txt", pattern=r"AUC model ([\d.]+)\s+AUC persistence ([\d.]+)",
          after=r"HAZE ONSETS ONLY", group=1,
          recomputed=auc(haze.onset, haze.p_persist),
          recompute_from="data/predictions_h2.parquet p_persist")

    # ---- 7. Sealed 2026 holdout -------------------------------------------
    check("holdout_days", "Holdout days scored",
          log="16_a5.txt", pattern=r"holdout rows (\d+), events (\d+)", group=0,
          claim=239, recomputed=len(hold),
          recompute_from="data/holdout_predictions_h2.parquet", unit="days")
    check("holdout_events", "Holdout exceedance days",
          log="16_a5.txt", pattern=r"holdout rows (\d+), events (\d+)", group=1,
          claim=15, recomputed=int(hold.y.sum()),
          recompute_from="data/holdout_predictions_h2.parquet", unit="days")
    sep = hold[hold.index.month == 9]                # issue month, as a5_classifier.py
    check("holdout_events_in_sep", "Holdout events inside September",
          log="16_a5.txt", pattern=r"events inside September : (\d+) of (\d+)",
          claim=15, recomputed=int(sep.y.sum()),
          recompute_from="issue month 9", unit="days")
    after3 = r"^3\. DISCRIMINATION"
    for key, lab, pat, claim, col in [
        ("auc_holdout_model", "Holdout AUC, whole year, model", r"Model C \(final\)\s+([\d.]+)", 0.962, "p_model"),
        ("auc_holdout_strong", "Holdout AUC, whole year, strong persistence", r"strong persistence\s+([\d.]+)", 0.954, "p_strong"),
        ("auc_holdout_weak", "Holdout AUC, whole year, weak persistence", r"weak persistence\s+([\d.]+)", 0.684, None),
        ("auc_holdout_clim", "Holdout AUC, whole year, climatology", r"seasonal climatology\s+([\d.]+)", 0.976, "p_clim"),
    ]:
        check(key, lab, log="09_step9.txt", pattern=pat, after=after3, claim=claim,
              recomputed=auc(hold.y, hold[col]) if col else None,
              recompute_from=f"data/holdout_predictions_h2.parquet {col}" if col else None,
              note=None if col else "No weak-persistence column saved; log only.")
    after_sep = r"AUC restricted to September only"
    for key, lab, col, claim in [
        ("auc_sep_model", "Holdout AUC inside September, model", "p_model", 0.462),
        ("auc_sep_strong", "Holdout AUC inside September, strong persistence", "p_strong", 0.441),
        ("auc_sep_clim", "Holdout AUC inside September, climatology", "p_clim", 0.579),
    ]:
        check(key, lab, log="16_a5.txt", pattern=rf"{col}\s+AUC ([\d.]+)", after=after_sep,
              claim=claim, recomputed=auc(sep.y, sep[col]),
              recompute_from=f"data/holdout_predictions_h2.parquet {col}, issue month 9")
    check("sep_days", "September days in the holdout",
          log="16_a5.txt", pattern=r"September rows in holdout\s+: (\d+)",
          claim=28, recomputed=len(sep), recompute_from="issue month 9", unit="days")
    check("sep_flagged_r20", "September days the rule flags at r=20",
          log="16_a5.txt", pattern=r"flagged at r=20 \(p>=0\.0476\)\s+: (\d+)",
          claim=28, recomputed=int((sep.p_model >= R20).sum()),
          recompute_from="p_model >= 1/21, issue month 9", unit="days")

    # ---- 7b. Bayesian regime model (step 7, not re-run) -------------------
    reg = pd.read_parquet(DATA / "regime_probabilities.parquet")
    check("smoke_regime_days", "Days assigned to the smoke regime (P > 0.5)",
          log="07_step7.txt", pattern=r"days assigned to the smoke regime \(P > 0\.5\): ([\d,]+) of ([\d,]+)",
          group=0, recomputed=int((reg.p_smoke > 0.5).sum()),
          recompute_from="data/regime_probabilities.parquet p_smoke > 0.5", unit="days")
    check("regime_days_total", "Days scored by the regime model",
          log="07_step7.txt", pattern=r"days assigned to the smoke regime \(P > 0\.5\): ([\d,]+) of ([\d,]+)",
          group=1, recomputed=len(reg),
          recompute_from="data/regime_probabilities.parquet rows", unit="days")

    # ---- 7c. Bayesian appendix figures (log only: PyMC traces not in this repo)
    L7 = "07_step7.txt"
    check("bayes_ci_width_ratio", "Credible / confidence interval width",
          log=L7, pattern=r"Credible intervals average ([\d.]+)x")
    for term, key in [("fires_sumatra_s6", "bayes_pdir_fires_sumatra"),
                      ("fxa_sumatra_s6", "bayes_pdir_fxa_sumatra"),
                      ("fires_kalimantan_s6", "bayes_pdir_fires_kalimantan")]:
        check(key, f"P(coefficient > 0), {term}", log=L7,
              pattern=rf"^\s*{term}\s+([\d.]+)\s+(strong|leaning|no)",
              after=r"POSTERIOR PROBABILITY OF DIRECTION")
    check("bayes_ppc_run_obs", "Longest exceedance run, observed", log=L7,
          pattern=r"observed (\d+);\s+replicated mean ([\d.]+), 95% \[(\d+), (\d+)\]",
          after=r"CHECK 2", unit="days")
    check("bayes_ppc_run_rep", "Longest exceedance run, replicated mean", log=L7,
          pattern=r"observed (\d+);\s+replicated mean ([\d.]+), 95% \[(\d+), (\d+)\]",
          after=r"CHECK 2", group=1, unit="days")
    check("bayes_region_sd", "Between-region SD of intercepts (log-odds)", log=L7,
          pattern=r"between-region SD \(log-odds\) = ([\d.]+)")
    for reg_ in ["central", "east", "north", "south", "west"]:
        check(f"bayes_fire_slope_{reg_}", f"Fire slope, {reg_} region (posterior mean)",
              log=L7, pattern=rf"^\s*{reg_}\s+([\d.]+)\s+\[",
              after=r"REGION-VARYING RESPONSE TO SUMATRAN FIRES")
    check("bayes_p_west_gt_north", "P(west fire slope > north)", log=L7,
          pattern=r"P\(west > north\) = ([\d.]+)")
    check("bayes_regime_ratio", "Smoke regime PM2.5 vs baseline (times)", log=L7,
          pattern=r"smoke regime sits ([\d.]+)x higher")
    check("bayes_regime_busiest_q", "Mean P(smoke) in busiest Sumatran-fire quartile", log=L7,
          pattern=r"busiest quartile\s+([\d.]+)")

    # ---- 8. 2026 fire mask (supports the data-dictionary caveat) ----------
    for key, lab, pat, field, scale in [
        ("mask_precision", "2026 fire mask precision", r"precision ([\d.]+)%", "mask_precision", 100),
        ("mask_recall", "2026 fire mask recall (share of non-vegetation removed)", r"recall ([\d.]+)%", "mask_recall", 100),
        ("mask_bias", "2026 fire count bias after mask", r"residual count bias \+([\d.]+)%", "mask_count_bias", 100),
    ]:
        check(key, lab, log="10_oct_build.txt", pattern=pat, after=r"^\s+chosen:",
              recomputed=mask[field] * scale,
              recompute_from="data/fires_2026_mask_meta.json", unit="percent")

    # ---- Report ------------------------------------------------------------
    width = max(len(r["label"]) for r in RESULTS.values())
    n_fail = n_der = 0
    print(f"{'status':<7}  {'number':<{width}}  {'value':>9}  {'recomputed':>10}  source")
    for key, r in RESULTS.items():
        n_fail += r["status"] == "FAIL"
        n_der += r["status"] == "DERIVED"
        logged = "-" if r["value"] is None else f"{r['value']:.4g}"
        recomp = "-" if r["recomputed"] is None else f"{r['recomputed']:.4g}"
        tag = r["status"] + ("*" if r.get("status_detail") == "log only" else "")
        src = r["source"] or ("= " + r["formula"] if r.get("formula") else "-")
        print(f"{tag:<7}  {r['label']:<{width}}  {logged:>9}  {recomp:>10}  {src}")
        for p in r["problems"]:
            print(f"{'':9}-> {p}")
    n_pass = len(RESULTS) - n_fail - n_der
    print(f"\n{n_pass} PASS, {n_der} DERIVED, {n_fail} FAIL   "
          "(* = PASS on the log line only, not recomputed; DERIVED = arithmetic on logged PASS numbers)")

    v = {k: r["value"] for k, r in RESULTS.items()}
    statements = {
        "decision_rule": (
            f"{v['r20_flagged']} flagged days across {v['onset_subset_days']:,} days "
            f"(about {v['onset_subset_years']:.1f} years) to catch {v['r20_onsets_caught']} "
            f"of {v['onsets_total']} onsets: {v['r20_cancel_per_onset']:.1f} days per onset, "
            f"{v['r20_cancel_per_year']:.1f} a year (derived). Applied to every day, the rule "
            f"raises {v['r20_flagged_pooled']} alerts, about "
            f"{v['r20_alerts_per_year_pooled']:.1f} a year (derived)."),
        "lag": ("PM2.5 correlates most strongly with Sumatran fire counts on the same day "
                "and with Kalimantan counts one day earlier (ccf_results.npy, after prewhitening)"),
        "ozone": (f"{v['ozone_onsets']} of {v['onsets_total']} onsets were ozone-driven, not smoke: "
                  "found in a post-hoc audit, rule: no region's PM2.5 reached 40 µg/m³"),
    }
    assert v["lag_sumatra"] == 0 and v["lag_kalimantan"] == 1   # the lag sentence depends on it
    for s in statements.values():
        print("  " + s)

    out = dict(
        generated_by="make_numbers.py",
        rule="value = number printed in the final run log; status PASS only if a "
             "log line holds it and no check disagrees. DERIVED = arithmetic on "
             "PASS numbers only, formula and inputs listed.",
        all_pass=n_fail == 0,
        statements=statements,
        numbers=RESULTS,
    )
    (DATA / "headline_numbers.json").write_text(json.dumps(out, indent=2, default=float))
    print("wrote data/headline_numbers.json")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
