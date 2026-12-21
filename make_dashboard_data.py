"""Build data/dashboard_data.json: the only data the dashboard page uses.

Everything comes from data/ files. Build-time asserts:
  - cost-ratio counts at r = 5, 10, 20, 50, 100 equal analysis/audit/runlogs/08_step8.txt
    (onset table and pooled table), using the same rule the page uses: p > 1/(1+r);
  - the 2026 replay reproduces "28 of 28 September forecasts flagged at r = 20";
  - months with no coverage and unobserved fire days are null, never 0.

Run from the project root, after make_numbers.py:  python make_dashboard_data.py
"""
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LOG8 = ROOT / "analysis" / "audit" / "runlogs" / "08_step8.txt"
CHECK_R = [5, 10, 20, 50, 100]


def nz(x):
    """NaN -> None so JSON holds null (blank), never 0."""
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def log8_table(kind):
    """Rows of the ONSET or POOLED threshold table in 08_step8.txt:
    r -> (flagged, caught, missed, false_alarms)."""
    lines = LOG8.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if l.strip().startswith(f"--- {kind} ("))
    out = {}
    for l in lines[i + 2:i + 10]:
        p = l.split()
        out[int(p[0])] = tuple(int(x) for x in p[2:6])
    return out


def main():
    N = json.loads((DATA / "headline_numbers.json").read_text())
    assert N["all_pass"]
    V = {k: r["value"] for k, r in N["numbers"].items()}

    # ---- A. daily table for the planning explorer --------------------------
    d = pd.read_csv(DATA / "haze_daily.csv", parse_dates=["date"])
    d.loc[~d.fire_observed, "fire_count_total"] = float("nan")   # missing, never zero
    daily = dict(
        date=d.date.dt.strftime("%Y-%m-%d").tolist(),
        psi=d.psi_t.tolist(),
        fires=[nz(x) for x in d.fire_count_total.tolist()],
        fire_observed=d.fire_observed.tolist(),
    )
    assert all(f is None for f, o in zip(daily["fires"], daily["fire_observed"]) if not o)

    # ---- B. rolling-origin predictions for the cost-ratio slider -----------
    p = pd.read_parquet(DATA / "predictions_h2.parquet")
    preds = dict(p=p.p_model.round(8).tolist(), y=p.y.astype(int).tolist(),
                 onset=p.onset.tolist(), cont=p.continuation.tolist())
    onset_log, pooled_log = log8_table("ONSET"), log8_table("POOLED")
    ons = p[~p.continuation]
    for r in CHECK_R:
        t = 1 / (1 + r)
        f_on = ons.p_model > t
        got_on = (int(f_on.sum()), int((f_on & ons.onset).sum()))
        assert got_on == onset_log[r][:2], f"onset r={r}: {got_on} vs log {onset_log[r][:2]}"
        f_all = p.p_model > t
        got_all = (int(f_all.sum()), int((f_all & (p.y == 1)).sum()),
                   int((f_all & (p.y == 0)).sum()))
        assert got_all == (pooled_log[r][0], pooled_log[r][1], pooled_log[r][3]), f"pooled r={r}"
    log_check = {str(r): dict(onset_flagged=onset_log[r][0], onsets_caught=onset_log[r][1],
                              pooled_flagged=pooled_log[r][0], pooled_false_alarms=pooled_log[r][3])
                 for r in CHECK_R}

    # ---- C. 2026 replay (holdout + October extension) ----------------------
    o = pd.read_parquet(DATA / "october_predictions_h2.parquet")
    o["target"] = o.index + pd.Timedelta(days=2)
    rep = o[(o.target >= "2026-09-01")]
    sep_issue = o[(o.index >= "2026-09-01") & (o.index <= "2026-09-28")]
    assert len(sep_issue) == V["sep_days"]
    assert int((sep_issue.p_model >= 1 / 21).sum()) == V["sep_flagged_r20"]
    replay = dict(
        issue=rep.index.strftime("%Y-%m-%d").tolist(),
        target=rep.target.dt.strftime("%Y-%m-%d").tolist(),
        p_model=rep.p_model.round(6).tolist(), p_strong=rep.p_strong.round(6).tolist(),
        p_clim=rep.p_clim.round(6).tolist(), y=rep.y.astype(int).tolist(),
        sealed=(rep.index <= "2026-09-28").tolist(),
    )

    keys = ["episodes", "exceed_days", "onsets_total", "ozone_onsets", "pooled_days",
            "onset_subset_days", "auc_sep_model", "auc_sep_clim", "auc_sep_strong",
            "auc_holdout_model", "auc_holdout_clim", "sep_days", "sep_flagged_r20",
            "record_days", "record_days_ext", "holdout_events"]
    out = dict(daily=daily, preds=preds, log_check=log_check, replay=replay,
               V={k: V[k] for k in keys}, statements=N["statements"],
               sources={k: N["numbers"][k]["source"] for k in keys if N["numbers"][k]["source"]})
    (DATA / "dashboard_data.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote data/dashboard_data.json: {len(daily['date'])} days, {len(preds['p'])} predictions, "
          f"{len(replay['target'])} replay days; r = {CHECK_R} match 08_step8.txt; "
          f"Sep 2026 {V['sep_flagged_r20']}/{V['sep_days']} confirmed")


if __name__ == "__main__":
    main()
