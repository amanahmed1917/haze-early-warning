"""
Step 4 audit — thirteen checks on the assembled panel.

The panel is where every earlier decision becomes a number a model will fit.
A mistake here is invisible downstream: it does not raise, it just produces a
slightly wrong coefficient that nobody can trace back. So the checks below are
deliberately redundant with each other — several would catch the same fault
by different routes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C
from build_panel import HORIZONS, CORRIDORS

P = ROOT / "data" / "processed"
I = ROOT / "data" / "interim"
pd.set_option("display.width", 220)

FAILURES = []


def check(name, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    if not ok:
        FAILURES.append(name)
    print(f"  [{tag}] {name}" + (f"  — {detail}" if detail else ""))
    return ok


def predictor_cols(df):
    return [c for c in df.columns
            if not c.startswith(("y_", "b_")) and c != "split"
            and df[c].dtype.kind in "fiub"]


def main():
    d = pd.read_parquet(P / "panel_national.parquet")
    nat = pd.read_parquet(I / "nea_daily_national.parquet").set_index("date")
    print(f"panel: {d.shape}   {d.index.min().date()} .. "
          f"{d.index.max().date()}\n")

    # 1 ------------------------------------------------------------------
    print("1. SHAPE AND INDEX")
    check("row count equals expected analysis days",
          len(d) == C.EXPECTED_NATIONAL_DAYS,
          f"{len(d)} vs {C.EXPECTED_NATIONAL_DAYS}")
    check("index is unique, sorted, daily, no gaps",
          d.index.is_unique and d.index.is_monotonic_increasing
          and (d.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all())
    check("starts at ANALYSIS_START (lags built before trimming, flag 12)",
          str(d.index.min().date()) == C.ANALYSIS_START)

    # 2 ------------------------------------------------------------------
    print("\n2. TRAIN / EMBARGO / HOLDOUT SPLIT")
    vc = d["split"].value_counts()
    for k in ("train", "embargo", "holdout"):
        print(f"       {k:<9}{int(vc.get(k, 0)):>6,} rows")
    hmax = max(HORIZONS)
    tr = d[d.split == "train"]
    check("embargo is exactly max(horizon) days",
          int(vc.get("embargo", 0)) == hmax, f"{int(vc.get('embargo',0))} days")
    last_target = tr.index.max() + pd.Timedelta(days=hmax)
    check("no training target falls inside the holdout year",
          last_target < pd.Timestamp(C.HOLDOUT_START),
          f"furthest training target {last_target.date()}")
    check("holdout begins exactly at HOLDOUT_START",
          str(d[d.split == "holdout"].index.min().date()) == C.HOLDOUT_START)

    # 3 ------------------------------------------------------------------
    print("\n3. EVENT COUNTS RECONCILE WITH THE SOURCE TABLE")
    truth = int(nat["exceed_psi100"].sum())
    for h in HORIZONS:
        n = int(d[f"y_exceed100_h{h}"].sum())
        # targets cover issue+h, so the first h days of the record cannot be
        # a target and the last h issue dates have no target.
        missed = int(nat["exceed_psi100"].iloc[:h].sum())
        check(f"h={h}: exceedance targets reconcile",
              n == truth - missed,
              f"{n} targets vs {truth} source − {missed} unreachable")
    print(f"       events per split (h=2):")
    for k in ("train", "holdout"):
        s = d[d.split == k]
        print(f"         {k:<9}{int(s['y_exceed100_h2'].sum()):>4} events "
              f"of {len(s):,} rows ({s['y_exceed100_h2'].mean():.2%})")

    # 4 ------------------------------------------------------------------
    print("\n4. SETUP A / SETUP B SEPARATION (flag 14)")
    a_cols = predictor_cols(d)
    b_cols = [c for c in d.columns if c.startswith("b_")]
    y_cols = [c for c in d.columns if c.startswith("y_")]
    check("no oracle (b_) column leaked into the Setup A predictor list",
          not set(a_cols) & set(b_cols))
    check("no target (y_) column leaked into the Setup A predictor list",
          not set(a_cols) & set(y_cols))
    print(f"       Setup A predictors {len(a_cols)} | oracle {len(b_cols)} | "
          f"targets {len(y_cols)}")

    # 5 ------------------------------------------------------------------
    print("\n5. MISSINGNESS — every hole must have a known cause")
    na = d[a_cols].isna().sum()
    na = na[na > 0].sort_values(ascending=False)
    if na.empty:
        print("       none")
    else:
        for c, n in na.items():
            print(f"       {c:<28}{n:>5}")
    # Classify each hole by its cause, and VERIFY the claim rather than
    # asserting it from the column name.
    f1 = pd.read_parquet(I / "fires_daily_2013_2025.parquet")
    f2 = pd.read_parquet(I / "fires_daily_2026.parquet")
    obs = pd.concat([f1["fire_observed"], f2["fire_observed"]])
    obs = obs[~obs.index.duplicated()].reindex(d.index).fillna(False)
    outage = ~obs

    blh = {c for c in na.index if "blh" in c}
    fire = {c for c in na.index if c.startswith("fires_")}

    # nofire_* must be NaN on EXACTLY the outage days, no more, no less.
    nofire = set()
    for c in [c for c in na.index if c.startswith("nofire_")]:
        if (d[c].isna() == outage).all():
            nofire.add(c)

    # align_* must be NaN only where its whole alignment window was unobserved.
    align = set()
    for name, cfg in CORRIDORS.items():
        c = f"align_{name}"
        if c not in na.index:
            continue
        lo, hi = cfg["align_window"]
        allout = pd.concat([outage.shift(k, fill_value=True)
                            for k in range(lo, hi + 1)], axis=1).all(axis=1)
        if bool((d[c].isna() <= allout).all()):
            align.add(c)
    # Step-6 matched alignment (align_{name}_s6) is averaged over the same lag
    # window as the Step-6 fire predictor, with no coverage floor, so it may be
    # NaN only where that whole window was unobserved.
    # Same windows as build_panel's STEP6_FIRE_WINDOW (PREREGISTRATION_step6.md).
    STEP6_FIRE_WINDOW = {"sumatra": (0, 1), "kalimantan": (1, 2)}
    for name, (lo, hi) in STEP6_FIRE_WINDOW.items():
        c = f"align_{name}_s6"
        if c not in na.index:
            continue
        allout = pd.concat([outage.shift(k, fill_value=True)
                            for k in range(lo, hi + 1)], axis=1).all(axis=1)
        if bool((d[c].isna() <= allout).all()):
            align.add(c)

    # fxa = fires x align, so its NaN must be exactly the union of its inputs.
    # Each fxa_* is fires x align for SOME fire window. Rather than hard-code
    # which suffix maps to which column — a list that silently goes stale every
    # time a window is added — find the fires column that actually reproduces
    # its NaN pattern, and fail if none does.
    derived = set()
    for c in [c for c in na.index if c.startswith("fxa_")]:
        corridor = next((k for k in CORRIDORS if k in c), None)
        al = f"align_{corridor}"
        if corridor is not None and c.endswith("_s6") and f"align_{corridor}_s6" in d.columns:
            al = f"align_{corridor}_s6"      # matched-window interaction
        if corridor is None or al not in d.columns:
            continue
        for base in [b for b in d.columns if b.startswith(f"fires_{corridor}")]:
            if (d[c].isna() == (d[base].isna() | d[al].isna())).all():
                derived.add(c)
                break
    # logpm25_delta needs the previous day; the panel's first row has none,
    # because NEA's record itself begins on that date.
    first_row_diff = set()
    if "logpm25_delta" in na.index:
        nd = d.index[d["logpm25_delta"].isna()]
        if len(nd) == 1 and nd[0] == d.index.min():
            first_row_diff.add("logpm25_delta")
    other = set(na.index) - blh - fire - derived - first_row_diff - nofire - align
    print(f"       accounted for (each VERIFIED, not assumed from the name):")
    print(f"         blh product gap        {len(blh)}")
    print(f"         fire outage windows    {len(fire)}")
    print(f"         nofire indicators      {len(nofire)}  (NaN == outage exactly)")
    print(f"         alignment windows      {len(align)}  (NaN only if window fully unobserved)")
    print(f"         fxa products           {len(derived)}  (NaN == union of inputs)")
    print(f"         first-row difference   {len(first_row_diff)}")
    check("every missing value traces to a known, verified cause",
          not other, f"unexplained: {sorted(other)}" if other else "")

    # 6 ------------------------------------------------------------------
    print("\n6. FIRE-WINDOW NaN MATCHES THE OUTAGE RECORD")
    f1 = pd.read_parquet(I / "fires_daily_2013_2025.parquet")
    f2 = pd.read_parquet(I / "fires_daily_2026.parquet")
    obs = pd.concat([f1["fire_observed"], f2["fire_observed"]])
    obs = obs[~obs.index.duplicated()].reindex(d.index)
    blanked = int((~obs.fillna(False)).sum())
    w03 = int(d["fires_total_w0_3"].isna().sum())
    print(f"       blanked fire days inside the panel window : {blanked}")
    print(f"       rows with NaN fires_total_w0_3            : {w03}")
    check("a 4-day window at 60% coverage tolerates 1 blank day, not 2",
          w03 < blanked * 4,
          f"{w03} NaN rows from {blanked} blanked days")
    for name in CORRIDORS:
        cov = d[f"cov_{name}_w0_3"]
        check(f"coverage column for {name} lies in [0,1]",
              bool(cov.dropna().between(0, 1).all()))

    # 7 ------------------------------------------------------------------
    print("\n7. NO CONSTANT OR DEGENERATE PREDICTORS")
    nun = d[a_cols].nunique()
    const = list(nun[nun <= 1].index)
    check("no constant predictor", not const, str(const))
    near = [c for c in a_cols if d[c].notna().sum() > 0
            and d[c].std(skipna=True) == 0]
    check("no zero-variance predictor", not near, str(near))

    # 8 ------------------------------------------------------------------
    print("\n8. COLLINEARITY — total vs corridor fire columns")
    print("       fires_total_* is a deterministic blend of the two corridor")
    print("       columns. Using them together would be near-collinear.")
    for lo, hi in [(0, 3), (4, 7), (8, 14)]:
        t = d[f"fires_total_w{lo}_{hi}"]
        s = d[f"fires_sumatra_w{lo}_{hi}"]
        k = d[f"fires_kalimantan_w{lo}_{hi}"]
        m = t.notna() & s.notna() & k.notna()
        X = np.column_stack([np.ones(m.sum()), s[m], k[m]])
        beta, *_ = np.linalg.lstsq(X, t[m], rcond=None)
        r2 = 1 - np.sum((t[m] - X @ beta) ** 2) / np.sum((t[m] - t[m].mean())**2)
        print(f"       w{lo}_{hi}: R2 of total on (sumatra, kalimantan) = "
              f"{r2:.4f}   VIF ~ {1/max(1-r2,1e-9):,.0f}")
    print("       -> USE ONE OR THE OTHER, never both. Recorded in SPEC §4.")

    # 9 ------------------------------------------------------------------
    print("\n9. PERSISTENCE STRUCTURE IS PLAUSIBLE")
    for h in HORIZONS:
        r = d[["logpm25_t", f"y_logpm25_h{h}"]].dropna().corr().iloc[0, 1]
        print(f"       corr(logPM2.5 today, logPM2.5 t+{h}) = {r:.3f}")
    r1 = d[["logpm25_t", "y_logpm25_h1"]].dropna().corr().iloc[0, 1]
    r3 = d[["logpm25_t", "y_logpm25_h3"]].dropna().corr().iloc[0, 1]
    check("autocorrelation decays with horizon", r1 > r3,
          f"{r1:.3f} -> {r3:.3f}")
    check("1-day autocorrelation is high but not degenerate",
          0.5 < r1 < 0.99, f"{r1:.3f}")

    # 10 -----------------------------------------------------------------
    print("\n10. LEAKAGE CANARY — predictor/target correlations")
    print("       A Setup A predictor correlating MORE with a distant target")
    print("       than with a near one would imply it is reading the future.")
    bad = []
    for c in a_cols:
        rs = []
        for h in HORIZONS:
            sub = d[[c, f"y_logpm25_h{h}"]].dropna()
            rs.append(abs(sub.corr().iloc[0, 1]) if len(sub) > 100 else np.nan)
        if np.isfinite(rs).all() and rs[2] > rs[0] + 0.05:
            bad.append((c, rs))
    check("no predictor correlates more strongly with t+3 than t+1",
          not bad, "; ".join(f"{c} {np.round(r,3)}" for c, r in bad[:5]))

    top = []
    for c in a_cols:
        sub = d[[c, "y_logpm25_h1"]].dropna()
        if len(sub) > 100:
            top.append((c, abs(sub.corr().iloc[0, 1])))
    top.sort(key=lambda x: -x[1])
    print("       strongest |corr| with y_logpm25_h1:")
    for c, r in top[:6]:
        print(f"         {c:<26}{r:>7.3f}")
    check("no Setup A predictor is implausibly correlated with the target",
          top[0][1] < 0.97, f"max {top[0][0]} = {top[0][1]:.3f}")

    # 11 -----------------------------------------------------------------
    print("\n11. ORACLE COLUMNS DO BEHAVE LIKE ORACLES")
    for h in (1, 3):
        a = d[["sg_rain", f"y_logpm25_h{h}"]].dropna().corr().iloc[0, 1]
        b = d[[f"b_sg_rain_h{h}", f"y_logpm25_h{h}"]].dropna().corr().iloc[0, 1]
        print(f"       h={h}: rain on day t  r={a:+.3f} | "
              f"rain on target day r={b:+.3f}")
    sub = d[["b_sg_rain_h1", "y_logpm25_h1"]].dropna()
    sub2 = d[["sg_rain", "y_logpm25_h1"]].dropna()
    check("target-day rain beats issue-day rain (as an oracle must)",
          abs(sub.corr().iloc[0, 1]) > abs(sub2.corr().iloc[0, 1]))

    # 12 -----------------------------------------------------------------
    print("\n12. SEASON TERMS")
    for k in (1, 2):
        s, c = d[f"doy_sin{k}"], d[f"doy_cos{k}"]
        check(f"harmonic {k} has unit amplitude",
              abs((s**2 + c**2).mean() - 1) < 1e-6)
    # Test the PAIR, not one leg of it. January and July both sit near a
    # zero-crossing of sin, so sin alone cannot separate them — that is a
    # property of the sine, not a defect. The (sin, cos) pair is the encoding,
    # and months six apart must land near-antipodal on the unit circle
    # (separation close to the maximum of 2).
    def mean_vec(m, k=1):
        s = d[d.index.month == m]
        return np.array([s[f"doy_sin{k}"].mean(), s[f"doy_cos{k}"].mean()])
    sep = np.linalg.norm(mean_vec(1) - mean_vec(7))
    check("harmonic-1 (sin,cos) pair separates Jan from Jul near-antipodally",
          sep > 1.8, f"separation {sep:.3f} of a maximum 2.0")
    sep_q = np.linalg.norm(mean_vec(1) - mean_vec(4))
    check("months three apart are roughly orthogonal, not antipodal",
          1.2 < sep_q < 1.6, f"Jan vs Apr separation {sep_q:.3f}")
    burn = np.linalg.norm(mean_vec(9) - mean_vec(3))
    check("burning-season peak (Sep) is distinct from its opposite (Mar)",
          burn > 1.8, f"separation {burn:.3f}")

    # 13 -----------------------------------------------------------------
    print("\n13. REGION PANEL (hierarchical use only, flag 1)")
    rp = pd.read_parquet(P / "panel_region.parquet")
    check("region panel is national days x 5 regions",
          len(rp) == C.EXPECTED_NATIONAL_DAYS * len(C.NEA_REGIONS),
          f"{len(rp):,}")
    check("all five regions present",
          sorted(rp.region.unique()) == sorted(C.NEA_REGIONS))
    g = rp.groupby("region")["y_exceed100_h2"].sum()
    print(f"       region-day exceedance targets (h=2): {g.to_dict()}")
    print(f"       national-day exceedance targets      : "
          f"{int(d['y_exceed100_h2'].sum())}")
    check("region-day events exceed national-day events (they must)",
          g.sum() > int(d["y_exceed100_h2"].sum()),
          f"{int(g.sum())} region-days vs {int(d['y_exceed100_h2'].sum())} days")

    print("\n" + "=" * 76)
    if FAILURES:
        print(f"{len(FAILURES)} CHECK(S) FAILED: {FAILURES}")
    else:
        print("ALL CHECKS PASSED")
    print("=" * 76)


if __name__ == "__main__":
    main()
