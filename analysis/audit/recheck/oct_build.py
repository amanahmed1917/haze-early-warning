"""October 2026 extension — build rows through the SAME code path, then score.

Pre-registered in audit/PREREGISTRATION_october2026.md. Nothing is refitted:
the model, the standardiser and the baselines all come from the training split
(2014-04-01 .. 2025-12-28), exactly as in Step 9.
"""
from __future__ import annotations
import sys, json, warnings, shutil
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
import config as C
from transport import daily_vector_mean, alignment
import fetch_weather as FW
import fetch_fires_2026 as FF

SRC = ROOT / "data" / "interim" / "oct_ext"
EXT = ROOT / "data" / "interim" / "ext"; EXT.mkdir(parents=True, exist_ok=True)
I = ROOT / "data" / "interim"
NEW_END = "2026-10-27"

print("=" * 78); print("OCTOBER 2026 EXTENSION — BUILD"); print("=" * 78)

# ---------------------------------------------------------------- 1. NEA
psi = pd.read_parquet(SRC / "psi_hourly.parquet")
pm = pd.read_parquet(SRC / "pm25_hourly.parquet")
full = (psi.groupby(["date", "region"]).size().rename("n").reset_index())
ok = full[full.n == 24][["date", "region"]]
psi = psi.merge(ok, on=["date", "region"]); pm = pm.merge(ok, on=["date", "region"])
pm_d = (pm.groupby(["date", "region"])["value"]
          .agg(pm25_daily_mean="mean", pm25_daily_max="max",
               pm25_daily_min="min").reset_index())
psi_d = (psi.groupby(["date", "region"])["value"]
           .agg(psi_daily_max="max", psi_daily_mean="mean").reset_index())
eod = (psi[psi.hour_ending == 24][["date", "region", "value"]]
       .rename(columns={"value": "psi_at_hour24"}))
regd = pm_d.merge(psi_d, on=["date", "region"]).merge(eod, on=["date", "region"])
g = regd.groupby("date")
natd = pd.DataFrame({
    "psi_max_regional": g["psi_daily_max"].max(),
    "psi_mean_regional": g["psi_daily_max"].mean(),
    "psi_eod_max_regional": g["psi_at_hour24"].max(),
    "pm25_mean_regional": g["pm25_daily_mean"].mean(),
    "pm25_max_regional": g["pm25_daily_mean"].max(),
    "pm25_peak_hourly": g["pm25_daily_max"].max()})
natd["exceed_psi100"] = natd.psi_max_regional > C.PSI_THRESHOLD_PRIMARY
natd["exceed_psi200"] = natd.psi_max_regional > C.PSI_THRESHOLD_SECONDARY
natd["worst_region"] = (regd.loc[regd.groupby("date")["psi_daily_max"].idxmax(),
                                 ["date", "region"]].set_index("date")["region"])
natd = natd.reset_index()

# SEAM VALIDATION: the overlap days must reproduce the frozen record exactly.
old_nat = pd.read_parquet(I / "nea_daily_national.parquet")
ov = natd.merge(old_nat, on="date", suffixes=("_new", "_old"))
print(f"\n  SEAM CHECK — {len(ov)} overlapping days with the frozen record")
for col in ["psi_max_regional", "pm25_mean_regional"]:
    dif = (ov[f"{col}_new"] - ov[f"{col}_old"]).abs()
    print(f"    {col:<22} max abs diff {dif.max():.4f}  "
          f"exact on {(dif < 1e-6).mean():.1%} of days")
natd = natd[natd.date > old_nat.date.max()]
print(f"  new NEA days: {len(natd)}  "
      f"{natd.date.min().date()} .. {natd.date.max().date()}")
nat_ext = pd.concat([old_nat, natd], ignore_index=True)
nat_ext.to_parquet(EXT / "nea_daily_national.parquet")

old_reg = pd.read_parquet(I / "nea_daily_region.parquet")
regd2 = regd[regd.date > old_reg.date.max()]
pd.concat([old_reg, regd2], ignore_index=True).to_parquet(
    EXT / "nea_daily_region.parquet")

# ---------------------------------------------------------------- 2. WEATHER
raw = pd.read_pickle(SRC / "weather_raw.pkl")
rows = []
for point, df in raw.items():
    d = df.rename(columns={"time": "time_utc"}).copy()
    d["point"] = point
    rows.append(d)
H = pd.concat(rows, ignore_index=True)
# Reuse the EXACT daily aggregation the frozen record was built with, rather
# than reimplementing it — a reimplementation is a second chance to disagree.
W = pd.concat([FW.daily_for_point(H, p) for p in sorted(H.point.unique())],
              axis=1)
old_w = pd.read_parquet(I / "weather_daily.parquet")
common = [c for c in old_w.columns if c in W.columns]
print(f"\n  weather: {len(W)} days built, {len(common)}/{len(old_w.columns)} "
      f"columns reproduced")
# The first and last SGT days of any UTC fetch window are PARTIAL (SGT = UTC+8),
# so their daily aggregates are built from fewer than 24 hours. They are
# excluded from both the seam check and the output.
W = W.loc["2026-09-21":"2026-10-27"]
ovw = W.index.intersection(old_w.index)
dif = (W.loc[ovw, common] - old_w.loc[ovw, common]).abs().max().max()
print(f"    SEAM CHECK max abs diff on {len(ovw)} COMPLETE overlap days: "
      f"{dif:.5f}  (partial boundary days dropped)")
assert dif < 1e-6, "weather seam does not reproduce the frozen record"
W_new = W.loc[W.index > old_w.index.max(), common]
w_ext = pd.concat([old_w, W_new.reindex(columns=old_w.columns)])
w_ext = w_ext[~w_ext.index.duplicated()].sort_index()
w_ext.to_parquet(EXT / "weather_daily.parquet")
print(f"    weather extended to {w_ext.index.max().date()}")

# ---------------------------------------------------------------- 3. FIRES
print("\n  rebuilding the static non-vegetation mask (same procedure as 2026)")
hist = []
for y in range(2013, 2026):
    p = ROOT / "data" / "raw" / "firms" / f"viirs-snpp_{y}_Indonesia.csv"
    dd = pd.read_csv(p, usecols=["latitude", "longitude", "type", "confidence"])
    dd = dd[dd.confidence.isin(C.FIRE_CONFIDENCE_KEEP)]
    hist.append(dd[FF.in_source_boxes(dd)])
hist = pd.concat(hist, ignore_index=True)
sp26 = pd.read_parquet(ROOT / "data" / "raw" / "firms" / "api_snpp_sp_2026H1.parquet")
sp26_box = sp26[FF.in_source_boxes(sp26) & sp26.confidence.isin(C.FIRE_CONFIDENCE_KEEP)]
deg, mask, prec, rec, bias = FF.validate_mask(hist, sp26_box)
meta = json.loads((I / "fires_2026_mask_meta.json").read_text())
print(f"    deg {deg} (was {meta['mask_cell_deg']}), cells {len(mask)} "
      f"(was {int(meta['mask_cells'])}), precision {prec:.4f} "
      f"(was {meta['mask_precision']:.4f})")

fr = pd.read_parquet(SRC / "fires_raw.parquet")
fr = fr[fr.confidence.isin(C.FIRE_CONFIDENCE_KEEP)]
fr = FF.to_sgt(fr)
keep = fr[~FF.apply_static_mask(fr, mask, deg)].copy()
keep["type"] = FF.FIRE_TYPE_VEGETATION
keep = FF.assign_box(keep)
daily = FF.aggregate(keep)
wide = FF.to_wide(daily, "2026-09-20", NEW_END)
passes = FF.pass_composition(keep)
quality = FF.classify_observation(passes, wide.index)
wide = FF.blank_unobserved(wide, quality)
wide["fire_product"] = "NRT"; wide["type_filter"] = "static_mask"
old_f = pd.read_parquet(I / "fires_daily_2026.parquet")
ovf = wide.index.intersection(old_f.index)
cc = [c for c in old_f.columns if c in wide.columns
      and pd.api.types.is_numeric_dtype(old_f[c])
      and not pd.api.types.is_bool_dtype(old_f[c])]
dif = (wide.loc[ovf, cc] - old_f.loc[ovf, cc]).abs().max().max()
print(f"    SEAM CHECK fires, {len(ovf)} overlap days, max abs diff {dif:.2f}")
f_new = wide.loc[wide.index > old_f.index.max()]
f_ext = pd.concat([old_f, f_new.reindex(columns=old_f.columns)])
f_ext = f_ext[~f_ext.index.duplicated()].sort_index()
f_ext.to_parquet(EXT / "fires_daily_2026.parquet")
shutil.copy(I / "fires_daily_2013_2025.parquet", EXT / "fires_daily_2013_2025.parquet")
print(f"    fires extended to {f_ext.index.max().date()}; "
      f"October observed days: {int(f_ext.loc['2026-10-01':,'fire_observed'].sum())}/27")

# ---------------------------------------------------------------- 4. INDICES
idx = pd.read_parquet(I / "indices_daily.parquet")
days = pd.date_range(C.FETCH_START, NEW_END, freq="D", name="date")
idx = idx.reindex(days).ffill()
idx.to_parquet(EXT / "indices_daily.parquet")

# ---------------------------------------------------------------- 5. PANEL
import build_panel as BP
BP.INTERIM = EXT
C.ANALYSIS_END = NEW_END
C.EXPECTED_NATIONAL_DAYS = len(pd.date_range(C.ANALYSIS_START, NEW_END, freq="D"))
panel = BP.build_national()
print(f"\n  extended panel {panel.shape}, "
      f"{panel.index.min().date()} .. {panel.index.max().date()}")
oct_rows = panel.loc["2026-10-01":]
print(f"  October rows: {len(oct_rows)}")
panel.to_parquet(ROOT / "data" / "processed" / "panel_national_ext.parquet")
print("\nBUILD COMPLETE")
