"""Build the slim public daily table data/haze_daily.csv.

Inputs (copied unchanged from the original project; see data/DATA_DICTIONARY.md):
  data/panel_national_ext.parquet      daily modelling panel, 2014-04-01 to 2026-10-27
  data/fires_daily_2013_2025.parquet   NASA FIRMS daily fire counts per corridor box
  data/fires_daily_2026.parquet        same, 2026 (product seam on 1 Jul, see dictionary)

Output:
  data/haze_daily.csv                  one row per day, only the columns the report
                                       and dashboard use, real column names kept.

Run from the project root:  python make_haze_daily.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

PANEL_COLS = [
    "split",           # train / embargo / holdout, by target date (build_panel.add_split)
    "psi_t",           # max regional 24-hr PSI that day
    "pm25_t",          # mean regional PM2.5 (ug/m3) that day
    "exceed_t",        # 1 if psi_t > 100
    "y_exceed100_h2",  # the model target: 1 if PSI > 100 two days later
    "sg_windspeed",    # Singapore 100 m wind speed
    "sg_rain",         # log(1 + Singapore daily rain in mm)
]
FIRE_COLS = [
    "fire_observed",
    "fire_count_total",
    "fire_count_riau",
    "fire_count_s_sumatra",
    "fire_count_w_kalimantan",
    "fire_count_cs_kalimantan",
]


def main() -> None:
    panel = pd.read_parquet(DATA / "panel_national_ext.parquet")
    fires = pd.concat([
        pd.read_parquet(DATA / "fires_daily_2013_2025.parquet"),
        pd.read_parquet(DATA / "fires_daily_2026.parquet"),
    ])
    assert fires.index.is_unique, "overlapping dates between the two fire files"

    out = panel[PANEL_COLS].join(fires[FIRE_COLS], how="left")
    out.index.name = "date"

    # Every panel day must have a fire row (observed or not).
    assert out["fire_observed"].notna().all(), "panel day with no fire record"
    out["fire_observed"] = out["fire_observed"].astype(bool)

    # Days the satellite did not observe are MISSING, never zero.
    count_cols = [c for c in FIRE_COLS if c.startswith("fire_count")]
    out.loc[~out["fire_observed"], count_cols] = float("nan")
    assert out.loc[~out["fire_observed"], count_cols].isna().all().all()
    assert out.loc[out["fire_observed"], "fire_count_total"].notna().all()

    # Shape checks against the panel it came from.
    assert len(out) == len(panel)
    assert out.index.min() == pd.Timestamp("2014-04-01")
    assert out.index.max() == pd.Timestamp("2026-10-27")

    out.to_csv(DATA / "haze_daily.csv", date_format="%Y-%m-%d",
               float_format="%.6g")
    print(f"wrote data/haze_daily.csv: {len(out)} rows x {out.shape[1] + 1} columns, "
          f"{out.index.min().date()} to {out.index.max().date()}; "
          f"{(~out['fire_observed']).sum()} days with fire counts missing")


if __name__ == "__main__":
    main()
