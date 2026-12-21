"""AUDIT ROUND 2 - A1: data-layer integrity, re-derived independently."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT/"src"))
import config as C
I = ROOT/"data"/"interim"; P = ROOT/"data"/"processed"
OUT = []
def say(s=""):
    print(s); OUT.append(str(s))
def hdr(s):
    say(); say("="*78); say(s); say("="*78)

hdr("A1.1  ANCHOR RE-CHECK: the 471 ug/m3 claim and the hour convention")
h = pd.read_parquet(I/"nea_hourly.parquet") if (I/"nea_hourly.parquet").exists() else None
say(f"hourly file present: {h is not None}")
if h is not None:
    say(f"  shape {h.shape}; columns {list(h.columns)[:12]}")
    say(f"  index {h.index.min()} .. {h.index.max()}" if isinstance(h.index, pd.DatetimeIndex) else "  (not datetime index)")

hdr("A1.2  NEA daily tables")
nat = pd.read_parquet(I/"nea_daily_national.parquet")
reg = pd.read_parquet(I/"nea_daily_region.parquet")
say(f"national {nat.shape}  cols={list(nat.columns)}")
say(f"region   {reg.shape}  cols={list(reg.columns)}")
nat2 = nat.set_index("date")
say()
say("-- is national PSI the MAX over the five regions? (research flagged this as unverified) --")
piv = reg.pivot_table(index="date", columns="region", values="psi_daily_max")
mx = piv.max(axis=1)
j = pd.concat([nat2["psi_max_regional"].rename("nat"), mx.rename("maxreg")], axis=1).dropna()
say(f"   n={len(j)}  identical on {np.isclose(j.nat, j.maxreg).mean():.4%} of days")
bad = j[~np.isclose(j.nat, j.maxreg)]
say(f"   mismatches: {len(bad)}")
if len(bad): say(bad.head(10).to_string())

say()
say("-- is pm25_mean_regional the MEAN over regions? --")
pivm = reg.pivot_table(index="date", columns="region", values="pm25_daily_mean")
j2 = pd.concat([nat2["pm25_mean_regional"].rename("nat"), pivm.mean(axis=1).rename("meanreg")], axis=1).dropna()
say(f"   n={len(j2)}  identical on {np.isclose(j2.nat, j2.meanreg).mean():.4%} of days")

hdr("A1.3  EXCEEDANCE COUNTS vs FROZEN ANCHORS")
ex = nat2["exceed_psi100"].astype(bool)
say(f"   PSI>100 days total           : {int(ex.sum())}   (anchor 91)")
say(f"   PSI>200 days total           : {int(nat2['exceed_psi200'].astype(bool).sum())}   (anchor 6)")
by = ex.groupby(ex.index.year).sum()
say(f"   by year: {by[by>0].to_dict()}")
say(f"   anchor says 2015:46 2026:15 2019:11 2014:9")

hdr("A1.4  EPISODES — recomputed from scratch")
days = sorted(nat2.index[ex])
eps, cur = [], [days[0]]
for d in days[1:]:
    if (d - cur[-1]).days <= C.EPISODE_GAP_DAYS + 1:
        cur.append(d)
    else:
        eps.append(cur); cur = [d]
eps.append(cur)
say(f"   episodes with gap<= {C.EPISODE_GAP_DAYS}+1 days : {len(eps)}  (anchor 17)")
say()
say(f"   {'#':>3} {'start':>12} {'end':>12} {'days':>5} {'span':>5}")
for i, e in enumerate(eps, 1):
    say(f"   {i:>3} {e[0].date()!s:>12} {e[-1].date()!s:>12} {len(e):>5} {(e[-1]-e[0]).days+1:>5}")

hdr("A1.5  THE RIGHT-CENSORING PROBLEM")
say(f"   ANALYSIS_END = {C.ANALYSIS_END}")
last = eps[-1]
say(f"   last episode: {last[0].date()} .. {last[-1].date()}")
say(f"   does it touch the end of the record?  {last[-1] == nat2.index.max()}")
say(f"   last date in record: {nat2.index.max().date()}")
say(f"   PSI on the final 10 days of record:")
say(nat2['psi_max_regional'].tail(10).to_string())

hdr("A1.6  FIRE DATA: outage days vs DOCUMENTED NASA outages")
f1 = pd.read_parquet(I/"fires_daily_2013_2025.parquet")
f2 = pd.read_parquet(I/"fires_daily_2026.parquet")
say(f"   2013-2025 {f1.shape}; 2026 {f2.shape}")
obs = f1["fire_observed"].fillna(False)
blank = f1.index[~obs]
say(f"   blanked (unobserved) days 2013-2025: {len(blank)}")
runs, cur = [], [blank[0]]
for d in blank[1:]:
    if (d - cur[-1]).days <= 2: cur.append(d)
    else: runs.append(cur); cur=[d]
runs.append(cur)
say(f"   grouped into {len(runs)} runs:")
for r in runs:
    say(f"      {r[0].date()} .. {r[-1].date()}   ({len(r)} days)")
say()
say("   DOCUMENTED S-NPP/VIIRS events from external research:")
for lab, a, b in [("S-NPP safe mode (data unrecoverable)","2022-07-26","2022-08-20"),
                  ("S-NPP safe mode short","2021-08-03","2021-08-04"),
                  ("S-NPP geolocation anomaly","2024-05-25","2024-06-05"),
                  ("S-NPP anomaly Nov 2024","2024-11-01","2024-11-30"),
                  ("S-NPP caution period from","2026-03-09","2026-03-31")]:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    hit = [d for d in blank if a <= d <= b]
    say(f"      {lab:<42} {a.date()}..{b.date()}  our blanks inside: {len(hit)}")
Path(ROOT/"audit"/"recheck"/"a1_out.txt").write_text("\n".join(OUT))
