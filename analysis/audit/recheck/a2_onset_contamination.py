"""AUDIT ROUND 2 - A2: is the onset analysis measuring what we think?"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"audit"))
import config as C
from sklearn.metrics import roc_auc_score
OUT=[]
def say(s=""):
    print(s); OUT.append(str(s))
def hdr(s):
    say(); say("="*78); say(s); say("="*78)

d = pd.read_parquet(ROOT/"data"/"decision"/"predictions_h2.parquet")
nat = pd.read_parquet(ROOT/"data"/"interim"/"nea_daily_national.parquet").set_index("date")
reg = pd.read_parquet(ROOT/"data"/"interim"/"nea_daily_region.parquet")

hdr("A2.1  WHAT ARE THE 8 ONSETS, AND ARE THEY HAZE?")
say(f"  predictions frame: {d.shape}, {d.index.min().date()} .. {d.index.max().date()}")
say(f"  events y=1 : {int(d.y.sum())}   onsets: {int(d.onset.sum())}   continuations: {int(d.continuation.sum())}")
say()
# target day = issue date + 2
pivm = reg.pivot_table(index="date", columns="region", values="pm25_daily_mean")
say(f"  {'issue date':<13}{'target day':<13}{'target PSI':>11}{'max regional PM2.5':>20}"
    f"{'prev day':>10}{'  verdict':<22}{'p_model':>9}{'p_persist':>10}")
onsets = d.index[d.onset]
rows=[]
for i in onsets:
    tgt = i + pd.Timedelta(days=2)
    psi = nat.loc[tgt,'psi_max_regional']
    pm_t = pivm.loc[tgt].max(); pm_p = pivm.loc[tgt - pd.Timedelta(days=1)].max()
    haze = (pm_t >= C.NON_HAZE_PM25_CEILING) or (pm_p >= C.NON_HAZE_PM25_CEILING)
    verdict = "HAZE" if haze else "NOT HAZE (ozone-driven)"
    rows.append(dict(issue=i, target=tgt, psi=psi, pm=pm_t, haze=haze))
    say(f"  {str(i.date()):<13}{str(tgt.date()):<13}{psi:>11.0f}{pm_t:>20.1f}"
        f"{pm_p:>10.1f}  {verdict:<22}{d.loc[i,'p_model']:>9.4f}{d.loc[i,'p_persist']:>10.4f}")
R = pd.DataFrame(rows)
say()
say(f"  ==> {int((~R.haze).sum())} of {len(R)} testable onsets are NOT transboundary haze.")
say(f"      They are PSI exceedances driven by another sub-index (ozone), on days when")
say(f"      no region's PM2.5 reached {C.NON_HAZE_PM25_CEILING} ug/m3.")
say(f"      A fire-and-wind model CANNOT predict these, by construction.")

hdr("A2.2  THE PROTOCOL RULE WAS APPLIED AT THE WRONG UNIT")
ex = nat['exceed_psi100'].astype(bool)
nonhaze_days=[]
for day in nat.index[ex]:
    pm_t = pivm.loc[day].max()
    prev = day - pd.Timedelta(days=1)
    pm_p = pivm.loc[prev].max() if prev in pivm.index else np.nan
    if not ((pm_t >= C.NON_HAZE_PM25_CEILING) or (pm_p >= C.NON_HAZE_PM25_CEILING)):
        nonhaze_days.append(day)
say(f"  non-haze exceedance DAYS      : {len(nonhaze_days)} of {int(ex.sum())} = {len(nonhaze_days)/ex.sum():.1%}")
say(f"  config switch rule fires above: {C.NON_HAZE_SWITCH_RULE:.0%}  -> rule did NOT fire, target kept as PSI")
say(f"  non-haze TESTABLE ONSETS      : {int((~R.haze).sum())} of {len(R)} = {(~R.haze).mean():.1%}")
say(f"  dates: {[str(x.date()) for x in nonhaze_days]}")
say()
say("  The 10% contamination rule was evaluated over DAYS. Episode onset is the")
say("  decision Step 8 actually scores, and at the ONSET level contamination is")
say(f"  {(~R.haze).mean():.0%}, not {len(nonhaze_days)/ex.sum():.0%}. Same data, different unit, opposite conclusion.")

hdr("A2.3  RE-RUN THE ONSET DECISION ANALYSIS WITHOUT THE NON-HAZE ONSETS")
BLOCK=30; RNG=np.random.default_rng(630)
def net_benefit(y,p,t):
    n=len(y); f=p>=t
    return int((f&(y==1)).sum())/n - int((f&(y==0)).sum())/n*(t/(1-t))
def nb_ci(y,p,t,n_boot=2000):
    n=len(y); k=int(np.ceil(n/BLOCK)); v=[]
    for _ in range(n_boot):
        st=RNG.integers(0,max(n-BLOCK,1),size=k)
        ix=np.concatenate([np.arange(s,s+BLOCK) for s in st])[:n]
        v.append(net_benefit(y[ix],p[ix],t))
    return np.quantile(v,[0.025,0.975])

nonhaze_onsets = set(R.loc[~R.haze,'issue'])
for label, drop in [("AS PRE-REGISTERED (all 8 onsets)", set()),
                    ("HAZE ONSETS ONLY (4 onsets)", nonhaze_onsets)]:
    s = d[~d.continuation].copy()
    s["t"] = s.onset.astype(int)
    if drop:
        s = s.drop(index=[x for x in drop if x in s.index])
    y=s.t.to_numpy(); pm=s.p_model.to_numpy(); pp=s.p_persist.to_numpy()
    say(f"\n  --- {label} --- prevalence {y.mean():.4%}, {int(y.sum())} events, n={len(y):,}")
    say(f"  {'r':>5}{'thresh':>9}{'model NB':>12}{'95% CI':>26}{'persist NB':>12}{'sNB(model)':>12}  verdict")
    for r in (5,10,20,50,100):
        t=1/(1+r); nb=net_benefit(y,pm,t); nbp=net_benefit(y,pp,t)
        lo,hi=nb_ci(y,pm,t); snb = nb/y.mean()
        v = "WORSE THAN NOTHING" if hi<0 else ("positive" if lo>0 else "not distinguishable from 0")
        say(f"  {r:>5}{t:>9.4f}{nb:>+12.5f}{f'[{lo:+.5f},{hi:+.5f}]':>26}{nbp:>+12.5f}{snb:>+12.3f}  {v}")
    if y.sum()>1 and (1-y).sum():
        say(f"  AUC model {roc_auc_score(y,pm):.3f}   AUC persistence {roc_auc_score(y,pp):.3f}")

hdr("A2.4  HOW BAD ARE THE 'FALSE ALARMS'? (the PSI 99 vs PSI 101 problem)")
t=1/21
s=d[~d.continuation].copy(); s["t"]=s.onset.astype(int)
flag = s.index[(s.p_model>=t) & (s.t==0)]
psis = np.array([nat.loc[i+pd.Timedelta(days=2),'psi_max_regional'] for i in flag])
say(f"  at r=20 the rule flags {int((s.p_model>=t).sum())} days, of which {len(flag)} are 'false alarms'")
say(f"  actual target-day PSI on those days:")
for lo,hi,lab in [(0,50,'Good (0-50)'),(50,80,'Moderate low (51-80)'),(80,95,'Moderate high (81-95)'),
                  (95,100,'Just below the line (96-100)'),(100,1000,'ABOVE 100 (not actually false)')]:
    m=(psis>lo)&(psis<=hi)
    say(f"     {lab:<32}{int(m.sum()):>5}  ({m.mean():>5.1%})")
say(f"  median PSI on a 'false alarm' day: {np.median(psis):.0f}")
say(f"  share of 'false alarms' with PSI >= 80: {(psis>=80).mean():.1%}")
Path(ROOT/"audit"/"recheck"/"a2_out.txt").write_text("\n".join(OUT))
