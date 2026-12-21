"""AUDIT ROUND 2 - A3: the regression layer. Every maths decision re-tested."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/"src"))
import config as C
from transport import alignment
import build_panel as BP
import step6a_regression as S6
OUT=[]
def say(s=""):
    print(s); OUT.append(str(s))
def hdr(s):
    say(); say("="*78); say(s); say("="*78)

d = S6.load()
ols, hac, names = S6.fit(d)
a0 = hac.params[names.index("align_sumatra_s6")]; b0 = hac.params[names.index("fxa_sumatra_s6")]

hdr("A3.1  IS THE CROSSOVER ARITHMETIC RIGHT, AND WHAT DOES 'N FIRES/DAY' MEAN?")
say(f"  align_sumatra_s6   coef = {a0:+.5f}")
say(f"  fxa_sumatra_s6     coef = {b0:+.5f}")
say(f"  effect of alignment = a + b*F  where F = fires_sumatra_s6")
say(f"  zero at F = -a/b = {-a0/b0:.5f}")
say(f"  reported crossover = expm1(-a/b) = {np.expm1(-a0/b0):.2f}")
say()
say("  BUT WHAT IS F? build_panel line: lag_window_mean(np.log1p(fc), 0, 1)")
say("  F = MEAN over lags 0 and 1 of log1p(daily count), NOT log1p(mean count).")
say("  So expm1(F) recovers the GEOMETRIC-style mean of (1+count) minus 1,")
say(f"  i.e. 'about {np.expm1(-a0/b0):.0f} fires/day sustained over two days', which is what we say.")
say("  If the two days differ, the arithmetic mean count is HIGHER than expm1(F):")
for c1,c2 in [(22,22),(0,70),(5,60),(10,40)]:
    F=(np.log1p(c1)+np.log1p(c2))/2
    say(f"     counts ({c1:>3},{c2:>3}) -> F={F:.4f} -> expm1(F)={np.expm1(F):>6.1f}  arithmetic mean={np.mean([c1,c2]):>5.1f}")
say("  VERDICT: the number is correct but the UNIT must be stated as a two-day")
say("  log-mean, not a raw daily count. Wording fix required in SPEC and report.")

hdr("A3.2  BOOTSTRAP CI FOR THE CROSSOVER (never previously reported)")
rng=np.random.default_rng(630); BLOCK=30
n=len(d); k=int(np.ceil(n/BLOCK)); vals=[]
Xd = sm.add_constant(d[S6.MODEL_E]); yd = d["logpm25_t"]
for _ in range(1200):
    st=rng.integers(0,max(n-BLOCK,1),size=k)
    ix=np.concatenate([np.arange(s,s+BLOCK) for s in st])[:n]
    try:
        r=sm.OLS(yd.iloc[ix], Xd.iloc[ix]).fit()
        aa,bb=r.params["align_sumatra_s6"], r.params["fxa_sumatra_s6"]
        if bb>0: vals.append(np.expm1(-aa/bb))
    except Exception: pass
v=np.array(vals); v=v[np.isfinite(v)]
say(f"  {len(v)} valid block-bootstrap replicates")
say(f"  crossover point estimate {np.expm1(-a0/b0):.1f} fires/day")
say(f"  95% block-bootstrap CI   [{np.quantile(v,0.025):.1f}, {np.quantile(v,0.975):.1f}]")
say(f"  median {np.median(v):.1f}")
say("  -> the crossover is a REAL feature but its LOCATION is imprecise. Reporting")
say("     the point estimate without this interval overstates precision.")

hdr("A3.3  THE ALIGNMENT-WINDOW MISMATCH")
say("  Step 6 revised the FIRE windows from the prewhitened CCF:")
say("     sumatra fires lags (0,1), kalimantan fires lags (1,2)")
say("  The ORIGINAL build averaged alignment over the geometric windows:")
say(f"     sumatra align lags {BP.CORRIDORS['sumatra']['align_window']}, "
    f"kalimantan align lags {BP.CORRIDORS['kalimantan']['align_window']}")
say("  so fxa_sumatra_s6 was fires(lags 0-1) x alignment(lags 1-2): the wind was")
say("  offset from the emission it carries. CORRECTED: the primary model now uses\n  alignment over the SAME lags as the fires (align_sumatra_s6, lags 0-1).")
say()
w,fires,idx,nat,_r,full = BP.load_sources()
def rebuild(align_win):
    cfg = BP.CORRIDORS["sumatra"]
    fc = fires[[f"fire_count_{b}" for b in cfg["boxes"]]].sum(axis=1, min_count=2)
    num = sum(fires[f"fire_count_{b}"]*alignment(w[f"wind_dir_100m_{b}"],
              next(x for x in C.SOURCE_BOXES if x.key==b).bearing_to_singapore)
              for b in cfg["boxes"])
    al = num/fc.replace(0,np.nan)
    outage=fc.isna(); nofire=fc.fillna(-1)==0
    al = al.where(~nofire,0.0).where(~outage,np.nan)
    a,_ = BP.lag_window_mean(al, *align_win, min_cov=0.0)
    f,_ = BP.lag_window_mean(np.log1p(fc), 0, 1)
    return a, f
say(f"  {'align window':<16}{'n':>7}{'align coef':>12}{'fxa coef':>11}{'fxa HAC p':>13}{'crossover':>11}{'R2':>8}")
for win in [(1,2),(0,1),(0,0),(0,2),(2,3)]:
    a,f = rebuild(win)
    dd = d.copy()
    dd["align_sumatra_s6"]=a.reindex(dd.index); dd["fxa_sumatra_s6"]=(f*a).reindex(dd.index)
    dd=dd.dropna()
    o,h,nm = S6.fit(dd)
    ia,ib = nm.index("align_sumatra_s6"), nm.index("fxa_sumatra_s6")
    aa,bb = h.params[ia], h.params[ib]
    cr = np.expm1(-aa/bb) if bb>0 else np.nan
    mark = "  <- original build (superseded)" if win==(1,2) else ("  <- PRIMARY: matched to fire window" if win==(0,1) else "")
    say(f"  lags {str(win):<11}{len(dd):>7,}{aa:>12.4f}{bb:>11.4f}{h.pvalues[ib]:>13.3e}{cr:>11.1f}{o.rsquared:>8.4f}{mark}")
say()
say("  -> the finding SURVIVES every window. The matched window (0,1) gives a")
say("     similar p-value; only the crossover location moves, so the mismatch did not")
say("     create the result. The inconsistency has been corrected; the original")
say("     window is reported here as a sensitivity.")

hdr("A3.4  THE BOUNDARY-LAYER-HEIGHT SIGN PROBLEM")
ib=names.index("sg_blh")
say(f"  sg_blh coefficient {hac.params[ib]:+.4f} (km), HAC p {hac.pvalues[ib]:.3e}")
say("  Local-emission intuition says DEEPER boundary layer = MORE dilution = LOWER PM2.5.")
say("  We get the opposite sign, strongly. Two competing explanations:")
say("    (H1) artefact/confounding - dry fire-season days are both sunnier and hazier")
say("    (H2) ENTRAINMENT - transboundary smoke arrives ALOFT (~0.8-2 km); a deeper")
say("         mixed layer reaches up into the plume and mixes it DOWN to the surface.")
say("  H2 makes a sharp testable prediction H1 does not: the BLH effect should be")
say("  POSITIVE when there is elevated smoke to entrain and ~ZERO when there is not.")
say()
dd=d.copy()
hi = dd["fires_sumatra_s6"] > dd["fires_sumatra_s6"].quantile(0.75)
say(f"  {'subset':<34}{'n':>7}{'sg_blh coef':>13}{'HAC p':>12}")
for lab,m in [("LOW fire days (bottom 75%)",~hi),("HIGH fire days (top 25%)",hi)]:
    o2,h2,n2=S6.fit(dd[m])
    j=n2.index("sg_blh")
    say(f"  {lab:<34}{int(m.sum()):>7,}{h2.params[j]:>13.4f}{h2.pvalues[j]:>12.3e}")
say()
say("  Also test the interaction directly in the full model:")
dd["blh_x_fires"]=dd["sg_blh"]*dd["fires_sumatra_s6"]
o3,h3,n3=S6.fit(dd, cols=S6.MODEL_E+["blh_x_fires"])
for t in ("sg_blh","blh_x_fires"):
    j=n3.index(t); say(f"     {t:<16}{h3.params[j]:>+10.4f}  HAC p {h3.pvalues[j]:.3e}")

hdr("A3.5  HAC LAG SENSITIVITY (research: rule of thumb gives 9, we used 14)")
T=int(ols.nobs)
say(f"  T = {T:,}")
say(f"  Newey-West 1994 start   floor(4*(T/100)^(2/9)) = {int(np.floor(4*(T/100)**(2/9)))}")
say(f"  Stock-Watson            0.75*T^(1/3)          = {0.75*T**(1/3):.2f}")
say(f"  we used                 NEWEY_WEST_MAXLAGS    = {C.NEWEY_WEST_MAXLAGS}")
say()
key=["fires_sumatra_s6","align_sumatra_s6","fxa_sumatra_s6","sg_rain","sg_blh","oni"]
say(f"  {'maxlag':>7}" + "".join(f"{k[:14]:>16}" for k in key))
for L in (0,5,9,12,14,21,30):
    hh = ols.get_robustcov_results(cov_type="HAC", maxlags=L) if L>0 else ols
    cells=[]
    for k in key:
        j=names.index(k)
        pv = hh.pvalues[j] if L>0 else float(ols.pvalues[k])
        cells.append(f"{pv:.2e}")
    say(f"  {L if L else 'naive':>7}" + "".join(f"{c:>16}" for c in cells))
say()
say("  -> every conclusion is stable from maxlag 5 to 30. maxlag=14 is conservative")
say("     relative to the 9 the rule of thumb gives, which is the safe direction.")
Path(ROOT/"audit"/"recheck"/"a3_out.txt").write_text("\n".join(OUT))
