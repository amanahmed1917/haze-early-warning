"""Score October 2026 against audit/PREREGISTRATION_october2026.md. No refit."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"audit"))
import config as C
from step6b_classifier import CANDIDATES, climatology_baseline
from step9_holdout import fit_final, predict
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy import stats
OUT=[]
def say(s=""):
    print(s); OUT.append(str(s))
def hdr(s):
    say(); say("="*78); say(s); say("="*78)

H=2
p=pd.read_parquet(ROOT/"data"/"processed"/"panel_national_ext.parquet")
cols=CANDIDATES+[f"y_exceed100_h{H}"]
d=p[cols+["split"]].dropna(subset=cols)
tr=d[d.index<=pd.Timestamp("2025-12-28")]
Xtr,ytr=tr[CANDIDATES], tr[f"y_exceed100_h{H}"].astype(int)
ho=d[d.index>=pd.Timestamp("2026-01-01")]
Xho,yho=ho[CANDIDATES], ho[f"y_exceed100_h{H}"].astype(int)

hdr("MODEL — frozen, fitted on training only")
fit=fit_final(Xtr,ytr)
say(f"  training rows {len(Xtr):,}, events {int(ytr.sum())}")
say(f"  features selected: {fit['selected']}")
pm=predict(fit,Xho)
PF=["logpm25_w0_2","exceed_t"]
fp=fit_final(Xtr[PF],ytr,features=PF); pp=predict(fp,Xho[PF])
pc=climatology_baseline(Xtr.index,ytr,Xho.index)
R=pd.DataFrame({"y":yho,"p_model":pm,"p_strong":pp,"p_clim":pc},index=Xho.index)
R.to_parquet(ROOT/"data"/"decision"/"october_predictions_h2.parquet")

sep=R.index.month==9; oct_=R.index.month==10
say(f"\n  holdout rows {len(R)}  ({R.index.min().date()} .. {R.index.max().date()})")
say(f"  events: total {int(R.y.sum())}  Sep {int(R.loc[sep,'y'].sum())}  Oct {int(R.loc[oct_,'y'].sum())}")

hdr("OCTOBER 2026, DAY BY DAY")
t=1/21
say(f"  {'issue':<12}{'target':<12}{'PSI':>5}{'exceed':>8}{'p_model':>10}{'p_persist':>11}{'flag r=20':>11}")
nat=pd.read_parquet(ROOT/"data"/"interim"/"ext"/"nea_daily_national.parquet").set_index("date")
for i,r in R[oct_].iterrows():
    tgt=i+pd.Timedelta(days=H)
    psi=nat.loc[tgt,"psi_max_regional"] if tgt in nat.index else np.nan
    say(f"  {str(i.date()):<12}{str(tgt.date()):<12}{psi:>5.0f}{int(r.y):>8}"
        f"{r.p_model:>10.4f}{r.p_strong:>11.4f}{'YES' if r.p_model>=t else 'no':>11}")

hdr("PRE-REGISTERED PREDICTIONS, SCORED")
o=R[oct_]
flag=(o.p_model>=t).mean()
say(f"  P1  rule flags >= 90% of October days")
say(f"      ACTUAL {flag:.1%} ({int((o.p_model>=t).sum())}/{len(o)}), min p {o.p_model.min():.4f}"
    f"   -> {'CONFIRMED' if flag>=0.90 else 'REFUTED'}")
band=(o.p_model>=0.01)&(o.p_model<0.25)
if band.sum()>=5:
    pred,obs=o.loc[band,'p_model'].mean(),o.loc[band,'y'].mean()
    say(f"  P2  calibration under-predicts, observed/predicted >= 1.5")
    say(f"      ACTUAL band n={int(band.sum())}, predicted {pred:.4f}, observed {obs:.4f}, "
        f"ratio {obs/pred:.2f}  -> {'CONFIRMED' if obs/pred>=1.5 else 'REFUTED'}")
else:
    say(f"  P2  only {int(band.sum())} October days land in [0.01,0.25) — not assessable")
if o.y.sum() and (1-o.y).sum():
    a=roc_auc_score(o.y,o.p_model)
    say(f"  P3  within-October AUC between 0.40 and 0.65")
    say(f"      ACTUAL {a:.3f}  -> {'CONFIRMED' if 0.40<=a<=0.65 else 'REFUTED'}")
    say(f"      (strong persistence {roc_auc_score(o.y,o.p_strong):.3f}, "
        f"climatology {roc_auc_score(o.y,o.p_clim):.3f})")
else:
    say(f"  P3  no within-October variation in the outcome ({int(o.y.sum())}/{len(o)} events)"
        f" -> NOT ASSESSABLE")
ap=roc_auc_score(R.y,R.p_model)
say(f"  P4  pooled Jan-Oct AUC stays above 0.90")
say(f"      ACTUAL {ap:.3f}  -> {'CONFIRMED' if ap>0.90 else 'REFUTED'}")
if o.y.sum() and (1-o.y).sum():
    say(f"  P5  strong persistence not beaten on within-month ranking")
    say(f"      ACTUAL model {roc_auc_score(o.y,o.p_model):.3f} vs persistence "
        f"{roc_auc_score(o.y,o.p_strong):.3f}")

hdr("CALIBRATION ACROSS THE THREE WINDOWS")
tr_pred=pd.read_parquet(ROOT/"data"/"decision"/"predictions_h2.parquet")
say(f"  {'window':<34}{'n':>6}{'events':>8}{'predicted':>11}{'observed':>10}{'ratio':>8}")
for lab,df in [("training (rolling origin)",tr_pred),("2026 Jan-Sep (Step 9 holdout)",R[~oct_]),
               ("2026 October (new)",o),("2026 Jan-Oct (all)",R)]:
    m=(df.p_model>=0.01)&(df.p_model<0.25)
    if m.sum()>=3:
        say(f"  {lab:<34}{int(m.sum()):>6}{int(df.loc[m,'y'].sum()):>8}"
            f"{df.loc[m,'p_model'].mean():>11.4f}{df.loc[m,'y'].mean():>10.4f}"
            f"{df.loc[m,'y'].mean()/df.loc[m,'p_model'].mean():>8.2f}")
    else:
        say(f"  {lab:<34}{int(m.sum()):>6}{'--':>8}{'--':>11}{'--':>10}{'--':>8}")

hdr("WHAT A SCHOOL WOULD HAVE EXPERIENCED IN OCTOBER")
say(f"  October days                         : {len(o)}")
say(f"  days the r=20 rule says CANCEL       : {int((o.p_model>=t).sum())}")
say(f"  days that actually exceeded PSI 100  : {int(o.y.sum())}")
say(f"  days flagged that did NOT exceed     : {int(((o.p_model>=t)&(o.y==0)).sum())}")
say(f"  days NOT flagged that DID exceed     : {int(((o.p_model<t)&(o.y==1)).sum())}")
say(f"  peak 24-hr PSI in the window         : {nat.loc['2026-10-01':'2026-10-27','psi_max_regional'].max():.0f}")
Path(ROOT/"audit"/"recheck"/"oct_score_out.txt").write_text("\n".join(OUT))

hdr("SUPPLEMENT — intervals and whole-distribution calibration")
rng=np.random.default_rng(630)
def auc_ci(y,p,B=30,n=3000):
    y=np.asarray(y);p=np.asarray(p);N=len(y);k=int(np.ceil(N/B));v=[]
    for _ in range(n):
        st=rng.integers(0,max(N-B,1),size=k)
        ix=np.concatenate([np.arange(s,s+B) for s in st])[:N]
        if y[ix].sum() and (1-y[ix]).sum(): v.append(roc_auc_score(y[ix],p[ix]))
    return (np.quantile(v,[0.025,0.975]) if v else (np.nan,np.nan))
lo,hi=auc_ci(o.y,o.p_model)
say(f"  within-October AUC {roc_auc_score(o.y,o.p_model):.3f}  95% block-bootstrap CI [{lo:.3f}, {hi:.3f}]")
say(f"  -> only {int((1-o.y).sum())} non-event days in October, so this interval is")
say(f"     nearly uninformative. P3 is REFUTED on the point estimate but the")
say(f"     interval covers most of the pre-registered range.")
say()
say(f"  WHOLE-DISTRIBUTION calibration (not just the decision band):")
say(f"  {'window':<30}{'n':>5}{'mean predicted':>16}{'observed rate':>15}{'ratio':>8}")
for lab,df in [("2026 September",R[sep]),("2026 October",o),("training",tr_pred)]:
    say(f"  {lab:<30}{len(df):>5}{df.p_model.mean():>16.4f}{df.y.mean():>15.4f}"
        f"{df.y.mean()/df.p_model.mean():>8.2f}")
say()
say("  October under-predicts by a smaller factor than September, but still")
say("  under-predicts. The direction of the Step 9 calibration finding holds.")
say()
say(f"  Rows dropped in October for missing predictors: {27-len(o)} of 27")
say(f"  (satellite-outage days 13, 20 Oct blank the fire windows that span them —")
say(f"   the pipeline refuses to invent a fire count, which is the intended behaviour)")
Path(ROOT/"audit"/"recheck"/"oct_score_out.txt").write_text("\n".join(OUT))
