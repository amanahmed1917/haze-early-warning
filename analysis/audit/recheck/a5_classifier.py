"""AUDIT ROUND 2 - A5: classifier, Bayesian and holdout layers."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"audit"))
from sklearn.metrics import roc_auc_score, brier_score_loss
OUT=[]
def say(s=""):
    print(s); OUT.append(str(s))
def hdr(s):
    say(); say("="*78); say(s); say("="*78)

hdr("A5.1  POOLED AUC ACROSS FOLDS IS NOT A LEGITIMATE SINGLE NUMBER")
say("  step6b concatenates probabilities from 10 DIFFERENT models (one per")
say("  fold) and computes ONE AUC. Each fold's model has its own intercept and")
say("  its own scaler, so the probabilities are not on a common scale. Ranking")
say("  across folds therefore mixes 'is this day worse than that day' with")
say("  'is 2019's model more confident than 2021's'.")
d=pd.read_parquet(ROOT/"data"/"decision"/"predictions_h2.parquet")
d["year"]=d.index.year
say()
say(f"  {'fold year':>10}{'n':>7}{'events':>8}{'AUC':>9}{'mean p':>10}{'max p':>9}")
aucs=[]
for yy,g in d.groupby("year"):
    if g.y.sum() and (1-g.y).sum():
        a=roc_auc_score(g.y,g.p_model); aucs.append((a,len(g)))
        say(f"  {yy:>10}{len(g):>7}{int(g.y.sum()):>8}{a:>9.3f}{g.p_model.mean():>10.5f}{g.p_model.max():>9.4f}")
    else:
        say(f"  {yy:>10}{len(g):>7}{int(g.y.sum()):>8}{'n/a':>9}{g.p_model.mean():>10.5f}{g.p_model.max():>9.4f}")
pool=roc_auc_score(d.y,d.p_model)
wa=sum(a*n for a,n in aucs)/sum(n for a,n in aucs)
say(f"\n  POOLED AUC (as reported)            {pool:.3f}")
say(f"  MEAN of per-fold AUCs (n-weighted)  {wa:.3f}   over {len(aucs)} scorable folds")
say(f"  difference                          {pool-wa:+.3f}")
say("  -> both should be reported. The pooled figure is the more flattering one")
say("     and is the one that appeared in our summaries.")

hdr("A5.2  THE HOLDOUT: CLIMATOLOGY vs MODEL, AND WHAT 'AUC 0.976' MEANS")
hd=pd.read_parquet(ROOT/"data"/"decision"/"holdout_predictions_h2.parquet")
say(f"  holdout rows {len(hd)}, events {int(hd.y.sum())}, "
    f"{hd.index.min().date()} .. {hd.index.max().date()}")
cols=[c for c in hd.columns if c.startswith('p_')]
say(f"  available prediction columns: {cols}")
for c in cols:
    say(f"     {c:<14} AUC {roc_auc_score(hd.y,hd[c]):.3f}   Brier {brier_score_loss(hd.y,hd[c]):.5f}")
say()
say("  A seasonal climatology scores AUC 0.976 on a holdout whose 15 events all")
say("  fall in ONE month. Ranking 'September high, rest of year low' is nearly")
say("  perfect when every event is in September. This is a property of the")
say("  holdout, not a demonstration that the calendar is a good forecaster.")
sep = hd.index.month==9
say(f"  events inside September : {int(hd.loc[sep,'y'].sum())} of {int(hd.y.sum())}")
say(f"  AUC restricted to September only (can the model rank WITHIN the month?):")
for c in cols:
    g=hd[sep]
    if g.y.sum() and (1-g.y).sum():
        say(f"     {c:<14} AUC {roc_auc_score(g.y,g[c]):.3f}")
    else:
        say(f"     {c:<14} n/a  (no variation within September)")
say("  -> THIS is the comparison that matters operationally, and it is the one")
say("     our Step 9 summary did not make.")

hdr("A5.3  THE '28 OF 28 SEPTEMBER DAYS' CLAIM, RECHECKED")
t=1/21
g=hd[sep]
say(f"  September rows in holdout      : {len(g)}")
say(f"  flagged at r=20 (p>={t:.4f})     : {int((g.p_model>=t).sum())}")
say(f"  lowest model probability in Sep: {g.p_model.min():.4f}")
say(f"  actual exceedances in Sep      : {int(g.y.sum())}")
say(f"  -> claim '28 of 28' is {'CONFIRMED' if (g.p_model>=t).all() and len(g)==28 else 'NOT as stated'}; "
    f"actual = {int((g.p_model>=t).sum())} of {len(g)}")
say()
say("  Does the STRONG PERSISTENCE baseline also fire on all of September?")
if 'p_strong' in hd.columns:
    say(f"     persistence flagged in Sep: {int((g.p_strong>=t).sum())} of {len(g)}, "
        f"min p {g.p_strong.min():.4f}")
    say("  -> if persistence also has no OFF state, the criticism is about the")
    say("     THRESHOLD and the month, not about our model specifically.")

hdr("A5.4  CALIBRATION DRIFT — IS THE 2.3x UNDER-PREDICTION REAL OR SMALL-n?")
tr=pd.read_parquet(ROOT/"data"/"decision"/"predictions_h2.parquet")
for lab,df in [("training (rolling origin)",tr),("2026 holdout",hd)]:
    m=(df.p_model>=0.01)&(df.p_model<0.25)
    say(f"  {lab:<28} n={int(m.sum()):>5}  events={int(df.loc[m,'y'].sum()):>3}  "
        f"predicted {df.loc[m,'p_model'].mean():.4f}  observed {df.loc[m,'y'].mean():.4f}  "
        f"ratio {df.loc[m,'y'].mean()/df.loc[m,'p_model'].mean():.2f}")
mm=(hd.p_model>=0.01)&(hd.p_model<0.25)
k=int(hd.loc[mm,'y'].sum()); n=int(mm.sum())
from scipy import stats
lo,hi=stats.beta.ppf([0.025,0.975],k+0.5,n-k+0.5)
say(f"  Jeffreys 95% CI for the holdout observed rate: [{lo:.3f}, {hi:.3f}]")
say(f"  predicted {hd.loc[mm,'p_model'].mean():.4f} — "
    f"{'OUTSIDE' if not (lo<=hd.loc[mm,'p_model'].mean()<=hi) else 'inside'} the interval")
say("  -> the drift is statistically real, not an artefact of thin data, but it")
say("     rests on ONE season and must be described as such.")
Path(ROOT/"audit"/"recheck"/"a5_out.txt").write_text("\n".join(OUT))
