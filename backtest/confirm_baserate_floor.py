"""
Confirmatory test: prove the permutation FLOOR is the YES base-rate harvested
through the flat-stake bounded-PnL convention.

Two null models, 400 shuffles each (model re-fit every time):
  (a) MARGINAL-preserving shuffle (within (cycle,horizon)) -> keeps YES rate
      ~0.67 -> floor should persist (~+0.20).
  (b) BALANCED shuffle: assign labels 50/50 within each (cycle,horizon) stratum
      -> removes the YES base-rate advantage -> floor should drop toward ~0 if
      the floor is base-rate driven (and bounded PnL is symmetric at p=0.5).

If (a) ~ +0.20 and (b) ~ 0, the non-collapse is PROVEN to be base-rate * cheap-
side mechanics (a real EV-metric leak), not genuine signal.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backtest"))
import importlib.util, io, contextlib
spec = importlib.util.spec_from_file_location("run_backtest", ROOT/"backtest"/"run_backtest.py")
mod = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(mod)
LABEL = mod.LABEL
PRIMARY_H, PRIMARY_THR = mod.PRIMARY_H, mod.PRIMARY_THR
predict_model, simulate = mod.predict_model, mod.simulate
kf, mf = mod.kf, mod.mf
feat = mod.feat.copy()

def ev(f):
    h = predict_model("logit_walkforward", f, PRIMARY_H)
    l = simulate(h, PRIMARY_THR, "flat_unit", kelly_fraction=kf, max_frac=mf)
    return float(l['net_pnl'].mean()) if len(l) else np.nan

rng = np.random.default_rng(20260605)
def shuffle_marginal(f):
    g=f.copy(); lab=g[LABEL].to_numpy().copy()
    for (c,H),idx in g.groupby(['cycle','horizon_days']).groups.items():
        pos=g.index.get_indexer(np.array(list(idx))); lab[pos]=rng.permutation(lab[pos])
    g[LABEL]=lab; g['outcome']=np.where(g[LABEL]==1,'YES','NO'); return g
def shuffle_balanced(f):
    g=f.copy(); lab=g[LABEL].to_numpy().copy()
    for (c,H),idx in g.groupby(['cycle','horizon_days']).groups.items():
        pos=g.index.get_indexer(np.array(list(idx))); k=len(pos)
        new=np.zeros(k,dtype=int); new[:k//2]=1; rng.shuffle(new); lab[pos]=new
    g[LABEL]=lab; g['outcome']=np.where(g[LABEL]==1,'YES','NO'); return g

NA, NB = 400, 400
a=[ev(shuffle_marginal(feat)) for _ in range(NA)]
b=[ev(shuffle_balanced(feat)) for _ in range(NB)]
a=np.array(a,dtype=float); b=np.array(b,dtype=float)
print(f"(a) MARGINAL-preserving shuffle  mean net EV = {np.nanmean(a):+.4f}  (std {np.nanstd(a):.4f}, n={NA})")
print(f"(b) BALANCED 50/50 shuffle       mean net EV = {np.nanmean(b):+.4f}  (std {np.nanstd(b):.4f}, n={NB})")
print(f"floor attributable to YES base-rate = {np.nanmean(a)-np.nanmean(b):+.4f}")
print(f"TRUE net EV = +0.3521 ; floor(marginal) = {np.nanmean(a):+.4f} ; signal-above-floor = {0.3521-np.nanmean(a):+.4f}")
