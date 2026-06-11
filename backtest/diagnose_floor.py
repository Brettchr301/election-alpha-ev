"""
Diagnose WHY the permutation null mean net EV/bet does not collapse to ~0.

Hypotheses:
  H1 (label imbalance + bounded PnL): with 49 YES / 24 NO and a price-driven
      side rule, even random labels give the YES side a positive expected
      payout because YES resolves more often than NO. If the model bets YES
      disproportionately, shuffled labels (which keep the YES-rate) still pay.
  H2 (model peeks at label during walk-forward in a way the shuffle preserves):
      the logit is RE-FIT on each permuted training cycle, so a permuted run
      should NOT retain real signal -> if EV stays high it's mechanical (H1).
  H3 (price-as-feature + corrupted sign): the model learns the broken
      price->label sign on TRAIN cycles; under a within-stratum shuffle the
      TRAIN labels are also shuffled, so this signal SHOULD vanish.

This script decomposes the placebo EV into:
  - the side distribution (YES vs NO) on real vs shuffled labels,
  - the per-side expected payout under the *marginal* label rate,
  - whether fixing the side rule to be label-independent removes the floor.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backtest"))
import importlib.util, io, contextlib
spec = importlib.util.spec_from_file_location("run_backtest", ROOT / "backtest" / "run_backtest.py")
mod = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(mod)

LABEL, PRICE = mod.LABEL, mod.PRICE
PRIMARY_H, PRIMARY_THR = mod.PRIMARY_H, mod.PRIMARY_THR
predict_model, simulate, summarize = mod.predict_model, mod.simulate, mod.summarize
kf, mf = mod.kf, mod.mf
feat = mod.feat.copy()

def primary_ledger(f):
    h = predict_model("logit_walkforward", f, PRIMARY_H)
    return simulate(h, PRIMARY_THR, "flat_unit", kelly_fraction=kf, max_frac=mf)

# REAL
led = primary_ledger(feat)
print("REAL primary ledger:")
print("  n =", len(led))
print("  side YES (buy YES) =", int((led['side']==1).sum()), " side NO =", int((led['side']==-1).sum()))
print("  label YES rate among bet markets =", float(led[LABEL].mean()))
print("  win rate =", float(led['win'].mean()))
print("  ev_net =", float(led['net_pnl'].mean()))
# expected payout if labels were random at the marginal YES rate, side FIXED:
yes_rate_all = float(feat[feat['horizon_days']==PRIMARY_H][LABEL].mean())
print("  marginal YES rate (all T-7 real markets) =", round(yes_rate_all,4))

# Decompose: for the REAL executed bets, what is E[win] if label ~ Bernoulli(marginal)?
# side==1 wins if label==1 (prob = yes_rate); side==-1 wins if label==0 (prob 1-yes_rate)
side = led['side'].to_numpy()
entry = led['entry_price'].to_numpy()
fee = led['fee_paid'].to_numpy() / led['shares'].to_numpy()
p_win_marg = np.where(side==1, yes_rate_all, 1-yes_rate_all)
exp_gross = p_win_marg*1.0 - entry          # bounded per-share expected gross
exp_net = exp_gross - fee
print("\nIF labels were random Bernoulli(marginal YES rate) with side & entry FIXED at real values:")
print("  E[gross EV/bet] =", round(float(exp_gross.mean()),4))
print("  E[net EV/bet]   =", round(float(exp_net.mean()),4))
print("  -> this is the MECHANICAL floor the permutation should reproduce.")
print("  side==YES count =", int((side==1).sum()), " mean entry(YES) =", round(float(entry[side==1].mean()),4))
print("  side==NO  count =", int((side==-1).sum()), " mean entry(NO)  =", round(float(entry[side==-1].mean()),4))

# Why a floor at all? E[gross] per YES bet = yes_rate - entry_yes.
# If the model buys YES at LOW prices (entry < yes_rate), it books positive EV
# purely from the marginal base rate, REGARDLESS of which specific markets win.
print("\n  E[gross] YES bets =", round(float((yes_rate_all - entry[side==1]).mean()),4) if (side==1).any() else None)
print("  E[gross] NO  bets =", round(float(((1-yes_rate_all) - entry[side==-1]).mean()),4) if (side==-1).any() else None)

# KEY: does the permutation keep the SAME executed bets, or does shuffling labels
# change WHICH bets clear (because the model is re-fit on shuffled train labels)?
# Run a few shuffles and record n, side mix, mean entry.
rng = np.random.default_rng(20260605)
rows=[]
for i in range(200):
    f = feat.copy()
    lab = f[LABEL].to_numpy().copy()
    for (cyc,H), idx in f.groupby(['cycle','horizon_days']).groups.items():
        ii=np.array(list(idx)); pos=f.index.get_indexer(ii)
        lab[pos]=rng.permutation(lab[pos])
    f[LABEL]=lab
    l2 = primary_ledger(f)
    if len(l2)==0:
        rows.append((0,0,0,np.nan,np.nan)); continue
    rows.append((len(l2), int((l2['side']==1).sum()), int((l2['side']==-1).sum()),
                 float(l2['entry_price'].mean()), float(l2['net_pnl'].mean())))
R=pd.DataFrame(rows, columns=['n','nYES','nNO','mean_entry','ev_net'])
print("\nAcross 200 shuffles (re-fit model each time):")
print("  mean n =", round(R['n'].mean(),2), " mean nYES =", round(R['nYES'].mean(),2),
      " mean nNO =", round(R['nNO'].mean(),2))
print("  mean entry =", round(R['mean_entry'].mean(),4), " mean ev_net =", round(R['ev_net'].mean(),4))
print("  -> If mean ev_net under shuffle ~ the mechanical floor above, the 'floor' is")
print("     the marginal-base-rate * low-entry-price effect, NOT outcome leakage into side.")
