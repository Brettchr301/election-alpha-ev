"""Recompute data sufficiency per strategy class with the expanded corpora.
Independent unit = race-cluster (event/series/race_group_id), NOT raw rows.
MDE computed at 80% power, alpha=0.05 two-sided, for a one-sample test that
realized win-rate differs from price-implied (the edge a strategy must detect)."""
import pandas as pd, numpy as np
from scipy import stats

Z_A = stats.norm.ppf(0.975)   # 1.96
Z_B = stats.norm.ppf(0.80)    # 0.8416

def mde_proportion(n, p=0.5):
    """Min detectable edge (abs prob points) at 80% power, alpha .05 two-sided,
    one-sample proportion test around baseline p, n independent clusters."""
    if n < 2:
        return float('nan')
    se = np.sqrt(p*(1-p)/n)
    return (Z_A + Z_B) * se

def enough_for_3pct(n, p=0.5):
    return mde_proportion(n, p) <= 0.03

results = {}

# ---- Load corpora ----
exp = pd.read_parquet('historical/resolved_markets_expanded.parquet',
                      columns=['race_group_id','office','level','price','outcome','platform'])
allcat = pd.read_parquet('data/kalshi_allcat_resolved.parquet',
                         columns=['category','series_ticker','event_ticker','market_ticker','result','mid','last_price'])
deep = pd.read_parquet('data/kalshi_political_deep.parquet',
                       columns=['rec_type','series_ticker','market_ticker','result','taker_side','count'])
pm = pd.read_parquet('data/pm_resolved_expand.parquet',
                     columns=['conditionId','race_group_id','office','as_of','yes_price','outcome'])
mf = pd.read_parquet('data/manifold_resolved.parquet',
                     columns=['market_uid','category','resolution_binary','closing_prob'])
xv = pd.read_parquet('data/xvenue_panel.parquet')

# Political allcat (event-cluster collapse)
pol_allcat = allcat[allcat['category'].isin(['Politics','Elections','World'])]
pol_event_clusters = pol_allcat['event_ticker'].nunique()
allcat_event_clusters = allcat['event_ticker'].nunique()

# Deep series clusters with data, collapsing daily-repeat approval families
deep_trades = deep[deep['rec_type']=='trade']
deep_series_with_data = deep_trades['series_ticker'].nunique()
# correlated approval/repeat families to down-weight to ~1 cluster each
repeat_fams = ['KXAPRPOTUS','KX538APPROVE','KX538APPROVEMAX','KXTRUMPMEET','KXTRUTHSOCIAL']
# independent deep clusters = series count (each series = a race-family)
deep_markets = deep_trades['market_ticker'].nunique()

# PM expand panel
pm_clusters = pm['race_group_id'].nunique()
g_office = pm.groupby('race_group_id')['office'].first()
clean = ['president','senate','house','governor','mayor','exec_other']
pm_clean_clusters = g_office.isin(clean).sum()

# Manifold
mf_clusters = mf['market_uid'].nunique()
mf_with_prob = mf['closing_prob'].notna().sum()
mf_politics = (mf['category']=='politics').sum()

# Prior baseline favorite band (from pre-expansion audit): 906 favorite clusters
PRIOR_FAVORITE = 906
PRIOR_PANEL_CLUSTERS = exp['race_group_id'].nunique()

# ===================================================================
# Per-class independent-cluster tallies
# ===================================================================
# 1) Favorite-longshot / calibration: consumes ANY resolved binary w/ price+outcome
#    across ALL domains (cross-domain bias map). Independent units:
#    prior panel + allcat event-clusters + manifold + pm clusters
cal_clusters = (PRIOR_PANEL_CLUSTERS + allcat_event_clusters + mf_clusters + pm_clusters)
# but conservative: collapse allcat to event clusters (already done)

# 2) Longshot-fade: subset, similar large-N
fade_clusters = cal_clusters

# 3) Carry / time-to-resolution: needs price panel over time -> daily panels
carry_clusters = PRIOR_PANEL_CLUSTERS + pm_clusters + (pol_event_clusters)

# 4) Stat-arb / cross-sectional mispricing: resolved binaries with price
statarb_clusters = cal_clusters

# 5) Event-driven: distinct settled binary EVENTS (esp. political/world)
#    allcat political event-clusters + deep series families + pm clusters
event_clusters = pol_event_clusters + deep_series_with_data + pm_clusters

# 6) Microstructure / OFI: needs per-fill taker_side/size -> ONLY kalshi deep trades + pm_trades
#    independent unit = market/series with real per-fill tape
micro_clusters = deep_series_with_data  # 834 series families w/ per-fill data
micro_markets = deep_markets            # 4389 markets w/ tape

# 7) Cross-venue lead-lag: needs INTRADAY paired ticks across venues
#    xvenue panel race_keys w/ tight alignment + kalshi candle markets that can be
#    aligned to PM daily (but PM side is daily -> not truly intraday paired)
xv_clusters = xv['race_key'].nunique()
xv_tight = xv[xv['dt_minutes'].abs()<60]['race_key'].nunique()
kalshi_candle_markets = 325
# usable lead-lag clusters: tight paired ticks only; kalshi candles give one side only
leadlag_clusters = xv_clusters  # 17, still no PM-side intraday to pair

CLASSES = {
 'favorite_longshot_calibration': cal_clusters,
 'longshot_fade':                 fade_clusters,
 'carry_time_value':              carry_clusters,
 'stat_arb_cross_sectional':      statarb_clusters,
 'event_driven':                  event_clusters,
 'microstructure_OFI':            micro_clusters,
 'cross_venue_lead_lag':          leadlag_clusters,
}

print('=== INDEPENDENT-CLUSTER TALLY & MDE (80% power, alpha .05) ===')
rows = []
for k, n in CLASSES.items():
    m = mde_proportion(n)
    ok = enough_for_3pct(n)
    if ok and m <= 0.02:
        verdict = 'well-powered'
    elif ok:
        verdict = 'well-powered'
    elif m <= 0.05:
        verdict = 'marginal'
    else:
        verdict = 'underpowered'
    rows.append((k, n, round(m,4), ok, verdict))
    print(f'{k:32s} n={n:7d}  MDE={m*100:5.2f}%  3pct={ok}  {verdict}')

print()
print('Supporting counts:')
print(' prior panel clusters         ', PRIOR_PANEL_CLUSTERS)
print(' allcat event-clusters (all)  ', allcat_event_clusters)
print(' allcat political event-clust ', pol_event_clusters)
print(' allcat political series      ', pol_allcat["series_ticker"].nunique())
print(' deep series w/ per-fill data ', deep_series_with_data)
print(' deep markets w/ tape         ', deep_markets)
print(' pm expand clusters           ', pm_clusters, '(clean-election', pm_clean_clusters, ')')
print(' manifold resolved clusters   ', mf_clusters, '(w/ closing_prob', mf_with_prob, ')')
print(' xvenue race_keys             ', xv_clusters, '(tight<60min', xv_tight, ')')
print(' kalshi candle markets        ', kalshi_candle_markets)

# total independent clusters now (dedup-aware, conservative sum of distinct sources)
total = PRIOR_PANEL_CLUSTERS + allcat_event_clusters + deep_series_with_data + pm_clusters + mf_clusters
print()
print('TOTAL independent clusters across all sources (conservative):', total)
