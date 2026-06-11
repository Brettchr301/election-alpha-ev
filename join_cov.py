import pandas as pd
races = pd.read_csv("hf_resolved_races_classified.csv")
races['end']=pd.to_datetime(races['end_date'],utc=True,errors='coerce')
cov = pd.read_csv("hf_cov_result.csv")
cov['condition_id']=cov['condition_id'].astype(str)
cov['first_trade']=pd.to_datetime(cov['first_trade_ts'],unit='s',utc=True,errors='coerce')
races['condition_id']=races['condition_id'].astype(str)
m = races.merge(cov, on='condition_id', how='left')
m['has_trades']=m['n_trades'].fillna(0)>0
# leakage-safe: first trade must be BEFORE end_date (so pre-resolution history exists)
m['pre_elec_hist']= m['has_trades'] & (m['first_trade'] < m['end'])
m['lead_days']= (m['end'] - m['first_trade']).dt.total_seconds()/86400
m['win7']= m['pre_elec_hist'] & (m['lead_days']>=7)
m['win30']= m['pre_elec_hist'] & (m['lead_days']>=30)
us=m[m['cls']=='US']
print("=== US resolved race markets ===")
print("total:", len(us))
print("with >=1 trade:", int(us['has_trades'].sum()))
print("with >=20 trades:", int((us['n_trades'].fillna(0)>=20).sum()))
print("with pre-election trade history (first_trade<end):", int(us['pre_elec_hist'].sum()))
yr=us[us['pre_elec_hist']].copy(); yr['yr']=yr['end'].dt.year
print("\nUSABLE (pre-elec hist) US markets by year:")
print(yr.groupby('yr').size().to_string())
print("\n  of which >=20 trades:")
print(yr[yr['n_trades']>=20].groupby('yr').size().to_string())
print("\nLEAD-WINDOW yield (entry feasible):")
print("  >=7d lead AND >=20 trades:", int((us['win7']&(us['n_trades'].fillna(0)>=20)).sum()))
print("  >=30d lead AND >=20 trades:", int((us['win30']&(us['n_trades'].fillna(0)>=20)).sum()))
w=us[us['win7']&(us['n_trades'].fillna(0)>=20)].copy(); w['yr']=w['end'].dt.year
print("  >=7d&>=20tr by year:\n", w.groupby('yr').size().to_string())
m.to_csv("hf_usable_markets.csv",index=False)
print("\nwrote hf_usable_markets.csv")
