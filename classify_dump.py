import pandas as pd, os, ast

DUMP = r"~\OneDrive\Documents\polymarket_huggingface_dump"
idx = pd.read_csv(os.path.join(DUMP, "election_markets_index.csv"), low_memory=False)
cyc = pd.read_csv(os.path.join(DUMP, "election_markets_with_cycle.csv"), low_memory=False)
idx['id']=idx['id'].astype(str); cyc['id']=cyc['id'].astype(str)
idx = idx.merge(cyc[['id','cycle']], on='id', how='left')

def parse_op(s):
    try:
        v=ast.literal_eval(s); return [float(x) for x in v]
    except: return None
idx['op']=idx['outcome_prices'].apply(parse_op)
idx['resolved']=idx.apply(lambda r: r['closed']==1 and r['op'] is not None and len(r['op'])>=2 and max(r['op'])>=0.99 and min(r['op'])<=0.01, axis=1)

ct = pd.read_csv(os.path.join(DUMP,"closing_hours_trades.csv"), low_memory=False)
hist_ids=set(ct['market_id'].astype(str).unique())

res = idx[idx['resolved']].copy()
res['has_hist']=res['id'].isin(hist_ids)

# US-election relevance via event/question keywords (INVENTORY-ONLY, not a model feature)
text = (res['question'].fillna('')+' '+res['event_title'].fillna('')+' '+res['event_slug'].fillna('')).str.lower()
us_terms = ['senate','house','president','presidential','governor','election 202','electoral','democrat','republican','gop ','congress','primary','swing state','electoral college',' win the ','balance of power','vance','trump','harris','biden','attorney general','secretary of state']
us_mask = text.apply(lambda t: any(k in t for k in us_terms))
res['us_pol']=us_mask

print("RESOLVED election-index markets:", len(res))
print("  with closing-hours price history:", int(res['has_hist'].sum()))
print("  US-political (keyword inventory tag):", int(res['us_pol'].sum()))
print("  US-political AND has history:", int((res['us_pol']&res['has_hist']).sum()))
print()
print("RESOLVED + history by cycle:")
print(res[res['has_hist']].groupby('cycle').size())
print()
print("RESOLVED + history + US-political by cycle:")
print(res[res['has_hist']&res['us_pol']].groupby('cycle').size())
print()
print("2024-cycle resolved+history (all topics):", int(((res['cycle']==2024)&res['has_hist']).sum()))
print("2024-cycle resolved+history US-political:", int(((res['cycle']==2024)&res['has_hist']&res['us_pol']).sum()))
