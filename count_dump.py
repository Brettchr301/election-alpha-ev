import pandas as pd
import os, ast

DUMP = r"~\OneDrive\Documents\polymarket_huggingface_dump"

idx = pd.read_csv(os.path.join(DUMP, "election_markets_index.csv"), low_memory=False)
print("election_markets_index rows:", len(idx))
print("unique condition_id:", idx['condition_id'].nunique(), "unique id:", idx['id'].nunique())

# closed/active/archived breakdown
for c in ['closed','active','archived']:
    print(f"  {c} value_counts:", dict(idx[c].value_counts()))

# Parse outcome_prices and classify resolution
def parse_op(s):
    try:
        v = ast.literal_eval(s)
        return [float(x) for x in v]
    except Exception:
        return None

idx['op'] = idx['outcome_prices'].apply(parse_op)

def is_resolved(row):
    # resolved = closed AND outcome_prices is a definitive 0/1 (or near it)
    op = row['op']
    if op is None or len(op) < 2:
        return False
    mx = max(op)
    mn = min(op)
    return (row['closed'] == 1) and (mx >= 0.99) and (mn <= 0.01)

idx['resolved'] = idx.apply(is_resolved, axis=1)
print("\nRESOLVED (closed + outcome_prices definitive ~0/1):", int(idx['resolved'].sum()))

# closed but ambiguous outcome_prices (e.g. 0.5/0.5)
closed = idx[idx['closed']==1]
print("closed total:", len(closed))
def_resolved = closed[closed['op'].apply(lambda op: op is not None and len(op)>=2 and max(op)>=0.99 and min(op)<=0.01)]
print("closed + definitive 0/1 outcome:", len(def_resolved))

# Merge cycle labels
cyc = pd.read_csv(os.path.join(DUMP, "election_markets_with_cycle.csv"), low_memory=False)
cyc['id'] = cyc['id'].astype(str)
idx['id'] = idx['id'].astype(str)
m = idx.merge(cyc[['id','cycle']], on='id', how='left')
print("\nmerged w/ cycle. cycle null:", m['cycle'].isna().sum())

res = m[m['resolved']]
print("\nRESOLVED by cycle:")
print(res['cycle'].value_counts(dropna=False).sort_index())

# Closing-hours trades = price history availability
ct = pd.read_csv(os.path.join(DUMP, "closing_hours_trades.csv"), low_memory=False)
ct['market_id'] = ct['market_id'].astype(str)
hist_ids = set(ct['market_id'].unique())
print("\nclosing_hours_trades unique market_id:", len(hist_ids))
print("closing_hours_trades total rows:", len(ct))

res_with_hist = res[res['id'].isin(hist_ids)]
print("\nRESOLVED markets that ALSO appear in closing_hours_trades (have price history):", len(res_with_hist))
print("RESOLVED+history by cycle:")
print(res_with_hist['cycle'].value_counts(dropna=False).sort_index())
