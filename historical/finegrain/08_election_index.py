import pandas as pd, os, sys
d=r"~\OneDrive\Documents\polymarket_huggingface_dump"
for f in ("election_markets_index.csv","election_markets_with_cycle.csv","closing_hours_trades.csv"):
    p=os.path.join(d,f)
    df=pd.read_csv(p, nrows=5)
    print(f"=== {f} cols ===")
    print(list(df.columns))
    print(df.head(3).to_string()[:1500])
    print()
    sys.stdout.flush()

# counts + cycles
ix=pd.read_csv(os.path.join(d,"election_markets_with_cycle.csv"))
print("election_markets_with_cycle rows:", len(ix)); sys.stdout.flush()
for c in ix.columns:
    if ix[c].dtype==object and ix[c].nunique()<60:
        print(f"  {c} values:", dict(ix[c].value_counts().head(20)))
    elif 'cycle' in c.lower() or 'year' in c.lower():
        print(f"  {c}:", dict(ix[c].value_counts()))
sys.stdout.flush()

# closing_hours_trades = likely the pre-extracted election-night tick subset
ch=pd.read_csv(os.path.join(d,"closing_hours_trades.csv"))
print("\nclosing_hours_trades rows:", len(ch), "cols:", list(ch.columns)); sys.stdout.flush()
if 'timestamp' in ch.columns:
    print("ts range:", ch['timestamp'].min(), ch['timestamp'].max())
print(ch.head(3).to_string()[:1500])
