import sqlite3, datetime as dt, statistics, sys, os
con = sqlite3.connect(r"~\OneDrive\Documents\election_arb.db"); cur=con.cursor()
def parse(ts):
    try: return dt.datetime.strptime(ts,"%Y-%m-%d %H:%M:%S.%f")
    except ValueError: return dt.datetime.strptime(ts,"%Y-%m-%d %H:%M:%S")

# Why no cross-venue pairs on race 45? show manifold vs polymarket granularity there
print("=== race 45 per-platform granularity ===")
for p in ("polymarket","manifold","predictit","polymarket_minute","polymarket_hf"):
    rows=[r[0] for r in cur.execute("select as_of from historical_quotes where race_id=45 and platform=? order by as_of",(p,))]
    if len(rows)<2: continue
    ts=[parse(x) for x in rows]
    gaps=[(ts[i+1]-ts[i]).total_seconds() for i in range(len(ts)-1) if (ts[i+1]-ts[i]).total_seconds()>=0]
    print(f"  {p:20s} n={len(rows)} span {rows[0][:19]}..{rows[-1][:19]} median_gap={statistics.median(gaps):.0f}s")
sys.stdout.flush()

# WITHIN-VENUE cross sub-platform: polymarket vs polymarket_hf vs polymarket_minute are
# DIFFERENT market_ids but possibly different contracts of same race -> can test 2-leg
# (e.g. YES vs NO complement) simultaneity within polymarket itself.
# Count, on race 45, distinct (market, contract_type, is_inverted) so we know leg structure.
print("\n=== race 45 contract legs (market_contracts) by platform/contract_type ===")
for r in cur.execute("""select platform,contract_type,is_inverted,count(*)
                        from market_contracts where race_id=45 group by platform,contract_type,is_inverted order by 1,2"""):
    print("  ",r)
sys.stdout.flush()

# HF dump granularity
print("\n=== polymarket_huggingface_dump ===")
d=r"~\OneDrive\Documents\polymarket_huggingface_dump"
for f in os.listdir(d):
    p=os.path.join(d,f); print(f"  {f}  {os.path.getsize(p):,} bytes")
try:
    import pyarrow.parquet as pq
    for f in ("trades.parquet","markets.parquet"):
        pf=pq.ParquetFile(os.path.join(d,f))
        print(f"\n  --- {f} : {pf.metadata.num_rows:,} rows ---")
        print("    cols:", [c for c in pf.schema_arrow.names])
except Exception as e:
    print("  parquet read err:", e)
con.close()
