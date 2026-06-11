import pyarrow.parquet as pq, pyarrow as pa, os, datetime as dt, statistics, sys
d=r"~\OneDrive\Documents\polymarket_huggingface_dump"
pf=pq.ParquetFile(os.path.join(d,"trades.parquet"))
print("rows:", pf.metadata.num_rows, "row_groups:", pf.num_row_groups); sys.stdout.flush()
print("ts type:", pf.schema_arrow.field("timestamp").type); sys.stdout.flush()

# read first row group sample
rg = pf.read_row_group(0, columns=["timestamp","market_id","price","usd_amount"])
import pyarrow.compute as pc
tcol = rg.column("timestamp")
print("sample n:", len(tcol)); sys.stdout.flush()
vals = tcol.to_pylist()[:20]
print("sample timestamps:", vals[:8]); sys.stdout.flush()

# granularity: gaps between consecutive trades for the single busiest market in this row group
import collections
tbl = rg.to_pandas()
print("dtypes:\n", tbl.dtypes); sys.stdout.flush()
# normalize timestamp to seconds since epoch
def to_epoch(x):
    if isinstance(x,(int,float)): return float(x)
    if isinstance(x, dt.datetime): return x.timestamp()
    return None
tbl["e"]=tbl["timestamp"].map(to_epoch)
top = tbl["market_id"].value_counts().head(3)
print("\ntop markets in RG0:\n", top); sys.stdout.flush()
for mid in top.index:
    sub=tbl[tbl["market_id"]==mid].sort_values("e")
    e=sub["e"].dropna().tolist()
    gaps=[e[i+1]-e[i] for i in range(len(e)-1) if e[i+1]-e[i]>=0]
    if gaps:
        gaps_s=sorted(gaps)
        print(f"market {mid}: n={len(e)} median_gap={statistics.median(gaps):.2f}s "
              f"p10={gaps_s[len(gaps_s)//10]:.2f} pairs<=120s={sum(1 for g in gaps if 0<g<=120)} "
              f"span {dt.datetime.utcfromtimestamp(min(e))}..{dt.datetime.utcfromtimestamp(max(e))}")
    sys.stdout.flush()
