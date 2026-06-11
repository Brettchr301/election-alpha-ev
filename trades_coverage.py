import pyarrow.parquet as pq
import pyarrow.compute as pc
import pandas as pd, os, ast, time

DUMP = r"~\OneDrive\Documents\polymarket_huggingface_dump"

idx = pd.read_csv(os.path.join(DUMP, "election_markets_index.csv"), low_memory=False)
def parse_op(s):
    try:
        v = ast.literal_eval(s); return [float(x) for x in v]
    except Exception:
        return None
idx['op'] = idx['outcome_prices'].apply(parse_op)
idx['resolved'] = idx.apply(lambda r: r['closed']==1 and r['op'] is not None and len(r['op'])>=2 and max(r['op'])>=0.99 and min(r['op'])<=0.01, axis=1)
res = idx[idx['resolved']]
res_cond = set(res['condition_id'].astype(str))
print("resolved election condition_ids:", len(res_cond))

# Scan trades.parquet ONLY the condition_id column, count distinct condition_ids overlapping res_cond
pf = pq.ParquetFile(os.path.join(DUMP, "trades.parquet"))
found = set()
t0 = time.time()
rg_total = pf.metadata.num_row_groups
for i in range(rg_total):
    tbl = pf.read_row_group(i, columns=["condition_id"])
    col = tbl.column("condition_id")
    # unique in this row group
    uniq = pc.unique(col).to_pylist()
    for c in uniq:
        if c in res_cond:
            found.add(c)
    if i % 50 == 0 or i == rg_total-1:
        print(f"  rg {i+1}/{rg_total}  matched_so_far={len(found)}  elapsed={time.time()-t0:.0f}s", flush=True)
print("\nRESOLVED election condition_ids WITH trades-history in trades.parquet:", len(found))
print("coverage pct of resolved:", round(100*len(found)/len(res_cond),1))
