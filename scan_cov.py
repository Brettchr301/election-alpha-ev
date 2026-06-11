import pandas as pd, pyarrow.parquet as pq, time, sys
from collections import Counter
D="~/OneDrive/Documents/polymarket_huggingface_dump/"
races = pd.read_csv("hf_resolved_races.csv")
cids = set(races['condition_id'].dropna().astype(str))
pf = pq.ParquetFile(D+"trades.parquet")
cnt=Counter(); t0=time.time()
mincnt={}  # cid -> earliest timestamp seen (need timestamp too)
log=open("scan_progress.txt","w")
rg=pf.num_row_groups
for i in range(rg):
    tb = pf.read_row_group(i, columns=['condition_id','timestamp'])
    cidcol = tb.column('condition_id').to_pylist()
    tscol  = tb.column('timestamp').to_pylist()
    for c,ts in zip(cidcol,tscol):
        if c in cids:
            cnt[c]+=1
            if c not in mincnt or ts<mincnt[c]: mincnt[c]=ts
    if i%10==0:
        log.write(f"rg {i}/{rg} el={time.time()-t0:.0f}s matched_cids={len(cnt)}\n"); log.flush()
out=pd.DataFrame({'condition_id':list(cnt.keys()),'n_trades':list(cnt.values()),
                  'first_trade_ts':[mincnt[c] for c in cnt]})
out.to_csv("hf_cov_result.csv",index=False)
log.write(f"DONE el={time.time()-t0:.0f}s markets_with_trades={len(cnt)}\n"); log.flush(); log.close()
