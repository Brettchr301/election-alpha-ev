import pandas as pd, os, statistics, sys, datetime as dt
d=r"~\OneDrive\Documents\polymarket_huggingface_dump"
ch=pd.read_csv(os.path.join(d,"closing_hours_trades.csv"), parse_dates=["timestamp"])
print("rows:", len(ch), "distinct markets:", ch["market_id"].nunique(), "cycles:", dict(ch["cycle"].value_counts()))
sys.stdout.flush()
# per-market median inter-trade gap
meds=[]; pairs120=0; allgaps=[]
for mid,sub in ch.sort_values("timestamp").groupby("market_id"):
    e=sub["timestamp"].astype("int64").to_numpy()//10**9
    g=[int(e[i+1]-e[i]) for i in range(len(e)-1) if e[i+1]-e[i]>=0]
    if g:
        meds.append(statistics.median(g)); allgaps.extend(g)
        pairs120+=sum(1 for x in g if 0<x<=120)
allgaps.sort()
print(f"GLOBAL median inter-trade gap = {statistics.median(allgaps):.1f}s")
print(f"p10/p25/p75 = {allgaps[len(allgaps)//10]}/{allgaps[len(allgaps)//4]}/{allgaps[3*len(allgaps)//4]}s")
print(f"median of per-market medians = {statistics.median(meds):.1f}s")
print(f"in-market consecutive pairs <=120s = {pairs120}")
# how many markets have >=2 trades within an election-night window (usable for 1-2min)
usable=sum(1 for mid,sub in ch.groupby("market_id") if len(sub)>=2)
print(f"markets with >=2 trades: {usable}")
