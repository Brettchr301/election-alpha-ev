import sqlite3, datetime as dt, sys
from collections import defaultdict
DB = r"~\OneDrive\Documents\election_arb.db"
con = sqlite3.connect(DB); cur = con.cursor()

def parse(ts):
    try: return dt.datetime.strptime(ts, "%Y-%m-%d %H:%M:%S.%f")
    except ValueError: return dt.datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")

fine = ("polymarket_minute","polymarket_hf")
races=set()
for plat in fine:
    for (rid,) in cur.execute("select distinct race_id from historical_quotes where platform=? and race_id is not null",(plat,)):
        races.add(rid)
print("Resolved races w/ fine polymarket data:", sorted(races)); sys.stdout.flush()

print("\n=== platforms present per race ==="); sys.stdout.flush()
for rid in sorted(races):
    ro = cur.execute("select race_type,state,cycle from race_outcomes where race_id=?", (rid,)).fetchone()
    label = f"{ro[0]}/{ro[1]}/{ro[2]}" if ro else "no-outcome"
    plats = cur.execute("select platform,count(*) from historical_quotes where race_id=? group by platform order by 2 desc",(rid,)).fetchall()
    print(f"race {rid} [{label}]: " + ", ".join(f"{p}={n}" for p,n in plats)); sys.stdout.flush()

# Fast two-pointer cross-venue pair count within 120s
print("\n=== CROSS-VENUE pairs within 120s (same race, diff platform) ==="); sys.stdout.flush()
any_cross=False
for rid in sorted(races):
    rows = cur.execute("select platform, as_of from historical_quotes where race_id=? order by as_of",(rid,)).fetchall()
    parsed = [(p, parse(t)) for p,t in rows]
    pairs = defaultdict(int)
    lo=0
    n=len(parsed)
    for hi in range(n):
        ph, th = parsed[hi]
        while (th - parsed[lo][1]).total_seconds() > 120:
            lo+=1
        for k in range(lo, hi):
            pk = parsed[k][0]
            if pk != ph:
                key=tuple(sorted((pk,ph)))
                pairs[key]+=1
    if pairs:
        any_cross=True
        ro = cur.execute("select race_type,state,cycle from race_outcomes where race_id=?", (rid,)).fetchone()
        label = f"{ro[0]}/{ro[1]}/{ro[2]}" if ro else "no-outcome"
        print(f"race {rid} [{label}]:"); sys.stdout.flush()
        for kk,v in sorted(pairs.items(), key=lambda x:-x[1]):
            print(f"   {kk[0]} <> {kk[1]}: {v}"); sys.stdout.flush()
if not any_cross:
    print("NONE: no cross-platform quote pairs within 120s on any fine-data race."); sys.stdout.flush()
con.close()
