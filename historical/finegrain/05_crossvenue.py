import sqlite3, datetime as dt
DB = r"~\OneDrive\Documents\election_arb.db"
con = sqlite3.connect(DB); cur = con.cursor()

def parse(ts):
    try: return dt.datetime.strptime(ts, "%Y-%m-%d %H:%M:%S.%f")
    except ValueError: return dt.datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")

# For resolved races covered by the fine polymarket platforms, what other platforms
# have quotes on the SAME race within an overlapping time window?
fine = ("polymarket_minute","polymarket_hf")
races = set()
for plat in fine:
    for (rid,) in cur.execute("select distinct race_id from historical_quotes where platform=? and race_id is not null",(plat,)):
        races.add(rid)
print(f"Resolved/identified races with fine polymarket data: {sorted(races)}\n")

print("=== For each such race: platforms present + their granularity + cross-venue overlap ===")
for rid in sorted(races):
    ro = cur.execute("select race_type,state,cycle from race_outcomes where race_id=?", (rid,)).fetchone()
    label = f"{ro[0]}/{ro[1]}/{ro[2]}" if ro else "no-outcome"
    plats = cur.execute("""select platform,count(*),min(as_of),max(as_of)
                           from historical_quotes where race_id=? group by platform order by count(*) desc""",(rid,)).fetchall()
    print(f"\nrace_id={rid} [{label}]")
    for p,n,mn,mx in plats:
        print(f"   {p:22s} n={n:7d} {mn[:19]} .. {mx[:19]}")

# Cross-venue simultaneity test: count pairs of quotes on same race, different platform,
# within 120s, where BOTH platforms have sub-minute or at least non-daily data.
print("\n=== CROSS-VENUE pairs within 120s (same race, different platform) ===")
for rid in sorted(races):
    # pull all quotes on this race from all platforms, ordered by time
    rows = cur.execute("select platform, as_of from historical_quotes where race_id=? order by as_of",(rid,)).fetchall()
    if not rows: continue
    parsed = [(p, parse(t)) for p,t in rows]
    # two-pointer over time, count cross-platform pairs <=120s
    from collections import defaultdict
    pairs = defaultdict(int)
    j_start = 0
    for i in range(len(parsed)):
        pi, ti = parsed[i]
        for j in range(i+1, len(parsed)):
            pj, tj = parsed[j]
            d = (tj-ti).total_seconds()
            if d > 120: break
            if pj != pi:
                key = tuple(sorted((pi,pj)))
                pairs[key]+=1
    if pairs:
        ro = cur.execute("select race_type,state,cycle from race_outcomes where race_id=?", (rid,)).fetchone()
        label = f"{ro[0]}/{ro[1]}/{ro[2]}" if ro else "no-outcome"
        print(f"  race {rid} [{label}]:")
        for k,v in sorted(pairs.items(), key=lambda x:-x[1]):
            print(f"      {k[0]} <> {k[1]}: {v} pairs <=120s")
con.close()
