import sqlite3, statistics
DB = r"~\OneDrive\Documents\election_arb.db"
con = sqlite3.connect(DB)
cur = con.cursor()

def parse(ts):
    # 'YYYY-MM-DD HH:MM:SS.ffffff'
    import datetime as dt
    try:
        return dt.datetime.strptime(ts, "%Y-%m-%d %H:%M:%S.%f")
    except ValueError:
        return dt.datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")

for plat in ("polymarket_minute", "polymarket_hf"):
    print(f"\n========== {plat} ==========")
    # per-market gaps
    mkts = [r[0] for r in cur.execute(
        "select distinct platform_market_id from historical_quotes where platform=?", (plat,))]
    all_gaps = []
    per_mkt_median = []
    midnight_count = 0
    total = 0
    pairs_120 = 0  # consecutive quote pairs within same market <=120s
    for m in mkts:
        rows = [r[0] for r in cur.execute(
            "select as_of from historical_quotes where platform=? and platform_market_id=? order by as_of",
            (plat, m))]
        ts = [parse(x) for x in rows]
        total += len(ts)
        for x in rows:
            if x.endswith("00:00:00.000000") or x.endswith(" 00:00:00"):
                midnight_count += 1
        gaps = [(ts[i+1]-ts[i]).total_seconds() for i in range(len(ts)-1)]
        gaps = [g for g in gaps if g >= 0]
        if gaps:
            per_mkt_median.append(statistics.median(gaps))
            all_gaps.extend(gaps)
            pairs_120 += sum(1 for g in gaps if 0 < g <= 120)
    print(f"  markets={len(mkts)}  total_quotes={total}")
    print(f"  midnight-stamped quotes={midnight_count} ({100*midnight_count/max(total,1):.1f}%)")
    if all_gaps:
        all_gaps.sort()
        print(f"  GLOBAL median inter-quote gap = {statistics.median(all_gaps):.1f}s")
        print(f"  GLOBAL p10/p25/p75/p90 = {all_gaps[len(all_gaps)//10]:.0f}/{all_gaps[len(all_gaps)//4]:.0f}/{all_gaps[3*len(all_gaps)//4]:.0f}/{all_gaps[9*len(all_gaps)//10]:.0f}s")
        print(f"  median of per-market medians = {statistics.median(per_mkt_median):.1f}s")
        print(f"  consecutive in-market pairs within 120s = {pairs_120}")
con.close()
