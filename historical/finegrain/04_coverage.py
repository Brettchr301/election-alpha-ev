import sqlite3
DB = r"~\OneDrive\Documents\election_arb.db"
con = sqlite3.connect(DB)
cur = con.cursor()

print("=== race_outcomes summary ===")
print("total outcomes:", cur.execute("select count(*) from race_outcomes").fetchone()[0])
for r in cur.execute("select cycle, race_type, count(*) from race_outcomes group by cycle, race_type order by cycle"):
    print("  ", r)

for plat in ("polymarket_minute", "polymarket_hf"):
    print(f"\n========== {plat} : race coverage ==========")
    # races covered
    rows = cur.execute("""
      select hq.race_id,
             count(*) nq,
             count(distinct hq.platform_market_id) mkts,
             min(hq.as_of), max(hq.as_of)
      from historical_quotes hq
      where hq.platform=?
      group by hq.race_id order by nq desc""", (plat,)).fetchall()
    print(f"  distinct race_ids: {len(rows)}")
    for rid, nq, mk, mn, mx in rows:
        ro = cur.execute("select race_type,state,cycle,winner_party,winner_name,election_date from race_outcomes where race_id=?", (rid,)).fetchone()
        resolved = "RESOLVED" if ro else "no-outcome"
        desc = f"{ro[0]}/{ro[1]}/{ro[2]} winner={ro[3]} {ro[4]} eday={ro[5]}" if ro else "-"
        print(f"  race_id={rid} nq={nq} mkts={mk} {mn[:10]}..{mx[:10]} [{resolved}] {desc}")

# market_contracts inverted mapping availability for these platforms
print("\n=== market_contracts coverage for fine platforms ===")
for plat in ("polymarket_minute", "polymarket_hf"):
    n = cur.execute("select count(*) from market_contracts where platform=?", (plat,)).fetchone()[0]
    print(f"  {plat}: {n} contract rows in market_contracts")
# Are the fine-platform market_ids present in market_contracts under base 'polymarket'?
print("\n=== do fine market_ids join to market_contracts (any platform) ===")
for plat in ("polymarket_minute", "polymarket_hf"):
    matched = cur.execute("""
      select count(distinct hq.platform_market_id)
      from historical_quotes hq
      where hq.platform=? and hq.platform_market_id in
        (select platform_market_id from market_contracts)""", (plat,)).fetchone()[0]
    tot = cur.execute("select count(distinct platform_market_id) from historical_quotes where platform=?", (plat,)).fetchone()[0]
    print(f"  {plat}: {matched}/{tot} market_ids found in market_contracts")
con.close()
