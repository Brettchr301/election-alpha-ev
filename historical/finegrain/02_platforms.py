import sqlite3
DB = r"~\OneDrive\Documents\election_arb.db"
con = sqlite3.connect(DB)
cur = con.cursor()

print("=== platform breakdown (historical_quotes) ===")
for r in cur.execute("""
  select platform, count(*) n, count(distinct race_id) races,
         count(distinct platform_market_id) mkts,
         min(as_of) mn, max(as_of) mx
  from historical_quotes group by platform order by n desc"""):
    print(r)

print()
print("=== sample as_of values for the two target platforms ===")
for p in ("polymarket_minute", "polymarket_hf"):
    print(f"--- {p} ---")
    for r in cur.execute("select as_of from historical_quotes where platform=? order by as_of limit 5", (p,)):
        print("  first:", r[0])
    for r in cur.execute("select as_of from historical_quotes where platform=? order by as_of desc limit 5", (p,)):
        print("  last :", r[0])
con.close()
