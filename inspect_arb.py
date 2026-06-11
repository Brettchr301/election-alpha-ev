import sqlite3, os

DB = r"~\OneDrive\Documents\election_arb.db"
con = sqlite3.connect(DB)
cur = con.cursor()

print("=== TABLES ===")
for (t,) in cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
    try:
        n = cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    except Exception as e:
        n = f"ERR {e}"
    print(f"  {t}: {n} rows")

print("\n=== historical_quotes ===")
print("total:", cur.execute("SELECT COUNT(*) FROM historical_quotes").fetchone()[0])
print("null race_id:", cur.execute("SELECT COUNT(*) FROM historical_quotes WHERE race_id IS NULL").fetchone()[0])
print("non-null race_id:", cur.execute("SELECT COUNT(*) FROM historical_quotes WHERE race_id IS NOT NULL").fetchone()[0])
print("platforms:", cur.execute("SELECT platform, COUNT(*) FROM historical_quotes GROUP BY platform").fetchall())

print("\n=== race_outcomes ===")
print("total:", cur.execute("SELECT COUNT(*) FROM race_outcomes").fetchone()[0])
print("by cycle:", cur.execute("SELECT cycle, COUNT(*) FROM race_outcomes GROUP BY cycle ORDER BY cycle").fetchall())
cols = [r[1] for r in cur.execute("PRAGMA table_info(race_outcomes)")]
print("cols:", cols)

print("\n=== market_contracts ===")
print("total:", cur.execute("SELECT COUNT(*) FROM market_contracts").fetchone()[0])
mccols = [r[1] for r in cur.execute("PRAGMA table_info(market_contracts)")]
print("cols:", mccols)
print("is_inverted vals:", cur.execute("SELECT is_inverted, COUNT(*) FROM market_contracts GROUP BY is_inverted").fetchall())

# CANONICAL resolved-with-history: races that have BOTH an outcome AND pre-election non-null-race_id quotes
print("\n=== CANONICAL RESOLVED MARKETS (history + outcome, as_of < election_date) ===")
q = """
SELECT ro.cycle, COUNT(DISTINCT ro.race_id) AS n_races
FROM race_outcomes ro
WHERE EXISTS (
  SELECT 1 FROM historical_quotes hq
  WHERE hq.race_id = ro.race_id
    AND hq.race_id IS NOT NULL
    AND hq.as_of < ro.election_date
)
GROUP BY ro.cycle ORDER BY ro.cycle
"""
rows = cur.execute(q).fetchall()
total = 0
for cyc, n in rows:
    print(f"  cycle {cyc}: {n} races")
    total += n
print("TOTAL canonical resolved races (with pre-election history):", total)

# Also: distinct race_id with any non-null quotes that have an outcome
q2 = """
SELECT COUNT(DISTINCT ro.race_id)
FROM race_outcomes ro
JOIN historical_quotes hq ON hq.race_id = ro.race_id
WHERE hq.race_id IS NOT NULL
"""
print("\ndistinct races w/ outcome AND any non-null quote:", cur.execute(q2).fetchone()[0])

# canonical winner-resolving contract count per race via market_contracts
print("\n=== market_contracts join to resolved races ===")
q3 = """
SELECT COUNT(DISTINCT mc.race_id)
FROM market_contracts mc
JOIN race_outcomes ro ON ro.race_id = mc.race_id
"""
try:
    print("races in market_contracts w/ outcome:", cur.execute(q3).fetchone()[0])
except Exception as e:
    print("ERR:", e)

con.close()
