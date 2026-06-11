import sqlite3
DB = r"~\OneDrive\Documents\election_arb.db"
con = sqlite3.connect(DB)
cur = con.cursor()
print("=== TABLES ===")
tabs = [r[0] for r in cur.execute("select name from sqlite_master where type='table' order by name")]
for t in tabs:
    try:
        n = cur.execute(f"select count(*) from \"{t}\"").fetchone()[0]
    except Exception as e:
        n = f"ERR {e}"
    print(f"{t:40s} rows={n}")
print()
for t in ["historical_quotes", "market_contracts", "race_outcomes"]:
    if t in tabs:
        print(f"=== {t} schema ===")
        for r in cur.execute(f"PRAGMA table_info(\"{t}\")"):
            print("  ", r[1], r[2])
        print()
con.close()
