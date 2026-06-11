"""Memory-safe streaming merge of pm_orderfills parts -> pm_orderfills_l2.parquet.
The in-process concat of ~60M rows OOM'd; do it incrementally with pyarrow
ParquetWriter and dedupe per-part on (fill_id, asset) within each part (the
fill_id+asset key is unique per part since each part is one token's fills, and
cross-part dup is impossible because asset differs per part)."""
import glob, os, json
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(ROOT, "data", "_pm_orderfills_parts")
OUT = os.path.join(ROOT, "data", "pm_orderfills_l2.parquet")

parts = sorted(glob.glob(os.path.join(PARTS, "tok_*.parquet")))
print(f"merging {len(parts)} parts")

writer = None
FIXED_SCHEMA = [None]
n_rows = 0
n_parts_ok = 0
# accumulate stats without holding all rows
cat_fills = defaultdict(int)
cat_mkts = defaultdict(set)
resolved_mkts = set()
all_mkts = set()
all_assets = set()
asset_sides = defaultdict(set)
side_counts = defaultdict(int)
price_samples = []  # politics price reservoir

for i, p in enumerate(parts):
    try:
        df = pd.read_parquet(p)
    except Exception as e:
        print("skip", p, e)
        continue
    if df.empty:
        continue
    df = df.drop_duplicates(subset=["fill_id", "asset"])
    # enforce stable dtypes to avoid schema drift (volume int vs float, etc.)
    for c in ["conditionId","asset","tokenId","side","outcome","question",
              "category","source","tx","fill_id"]:
        if c in df: df[c] = df[c].astype("string")
    for c in ["price","size","size_usdc","volume","fee"]:
        if c in df: df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df["ts"] = pd.to_numeric(df["ts"], errors="coerce").astype("int64")
    df["outcome_won"] = pd.to_numeric(df["outcome_won"], errors="coerce").astype("float64")
    COLS = ["conditionId","asset","tokenId","price","size","size_usdc","side",
            "ts","outcome","outcome_won","question","category","volume","source",
            "tx","fill_id","fee"]
    df = df.reindex(columns=COLS)
    if FIXED_SCHEMA[0] is None:
        FIXED_SCHEMA[0] = pa.schema([
            ("conditionId", pa.string()), ("asset", pa.string()),
            ("tokenId", pa.string()), ("price", pa.float64()),
            ("size", pa.float64()), ("size_usdc", pa.float64()),
            ("side", pa.string()), ("ts", pa.int64()),
            ("outcome", pa.string()), ("outcome_won", pa.float64()),
            ("question", pa.string()), ("category", pa.string()),
            ("volume", pa.float64()), ("source", pa.string()),
            ("tx", pa.string()), ("fill_id", pa.string()), ("fee", pa.float64()),
        ])
    tbl = pa.Table.from_pandas(df, schema=FIXED_SCHEMA[0], preserve_index=False)
    if writer is None:
        writer = pq.ParquetWriter(OUT, FIXED_SCHEMA[0])
    writer.write_table(tbl)
    n_rows += len(df)
    n_parts_ok += 1
    # stats
    for cat, sub in df.groupby("category"):
        cat_fills[cat] += len(sub)
        cat_mkts[cat].update(sub["conditionId"].unique())
    all_mkts.update(df["conditionId"].unique())
    all_assets.update(df["asset"].unique())
    rsub = df[df["outcome_won"].notna()]
    resolved_mkts.update(rsub["conditionId"].unique())
    for a, ss in df.groupby("asset")["side"]:
        asset_sides[a].update(ss.unique())
    for s, c in df["side"].value_counts().items():
        side_counts[s] += int(c)
    if (df["category"] == "politics").any() and len(price_samples) < 200000:
        price_samples.extend(df.loc[df["category"] == "politics", "price"].tolist()[:500])
    if (i + 1) % 1000 == 0:
        print(f"  {i+1}/{len(parts)} parts, {n_rows:,} rows")

if writer:
    writer.close()

two_sided = sum(1 for a, s in asset_sides.items() if len(s) >= 2)
ps = pd.Series(price_samples)
print("=" * 60)
print(f"SAVED {OUT}")
print(f"  parts merged       : {n_parts_ok}")
print(f"  total fills        : {n_rows:,}")
print(f"  distinct assets    : {len(all_assets):,}")
print(f"  distinct markets   : {len(all_mkts):,}")
print(f"  distinct RESOLVED  : {len(resolved_mkts):,}")
print(f"  side counts        : {dict(side_counts)}")
print(f"  two-sided assets   : {two_sided:,}/{len(all_assets):,} "
      f"(have BOTH buy&sell executed fills)")
print(f"  politics price p01/p50/p99 : "
      f"{ps.quantile([.01,.5,.99]).round(3).tolist() if len(ps) else 'n/a'}")
print("  by category:")
for cat in cat_fills:
    print(f"     {str(cat):12s} fills={cat_fills[cat]:>10,} mkts={len(cat_mkts[cat])}")

summary = {
    "out": OUT, "total_fills": int(n_rows),
    "distinct_assets": len(all_assets), "distinct_markets": len(all_mkts),
    "distinct_resolved_markets": len(resolved_mkts),
    "side_counts": {k: int(v) for k, v in side_counts.items()},
    "two_sided_assets": int(two_sided),
    "by_category": {str(k): {"fills": int(cat_fills[k]), "markets": len(cat_mkts[k])}
                    for k in cat_fills},
}
json.dump(summary, open(os.path.join(ROOT, "data", "_pm_orderfills_summary.json"), "w"), indent=2)
print("wrote data/_pm_orderfills_summary.json")
