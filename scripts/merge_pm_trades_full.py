"""Merge data/_pm_trades_full_parts/part_*.parquet -> data/pm_trades_full.parquet
and print honest coverage stats (fills, distinct markets, distinct resolved races,
markets with >=50 fills, truncation count)."""
import glob
import pandas as pd

ROOT = "."
PARTS = sorted(glob.glob(f"{ROOT}/data/_pm_trades_full_parts/part_*.parquet"))
OUT = f"{ROOT}/data/pm_trades_full.parquet"


def main():
    if not PARTS:
        print("no parts yet")
        return
    frames = []
    for p in PARTS:
        try:
            frames.append(pd.read_parquet(p))
        except Exception as e:
            print(f"[warn] {p}: {e}")
    df = pd.concat(frames, ignore_index=True)
    for c in ("price", "size"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df["block_dt"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    # dedup identical fills (same market re-pulled across runs)
    key = [c for c in ("conditionId", "transactionHash", "asset", "side", "price", "size", "timestamp") if c in df.columns]
    before = len(df)
    df = df.drop_duplicates(subset=key)
    df.to_parquet(OUT, index=False)

    n_mkt = df["conditionId"].nunique()
    fpm = df.groupby("conditionId").size()
    n_ge50 = int((fpm >= 50).sum())
    n_races = df["_race_group_id"].nunique() if "_race_group_id" in df.columns else None
    races_ge50 = None
    if "_race_group_id" in df.columns:
        mk_ge50 = set(fpm[fpm >= 50].index)
        races_ge50 = df[df["conditionId"].isin(mk_ge50)]["_race_group_id"].nunique()
    n_trunc = df.loc[df["_truncated"] == True, "conditionId"].nunique() if "_truncated" in df.columns else 0

    print(f"rows={len(df):,} (deduped from {before:,})")
    print(f"distinct_markets={n_mkt:,}")
    print(f"distinct_resolved_races={n_races}")
    print(f"markets_with_>=50_fills={n_ge50:,}")
    print(f"resolved_races_with_a_>=50fill_market={races_ge50}")
    print(f"markets_truncated_at_4000={n_trunc}")
    if "block_dt" in df.columns:
        print(f"date_range={df['block_dt'].min()} .. {df['block_dt'].max()}")
    # bid/ask reconstructability proxy: fills give achievable two-sided prices via BUY vs SELL
    if "side" in df.columns:
        sc = df["side"].value_counts().to_dict()
        print(f"side_counts={sc}")
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
