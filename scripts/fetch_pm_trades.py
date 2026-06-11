"""
Acquire trade-level fills from the Polymarket Data API (public, no auth).

Endpoint: GET https://data-api.polymarket.com/trades
  params: market=<conditionId>, limit (<=1000), offset
  returns: list of fills with side/price/size/timestamp/conditionId/asset(tokenId)/outcome/transactionHash

Selects a CAPPED sample (~40) of resolved political markets whose conditionIds we
already have on hand (historical/resolved_markets_expanded.parquet venue_market_id,
plus the 3 high-volume presidential markets in historical/onchain/oc_primary.parquet),
paginates all fills per market with polite rate limiting, and saves to
data/pm_trades_sample.parquet.

Honest by design: prints per-market fill counts, HTTP errors, and rate-limit events.
Degrades gracefully (partial is fine).
"""
import time
import sys
import pandas as pd
import requests

ROOT = "."
OUT = f"{ROOT}/data/pm_trades_sample.parquet"
URL = "https://data-api.polymarket.com/trades"
PAGE = 1000
MARKET_CAP = 40
SLEEP = 1.2          # ~3000/hr ceiling; stays well under ~1000/hr per-market burst
MAX_PAGES = 60       # safety: <=60k fills per market
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "election-alpha-ev-research/1.0"})


def select_markets():
    """Return list of (conditionId, meta-dict) capped to MARKET_CAP."""
    chosen = []
    seen = set()

    # 1) Known high-volume presidential / inauguration markets (onchain panel)
    try:
        oc = pd.read_parquet(f"{ROOT}/historical/onchain/oc_primary.parquet")
        for _, r in oc.drop_duplicates("conditionId").iterrows():
            cid = str(r["conditionId"])
            if cid.startswith("0x") and cid not in seen:
                seen.add(cid)
                chosen.append((cid, {
                    "market_uid": str(r.get("market_uid", "")),
                    "office": "president",
                    "state": None,
                    "election_date": str(r.get("election_date", "")),
                    "question": str(r.get("question", "")),
                    "source_panel": "oc_primary",
                }))
    except Exception as e:
        print(f"[warn] oc_primary load failed: {e}", file=sys.stderr)

    # 2) Resolved political markets from the expanded panel (conditionId = venue_market_id)
    try:
        ex = pd.read_parquet(f"{ROOT}/historical/resolved_markets_expanded.parquet")
        pm = ex[ex["platform"].astype(str).str.contains("poly", case=False, na=False)].copy()
        pm = pm[pm["venue_market_id"].astype(str).str.startswith("0x")]
        mk = pm.drop_duplicates("venue_market_id")
        # Prefer recent elections (2024 -> 2025) which carry meaningful trade volume.
        mk = mk.sort_values("election_date", ascending=False)
        for _, r in mk.iterrows():
            cid = str(r["venue_market_id"])
            if cid in seen:
                continue
            seen.add(cid)
            chosen.append((cid, {
                "market_uid": str(r.get("market_uid", "")),
                "office": r.get("office"),
                "state": r.get("state"),
                "election_date": str(r.get("election_date", "")),
                "question": "",
                "source_panel": "resolved_expanded",
            }))
            if len(chosen) >= MARKET_CAP:
                break
    except Exception as e:
        print(f"[warn] resolved_expanded load failed: {e}", file=sys.stderr)

    return chosen[:MARKET_CAP]


def fetch_market(cid):
    """Paginate all fills for one conditionId. Returns (list_of_fills, status_str)."""
    rows = []
    offset = 0
    for page in range(MAX_PAGES):
        for attempt in range(4):
            try:
                resp = SESSION.get(URL, params={"market": cid, "limit": PAGE, "offset": offset}, timeout=40)
            except requests.RequestException as e:
                print(f"    [net] {cid[:10]} offset={offset} err={e}; retry", file=sys.stderr)
                time.sleep(3 * (attempt + 1))
                continue
            if resp.status_code == 429:
                print(f"    [429] rate-limited on {cid[:10]} offset={offset}; backoff", file=sys.stderr)
                time.sleep(20 * (attempt + 1))
                continue
            if resp.status_code != 200:
                return rows, f"http_{resp.status_code}@offset{offset}"
            break
        else:
            return rows, f"retries_exhausted@offset{offset}"

        try:
            batch = resp.json()
        except Exception as e:
            return rows, f"json_err@offset{offset}:{e}"
        if not isinstance(batch, list) or len(batch) == 0:
            break
        rows.extend(batch)
        if len(batch) < PAGE:
            break
        offset += PAGE
        time.sleep(SLEEP)
    return rows, "ok"


def main():
    markets = select_markets()
    print(f"Selected {len(markets)} markets to pull (cap={MARKET_CAP}).")
    all_rows = []
    summary = []
    for i, (cid, meta) in enumerate(markets, 1):
        t0 = time.time()
        fills, status = fetch_market(cid)
        dt = time.time() - t0
        for f in fills:
            f["_market_uid"] = meta["market_uid"]
            f["_office"] = meta["office"]
            f["_state"] = meta["state"]
            f["_election_date"] = meta["election_date"]
            f["_source_panel"] = meta["source_panel"]
        all_rows.extend(fills)
        summary.append({"conditionId": cid, "fills": len(fills), "status": status,
                        "office": meta["office"], "secs": round(dt, 1)})
        print(f"[{i}/{len(markets)}] {cid[:14]}.. office={meta['office']!s:<10} "
              f"fills={len(fills):>6} status={status} ({dt:.1f}s)")
        time.sleep(SLEEP)

    if not all_rows:
        print("NO FILLS ACQUIRED.")
        return 0, summary

    df = pd.DataFrame(all_rows)
    # Normalize types; keep raw columns too.
    for c in ("price", "size"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df["block_dt"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df.to_parquet(OUT, index=False)
    print(f"\nSaved {len(df):,} fills across {df['conditionId'].nunique()} markets -> {OUT}")
    print(f"Columns: {list(df.columns)}")
    return len(df), summary


if __name__ == "__main__":
    n, summ = main()
    print("\n=== SUMMARY ===")
    sdf = pd.DataFrame(summ)
    if len(sdf):
        print(sdf.to_string())
        print(f"\nmarkets_with_fills={int((sdf['fills']>0).sum())}/{len(sdf)}  "
              f"total_fills={int(sdf['fills'].sum())}  "
              f"nonok_statuses={sdf[sdf['status']!='ok']['status'].tolist()}")
