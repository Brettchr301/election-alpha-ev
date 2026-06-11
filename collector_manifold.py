"""
Manifold bet-level acquisition for RESOLVED political/election markets.

Public API (api.manifold.markets), no key. Play-money -> is_play_money=True.
Strategy:
  1. Search resolved BINARY markets across many election/political terms.
  2. Dedup by market id; keep YES/NO-resolved (drop MKT/CANCEL/ambiguous).
  3. Pull all bets per market (paginated via 'before').
  4. Emit one row per BET with market resolution outcome attached.

Honest about coverage: prints counts of markets found/kept/dropped and reasons.
Output: data/manifold_sample.parquet
"""
import requests, time, sys, json
import pandas as pd

BASE = "https://api.manifold.markets/v0"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "election-alpha-ev/manifold-dump"})

TERMS = [
    "election", "senate", "house", "president", "presidential", "governor",
    "primary", "midterm", "congress", "republican", "democrat", "GOP",
    "electoral", "vote", "ballot", "caucus", "nominee", "incumbent",
    "Trump win", "Biden win", "Harris win", "DeSantis", "election 2024",
    "election 2022", "election 2020", "swing state", "popular vote",
    "control of senate", "control of house", "win state",
]
MARKET_CAP = 200           # target unique markets
BETS_PER_MARKET_CAP = 5000  # safety cap on bets per market


def get(path, params, tries=4):
    for t in range(tries):
        try:
            r = SESSION.get(f"{BASE}{path}", params=params, timeout=40)
            if r.status_code == 429:
                wait = 2 ** t
                print(f"  429 rate-limit, sleeping {wait}s", flush=True)
                time.sleep(wait); continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if t == tries - 1:
                print(f"  ERROR {path}: {e}", flush=True)
                return None
            time.sleep(1.5 * (t + 1))
    return None


def search_resolved_binary():
    found = {}
    for term in TERMS:
        d = get("/search-markets", {
            "term": term, "filter": "resolved", "limit": 100,
            "sort": "most-popular", "contractType": "BINARY",
        })
        if not d:
            continue
        n_new = 0
        for m in d:
            mid = m.get("id")
            if mid and mid not in found:
                found[mid] = m
                n_new += 1
        print(f"  term='{term}': {len(d)} returned, {n_new} new (total {len(found)})", flush=True)
        time.sleep(0.25)
        if len(found) >= MARKET_CAP * 3:  # gather a wide pool, filter later
            print("  pool large enough, stopping search", flush=True)
            break
    return found


def fetch_bets(mid):
    bets = []
    before = None
    while len(bets) < BETS_PER_MARKET_CAP:
        params = {"contractId": mid, "limit": 1000}
        if before:
            params["before"] = before
        b = get("/bets", params)
        if not b:
            break
        bets.extend(b)
        if len(b) < 1000:
            break
        before = b[-1]["id"]
        time.sleep(0.15)
    return bets


def main():
    print("=== Manifold acquisition: resolved political/election binary markets ===", flush=True)
    pool = search_resolved_binary()
    print(f"\nPool size (unique resolved binary markets): {len(pool)}", flush=True)

    # Keep only clean YES/NO resolutions
    kept, drop_reasons = [], {}
    for mid, m in pool.items():
        res = m.get("resolution")
        if res in ("YES", "NO"):
            kept.append(m)
        else:
            drop_reasons[res] = drop_reasons.get(res, 0) + 1
    # Sort by volume desc, take top MARKET_CAP
    kept.sort(key=lambda m: m.get("volume", 0) or 0, reverse=True)
    kept = kept[:MARKET_CAP]
    print(f"Kept {len(kept)} YES/NO-resolved markets (cap {MARKET_CAP}).", flush=True)
    print(f"Dropped resolutions (not YES/NO): {drop_reasons}", flush=True)

    rows = []
    markets_with_bets = 0
    for i, m in enumerate(kept, 1):
        mid = m["id"]
        yes_label = 1 if m["resolution"] == "YES" else 0
        bets = fetch_bets(mid)
        if bets:
            markets_with_bets += 1
        for bt in bets:
            fees = bt.get("fees") or {}
            rows.append({
                "platform": "manifold",
                "is_play_money": True,
                "market_uid": mid,
                "question": m.get("question"),
                "outcome_type": m.get("outcomeType"),
                "resolution": m["resolution"],
                "yes_label": yes_label,
                "volume": m.get("volume"),
                "created_time": m.get("createdTime"),
                "close_time": m.get("closeTime"),
                "resolution_time": m.get("resolutionTime"),
                "group_slugs": ",".join(m.get("groupSlugs") or []) if m.get("groupSlugs") else None,
                # bet-level
                "bet_id": bt.get("id"),
                "user_id": bt.get("userId"),
                "bet_amount": bt.get("amount"),
                "bet_outcome": bt.get("outcome"),
                "bet_shares": bt.get("shares"),
                "prob_before": bt.get("probBefore"),
                "prob_after": bt.get("probAfter"),
                "is_filled": bt.get("isFilled"),
                "is_redemption": bt.get("isRedemption"),
                "bet_created_time": bt.get("createdTime"),
                "fee_platform": fees.get("platformFee"),
                "fee_creator": fees.get("creatorFee"),
                "fee_liquidity": fees.get("liquidityFee"),
            })
        if i % 20 == 0 or i == len(kept):
            print(f"  [{i}/{len(kept)}] markets done, {len(rows)} bets so far", flush=True)

    if not rows:
        print("NO ROWS COLLECTED", flush=True)
        sys.exit(2)

    df = pd.DataFrame(rows)
    # datetime conversions (ms epoch -> UTC)
    for c in ["created_time", "close_time", "resolution_time", "bet_created_time"]:
        df[c + "_dt"] = pd.to_datetime(df[c], unit="ms", utc=True, errors="coerce")

    out = "data/manifold_sample.parquet"
    df.to_parquet(out, index=False)
    print(f"\nWROTE {out}", flush=True)
    print(f"rows(bets)={len(df)}  unique_markets={df.market_uid.nunique()}  markets_with_bets={markets_with_bets}", flush=True)
    print(f"YES-resolved markets={df[df.yes_label==1].market_uid.nunique()}  NO={df[df.yes_label==0].market_uid.nunique()}", flush=True)
    print(f"date range bets: {df.bet_created_time_dt.min()} .. {df.bet_created_time_dt.max()}", flush=True)
    print("\nSample rows:", flush=True)
    print(df[["question","resolution","prob_before","bet_amount","bet_outcome"]].head(5).to_string(), flush=True)


if __name__ == "__main__":
    main()
