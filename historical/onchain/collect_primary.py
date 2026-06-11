"""
collect_primary.py -- COLLECTOR A (primary on-chain source) for resolved
Polymarket ELECTION markets.

Pulls the FULL per-fill (OrderFilled) trade history straight from the chain
(Goldsky orderbook subgraph = indexed CTF Exchange OrderFilled logs on Polygon),
maps every fill to (race_key, outcome side, election_date) using Gamma metadata
(conditionId / clobTokenIds / outcomes) + on-chain resolution (outcomePrices),
normalizes, and writes ONE parquet:

  ./historical/onchain/oc_primary.parquet

Normalized schema (one row per fill, per outcome-token leg):
  market_uid     -- gamma market id (stable per market)
  conditionId    -- 0x... CTF condition id (joins to finegrain snapshot tables)
  tokenId        -- ERC1155 positionId (the outcome token this fill priced)
  race_key       -- normalized race identifier (event slug, lowercased)
  election_date  -- ISO date of the race (event/market endDate)
  block_ts       -- native Polygon block timestamp (unix seconds) = the clock
  price          -- implied price of tokenId in [0,1]  (USDC/shares)
  size_usdc      -- notional USDC.e of the fill (6-dec normalized)
  outcome        -- the outcome label this tokenId represents (e.g. "Yes"/candidate)
  -- plus provenance / integrity columns:
  tx, side (BUY/SELL of tokenId), shares, fee_usd_taker,
  outcome_won (realized settlement of this tokenId: 1/0/None),
  resolved_ts (closedTime unix), pre_resolution (block_ts < resolved_ts)

KEYLESS. Sources: Gamma (metadata), Goldsky subgraph (fills). data-api is the
secondary cross-check (see probe_pipeline.py) -- this collector trusts the chain.

Run:
  python collect_primary.py                 # default: top-N markets by volume
  python collect_primary.py --max-markets 80 --min-volume 200000
  python collect_primary.py --max-markets 0 # 0 = ALL resolved election markets
"""
import requests, json, os, sys, time, argparse, math
import pandas as pd
requests.packages.urllib3.disable_warnings()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # historical/ for fees.py
try:
    from fees import polymarket_fee
except Exception:
    polymarket_fee = None

GAMMA    = "https://gamma-api.polymarket.com"
SUBGRAPH = "https://api.goldsky.com/api/public/project_cl6mb8i9h0003e201j6li0diw/subgraphs/orderbook-subgraph/prod/gn"
OUT_PARQUET = os.path.join(HERE, "oc_primary.parquet")

S = requests.Session(); S.verify = False
S.headers.update({"User-Agent": "oc-collector-primary/1.0"})

# Tags that scope to election races (Gamma 'tag' filter paginates cleanly,
# unlike the global /markets offset which 500s past ~2000).
ELECTION_TAGS = ["elections", "us-election", "election", "presidential-election"]
# Keyword backstop so we keep only genuine race markets out of the broad tags.
RACE_KW = ("presiden", "senate", "governor", "election", "win the", "nominee",
           "electoral", "house of representatives", "parliament", "prime minister",
           "mayor", "chancellor", "win ", "primary", "caucus", "seats", "control of")


def _to_list(v):
    if isinstance(v, list):
        return v
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return None
    return None


def enumerate_resolved_election_markets(max_markets, min_volume):
    """Paginate the election tags (closed=true, vol desc), dedupe by conditionId,
    keep resolved markets that have a conditionId + clobTokenIds + a real race kw."""
    by_cond = {}
    for tag in ELECTION_TAGS:
        off = 0
        empty_pages = 0
        while True:
            try:
                r = S.get(f"{GAMMA}/markets", params={
                    "closed": "true", "limit": 100, "offset": off,
                    "tag": tag, "order": "volumeNum", "ascending": "false",
                }, timeout=35)
            except Exception as e:
                print(f"  [enum] tag={tag} off={off} EXC {e}"); break
            if r.status_code != 200:
                break
            arr = r.json()
            if not arr:
                empty_pages += 1
                if empty_pages >= 1:
                    break
            empty_pages = 0
            for m in arr:
                cond = m.get("conditionId")
                cti = _to_list(m.get("clobTokenIds"))
                if not cond or not cti:
                    continue
                q = (m.get("question") or "").lower()
                ev_titles = " ".join((e.get("title") or "") for e in (m.get("events") or [])).lower()
                if not (any(k in q for k in RACE_KW) or any(k in ev_titles for k in RACE_KW)):
                    continue
                vol = m.get("volumeNum") or 0
                try:
                    vol = float(vol)
                except Exception:
                    vol = 0.0
                if vol < min_volume:
                    continue
                # keep the richest record we have seen for this conditionId
                prev = by_cond.get(cond)
                if prev is None or vol > prev["_vol"]:
                    m["_vol"] = vol
                    by_cond[cond] = m
            off += 100
            if off > 12000:  # hard safety
                break
    picks = sorted(by_cond.values(), key=lambda m: m["_vol"], reverse=True)
    if max_markets and max_markets > 0:
        picks = picks[:max_markets]
    return picks


def parse_market(m):
    cti = _to_list(m.get("clobTokenIds")) or []
    outs = _to_list(m.get("outcomes")) or []
    prices = _to_list(m.get("outcomePrices")) or []
    # race_key: prefer the parent event slug (groups all candidate legs of a race),
    # fall back to market slug.
    events = m.get("events") or []
    race_key = None
    election_date = None
    if events:
        race_key = (events[0].get("slug") or "").lower() or None
        election_date = events[0].get("endDate") or events[0].get("closedTime")
    if not race_key:
        race_key = (m.get("slug") or "").lower() or m.get("conditionId")
    if not election_date:
        election_date = m.get("endDate") or m.get("closedTime")
    # election_date -> ISO date string
    edate = None
    if election_date:
        edate = str(election_date)[:10]
    return {
        "market_uid": str(m.get("id")),
        "conditionId": m.get("conditionId"),
        "question": m.get("question"),
        "race_key": race_key,
        "election_date": edate,
        "tokenIds": cti,             # aligned to outcomes
        "outcomes": outs,            # ["Yes","No"] or candidate names
        "outcomePrices": prices,     # realized settlement post-resolution
        "closedTime": m.get("closedTime"),
        "volume": m.get("_vol"),
    }


def _closed_ts(closedTime):
    """Gamma closedTime like '2024-11-06 15:17:41+00' -> unix seconds."""
    if not closedTime:
        return None
    s = str(closedTime).strip().replace("+00", "+0000").replace("Z", "+0000")
    for fmt in ("%Y-%m-%d %H:%M:%S%z", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M:%S"):
        try:
            import datetime
            return int(time.mktime(time.strptime(closedTime[:19], "%Y-%m-%d %H:%M:%S")) - time.timezone) \
                if fmt == "%Y-%m-%d %H:%M:%S" else int(__import__("datetime").datetime.strptime(s, fmt).timestamp())
        except Exception:
            continue
    return None


def subgraph_fills_for_token(token_id, page=1000, max_rows=500000):
    """All OrderFilled events touching token_id via two single-field indexed
    queries (maker side + taker side), paginated by timestamp_gt. Deduped by id.
    (The combined where:{or:[...]} times out on Goldsky's Postgres.)"""
    tid = str(token_id)
    rows = {}
    for field in ("makerAssetId", "takerAssetId"):
        cur = 0
        while len(rows) < max_rows:
            q = (f'{{ orderFilledEvents(first:{page}, orderBy:timestamp, orderDirection:asc,'
                 f' where:{{ {field}:"{tid}", timestamp_gt:"{cur}" }}){{'
                 f' id transactionHash timestamp maker taker'
                 f' makerAssetId takerAssetId makerAmountFilled takerAmountFilled fee }} }}')
            try:
                r = S.post(SUBGRAPH, json={"query": q}, timeout=60)
                j = r.json()
            except Exception as e:
                print(f"    [subgraph] {field} tid={tid[:10]} EXC {e}; retry once")
                time.sleep(2)
                try:
                    j = S.post(SUBGRAPH, json={"query": q}, timeout=60).json()
                except Exception as e2:
                    print(f"    [subgraph] retry failed {e2}"); break
            if "errors" in j:
                print(f"    [subgraph] errors {str(j['errors'])[:160]}"); break
            evs = j["data"]["orderFilledEvents"]
            if not evs:
                break
            for e in evs:
                rows[e["id"]] = e
            cur = evs[-1]["timestamp"]
            if len(evs) < page:
                break
    return sorted(rows.values(), key=lambda e: (int(e["timestamp"]), e["id"]))


def implied(ev, token_id):
    """Direction-normalized price/size of token_id from a fill. assetId '0' = USDC.e leg."""
    mk, tk = str(ev["makerAssetId"]), str(ev["takerAssetId"])
    mA, tA = int(ev["makerAmountFilled"]), int(ev["takerAmountFilled"])
    if mk == "0":      # USDC in -> outcome token out  => BUY of the nonzero token
        usdc, shares, side = mA, tA, "BUY"
    elif tk == "0":    # outcome token in -> USDC out  => SELL of the nonzero token
        usdc, shares, side = tA, mA, "SELL"
    else:
        return None    # token<->token (split/merge), no direct USDC price
    if shares == 0:
        return None
    return {"price": usdc / shares, "shares": shares / 1e6, "usdc": usdc / 1e6, "side": side}


def fee_taker(price, shares):
    if polymarket_fee is None:
        return None
    try:
        return float(polymarket_fee(price, shares, role="taker", category="politics", include_gas=True))
    except Exception:
        return None


def collect(max_markets, min_volume, max_rows_per_token):
    print(f"=== Enumerating resolved election markets (max={max_markets or 'ALL'}, "
          f"min_volume={min_volume}) ===")
    markets = enumerate_resolved_election_markets(max_markets, min_volume)
    print(f"  resolved election markets selected: {len(markets)}")

    all_rows = []
    market_stats = []
    for mi, m in enumerate(markets):
        pm = parse_market(m)
        resolved_ts = _closed_ts(pm["closedTime"])
        toks = pm["tokenIds"]
        outs = pm["outcomes"]
        opx = pm["outcomePrices"]
        n_market_fills = 0
        for ti, tid in enumerate(toks):
            outcome_label = outs[ti] if ti < len(outs) else f"outcome{ti}"
            won = None
            if ti < len(opx):
                try:
                    won = 1 if float(opx[ti]) >= 0.5 else 0
                except Exception:
                    won = None
            try:
                evs = subgraph_fills_for_token(tid, max_rows=max_rows_per_token)
            except Exception as e:
                print(f"  [{mi}] token err {e}"); evs = []
            for ev in evs:
                ip = implied(ev, tid)
                if not ip:
                    continue
                bts = int(ev["timestamp"])
                all_rows.append({
                    "market_uid": pm["market_uid"],
                    "conditionId": pm["conditionId"],
                    "tokenId": str(tid),
                    "race_key": pm["race_key"],
                    "election_date": pm["election_date"],
                    "block_ts": bts,
                    "price": ip["price"],
                    "size_usdc": ip["usdc"],
                    "outcome": outcome_label,
                    "side": ip["side"],
                    "shares": ip["shares"],
                    "fee_usd_taker": fee_taker(ip["price"], ip["shares"]),
                    "outcome_won": won,
                    "resolved_ts": resolved_ts,
                    "pre_resolution": (resolved_ts is None) or (bts < resolved_ts),
                    "tx": ev["transactionHash"],
                    "question": pm["question"],
                })
                n_market_fills += 1
        market_stats.append((pm["question"], pm["conditionId"], n_market_fills))
        if (mi + 1) % 5 == 0 or n_market_fills:
            print(f"  [{mi+1}/{len(markets)}] {str(pm['question'])[:60]!r} "
                  f"fills={n_market_fills} (running total={len(all_rows)})")
    return all_rows, market_stats


def median_inter_fill_gap(df):
    if df.empty:
        return None
    ts = df["block_ts"].sort_values().to_numpy()
    if len(ts) < 2:
        return None
    gaps = ts[1:] - ts[:-1]
    gaps = gaps[gaps >= 0]
    if len(gaps) == 0:
        return None
    import numpy as np
    return float(np.median(gaps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-markets", type=int, default=60,
                    help="0 = ALL resolved election markets (slow)")
    ap.add_argument("--min-volume", type=float, default=50000.0)
    ap.add_argument("--max-rows-per-token", type=int, default=500000)
    args = ap.parse_args()

    t0 = time.time()
    rows, mstats = collect(args.max_markets, args.min_volume, args.max_rows_per_token)
    df = pd.DataFrame(rows)
    if not df.empty:
        # dedupe: one canonical fill row per (tx, tokenId, block_ts, price, shares)
        before = len(df)
        df = df.drop_duplicates(subset=["tx", "tokenId", "block_ts", "size_usdc", "shares"]).reset_index(drop=True)
        df = df.sort_values(["conditionId", "tokenId", "block_ts"]).reset_index(drop=True)
        print(f"  deduped {before} -> {len(df)} fills")
        df.to_parquet(OUT_PARQUET, index=False)
    else:
        # still write an empty, well-typed parquet so downstream joins don't break
        df = pd.DataFrame(columns=[
            "market_uid","conditionId","tokenId","race_key","election_date","block_ts",
            "price","size_usdc","outcome","side","shares","fee_usd_taker","outcome_won",
            "resolved_ts","pre_resolution","tx","question"])
        df.to_parquet(OUT_PARQUET, index=False)

    mg = median_inter_fill_gap(df)
    n_markets = df["conditionId"].nunique() if not df.empty else 0
    n_races = df["race_key"].nunique() if not df.empty else 0
    pre = int(df["pre_resolution"].sum()) if not df.empty else 0
    print("\n================ COLLECTOR A SUMMARY ================")
    print(f"  output           : {OUT_PARQUET}")
    print(f"  total fills       : {len(df)}")
    print(f"  distinct markets  : {n_markets}  (conditionId)")
    print(f"  distinct races    : {n_races}    (race_key)")
    print(f"  pre-resolution    : {pre}  ({100*pre/len(df):.1f}%)" if len(df) else "  pre-resolution    : 0")
    print(f"  median inter-fill gap (s): {mg}")
    if not df.empty:
        print(f"  block_ts range    : {df['block_ts'].min()} .. {df['block_ts'].max()} "
              f"({time.strftime('%Y-%m-%d',time.gmtime(int(df['block_ts'].min())))} .. "
              f"{time.strftime('%Y-%m-%d',time.gmtime(int(df['block_ts'].max())))})")
        print(f"  price in [0,1]    : {((df['price']>=0)&(df['price']<=1)).mean()*100:.2f}% in-range")
    print(f"  elapsed           : {time.time()-t0:.1f}s")
    print("  top markets by fills:")
    for q, c, n in sorted(mstats, key=lambda x: x[2], reverse=True)[:8]:
        print(f"    {n:>7}  {str(q)[:64]}")


if __name__ == "__main__":
    main()
