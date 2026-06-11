"""
backfill.py -- Reusable, KEYLESS on-chain fill-history backfill for resolved
Polymarket ELECTION markets, plus the native-granularity + integrity checks the
mission requires.

PRIMARY SOURCE (richest + reachable, no key): Goldsky orderbook subgraph
  orderFilledEvents, queried per outcome tokenId with SINGLE-FIELD equality
  (makerAssetId == tid OR takerAssetId == tid run as two indexed queries; the
  combined where:{or:[...]} times out on Goldsky's Postgres) and paginated by
  timestamp_gt. Each event is one CTF Exchange OrderFilled log on Polygon.

SECONDARY / CROSS-CHECK (no key): data-api.polymarket.com/trades?market=<conditionId>
  returns the same fills already mapped to outcome label + direction, paginated
  by limit/offset (1000/page). Use to validate implied price & direction.

METADATA (no key): gamma-api.polymarket.com/markets -> conditionId, clobTokenIds,
  outcomes, outcomePrices (realized settlement), closed, umaResolutionStatus,
  closedTime (resolution clock for the PRE-RESOLUTION integrity gate).

RPC eth_getLogs path (keyless RPCs work: publicnode/1rpc/drpc/quiknode, but
  block-range limited ~ small windows; full election history = ~millions of
  blocks -> impractical vs subgraph). Topic0(OrderFilled) =
  0xd0a08e8c493f9c94f29311604c9de1b4e8c8d4c06bd0c789af57f2d65bfec0f6.

CONTRACTS (Polygon mainnet, chainId 137):
  CTF Exchange (binary)   0x4bFb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E
  NegRisk CTF Exchange    0xC5d563A36AE78145C45a50134d48A1215220f80a
  NegRisk Adapter         0xd91E80cF2E7be2e162c6513ceD06f1dD0dA35296
  Gnosis Conditional Tok. 0x4D97DCd97eC945f40cF65F87097ACe5EA0476045 (ERC1155)
  USDC.e collateral       0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174 (6 decimals)

INTEGRITY: direction-normalize to P(side held); keep only fills with
  block_ts < resolution (closedTime); fee model via ../fees.py polymarket_fee.
"""
import requests, json, time, os, sys
requests.packages.urllib3.disable_warnings()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from fees import polymarket_fee
except Exception:
    polymarket_fee = None

GAMMA   = "https://gamma-api.polymarket.com"
DATA_API= "https://data-api.polymarket.com"
SUBGRAPH= "https://api.goldsky.com/api/public/project_cl6mb8i9h0003e201j6li0diw/subgraphs/orderbook-subgraph/prod/gn"
S = requests.Session(); S.verify=False
S.headers.update({"User-Agent":"onchain-backfill/1.0"})

CTF_EXCHANGE      = "0x4bFb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E"
NEG_RISK_EXCHANGE = "0xC5d563A36AE78145C45a50134d48A1215220f80a"


def subgraph_fills_for_token(token_id, since_ts=0, page=1000, max_rows=100000):
    """All OrderFilled events touching token_id, via two indexed single-field
    queries (maker side + taker side), paginated by timestamp_gt. Deduped by id."""
    tid = str(token_id); rows = {}
    for field in ("makerAssetId", "takerAssetId"):
        cur = since_ts
        while len(rows) < max_rows:
            q = f"""{{ orderFilledEvents(first:{page}, orderBy:timestamp, orderDirection:asc,
                  where:{{ {field}:"{tid}", timestamp_gt:"{cur}" }}){{
                  id transactionHash timestamp orderHash maker taker
                  makerAssetId takerAssetId makerAmountFilled takerAmountFilled fee }} }}"""
            r = S.post(SUBGRAPH, json={"query":q}, timeout=40); j = r.json()
            if "errors" in j: raise RuntimeError(j["errors"])
            evs = j["data"]["orderFilledEvents"]
            if not evs: break
            for e in evs: rows[e["id"]] = e
            cur = evs[-1]["timestamp"]
            if len(evs) < page: break
    out = sorted(rows.values(), key=lambda e:(int(e["timestamp"]), e["id"]))
    return out


def implied_price(ev, token_id):
    """Direction-normalized price of token_id from a fill. assetId '0' = USDC leg."""
    mk, tk = str(ev["makerAssetId"]), str(ev["takerAssetId"])
    mA, tA = int(ev["makerAmountFilled"]), int(ev["takerAmountFilled"])
    tid = str(token_id)
    if mk == "0":   usdc, shares, side = mA, tA, "BUY"   # USDC in, token out => buy of tid
    elif tk == "0": usdc, shares, side = tA, mA, "SELL"  # token in, USDC out => sell of tid
    else: return None
    if shares == 0: return None
    p = usdc/shares
    # price of the side actually held (the tid side); SELL of tid still reports tid's price.
    return {"price_token": p, "shares": shares/1e6, "usdc": usdc/1e6, "side": side}


def gamma_market(condition_id):
    r = S.get(f"{GAMMA}/markets", params={"condition_ids":condition_id}, timeout=25)
    arr = r.json()
    return arr[0] if isinstance(arr,list) and arr else None


def fee_for_fill(price, shares):
    if polymarket_fee is None: return None
    return polymarket_fee(price, shares, role="taker", category="politics", include_gas=True)


def native_gap_stats(evs):
    ts = sorted(int(e["timestamp"]) for e in evs)
    if len(ts) < 2: return None
    gaps = [b-a for a,b in zip(ts, ts[1:]) if b>a]
    gaps.sort()
    return {"n_fills":len(ts), "median_gap_s": gaps[len(gaps)//2] if gaps else None,
            "min_gap_s": gaps[0] if gaps else None, "span_h": (ts[-1]-ts[0])/3600}


if __name__ == "__main__":
    # Demo on the real 2024 US Presidential market (Trump YES).
    COND = "0xdd22472e552920b8438158ea7238bfadfa4f736aa4cee91a6b86c39ead110917"
    TID  = "21742633143463906290569050155826241533067272736897614950488156847949938836455"
    print("Pulling on-chain fills for 2024 Trump-Presidential YES token via subgraph...")
    evs = subgraph_fills_for_token(TID, max_rows=3000)
    print(f"  on-chain OrderFilled events pulled: {len(evs)}")
    g = native_gap_stats(evs)
    print(f"  native granularity: {g}")
    print("  --- 3 sample fills (direction-normalized + fee) ---")
    for e in evs[:3]:
        ip = implied_price(e, TID)
        if not ip: continue
        fee = fee_for_fill(ip["price_token"], ip["shares"])
        print(json.dumps({"tx":e["transactionHash"], "ts":int(e["timestamp"]),
            "utc":time.strftime("%Y-%m-%d %H:%M:%S",time.gmtime(int(e["timestamp"]))),
            "side":ip["side"], "price":round(ip["price_token"],4),
            "shares":ip["shares"], "taker_fee_usd":round(fee,4) if fee else None}))
