"""
probe_pipeline.py -- ONCHAIN Polymarket fill-history probe for RESOLVED ELECTION markets.

Proves the full chain reachable end-to-end:
  Gamma (resolved election market metadata: conditionId, clobTokenIds, outcomes)
    -> tokenId  (ERC1155 positionId on Polygon CTF)
    -> Goldsky orderbook subgraph orderFilledEvents (the CTF Exchange OrderFilled log, indexed)
    -> implied price per fill, block timestamp = the clock
  Cross-check the same fills against data-api.polymarket.com/trades.

No keys required for ANY of these (Gamma, Goldsky, data-api all keyless).
RPC eth_getLogs path is documented but NOT the primary backfill (block-range limited).
"""
import requests, json, sys, time
requests.packages.urllib3.disable_warnings()

GAMMA = "https://gamma-api.polymarket.com"
DATA_API = "https://data-api.polymarket.com"
SUBGRAPH = "https://api.goldsky.com/api/public/project_cl6mb8i9h0003e201j6li0diw/subgraphs/orderbook-subgraph/prod/gn"

# Polymarket CTF Exchange contracts on Polygon (mainnet, chainId 137)
CTF_EXCHANGE      = "0x4bFb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E"  # binary CTF Exchange
NEG_RISK_EXCHANGE = "0xC5d563A36AE78145C45a50134d48A1215220f80a"  # NegRisk CTF Exchange
NEG_RISK_ADAPTER  = "0xd91E80cF2E7be2e162c6513ceD06f1dD0dA35296"
CTF_COLLATERAL    = "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174"  # USDC.e (6 decimals)
CONDITIONAL_TOKENS= "0x4D97DCd97eC945f40cF65F87097ACe5EA0476045"  # Gnosis CTF (ERC1155)

S = requests.Session(); S.verify = False
S.headers.update({"User-Agent":"onchain-probe/1.0"})


def gamma_find_resolved_election():
    """Find a resolved (closed) election market with a clean YES/NO + conditionId."""
    # Search events tagged election/politics, closed, sorted by volume.
    out = []
    for tag in ["politics", "elections", "us-election", "election"]:
        try:
            r = S.get(f"{GAMMA}/markets", params={
                "closed":"true","limit":40,"order":"volumeNum","ascending":"false",
                "tag": tag}, timeout=25)
            if r.status_code==200:
                out += r.json()
        except Exception:
            pass
    # Fallback: keyword scan over high-volume closed markets
    if not out:
        r = S.get(f"{GAMMA}/markets", params={"closed":"true","limit":200,
                  "order":"volumeNum","ascending":"false"}, timeout=30)
        out = r.json()
    kw = ("presiden","senate","governor","election","win the","democratic nominee",
          "republican nominee","electoral","house of representatives","vote")
    picks=[]
    for m in out:
        q=(m.get("question") or "").lower()
        if any(k in q for k in kw) and m.get("conditionId") and m.get("clobTokenIds"):
            picks.append(m)
    return picks


def parse_market(m):
    import ast
    cti = m.get("clobTokenIds")
    outs = m.get("outcomes")
    if isinstance(cti,str): cti = json.loads(cti)
    if isinstance(outs,str): outs = json.loads(outs)
    prices = m.get("outcomePrices")
    if isinstance(prices,str): prices = json.loads(prices)
    return {
        "question": m.get("question"),
        "conditionId": m.get("conditionId"),
        "closed": m.get("closed"),
        "closedTime": m.get("closedTime"),
        "umaResolutionStatus": m.get("umaResolutionStatus"),
        "tokenIds": cti,          # [YES_tokenId, NO_tokenId] aligned to outcomes
        "outcomes": outs,         # ["Yes","No"] or candidate names
        "outcomePrices": prices,  # realized settlement (1/0 after resolution)
        "volume": m.get("volumeNum") or m.get("volume"),
    }


def subgraph_fills_for_token(token_id, first=5):
    """Pull real OrderFilled events (on-chain CTF Exchange fills) touching this tokenId."""
    q = """
    query($t: String!, $n: Int!){
      orderFilledEvents(first:$n, orderBy:timestamp, orderDirection:desc,
        where:{ or:[ {makerAssetId:$t}, {takerAssetId:$t} ] }){
        id transactionHash timestamp orderHash maker taker
        makerAssetId takerAssetId makerAmountFilled takerAmountFilled fee
      }
    }"""
    r = S.post(SUBGRAPH, json={"query":q,"variables":{"t":str(token_id),"n":first}}, timeout=30)
    j = r.json()
    if "errors" in j:
        return {"errors": j["errors"]}
    return j["data"]["orderFilledEvents"]


def implied_price(ev, token_id):
    """USDC<->outcome-token => price in [0,1]. USDC.e has 6 decimals; outcome token has 6.
    On the CTF Exchange the two legs of a fill are (collateral, outcomeToken). assetId '0'
    is the collateral (USDC) leg; the nonzero id is the outcome token. Price = USDC/shares."""
    mk, tk = str(ev["makerAssetId"]), str(ev["takerAssetId"])
    mA, tA = int(ev["makerAmountFilled"]), int(ev["takerAmountFilled"])
    tid = str(token_id)
    # Identify which side is collateral ('0') and which is the outcome token.
    if mk=="0" and tk==tid:        # maker gave USDC, took outcome tokens (a BUY of tid)
        usdc, shares, side = mA, tA, "BUY"
    elif tk=="0" and mk==tid:      # maker gave outcome tokens, took USDC (a SELL of tid)
        usdc, shares, side = tA, mA, "SELL"
    elif mk=="0":
        usdc, shares, side = mA, tA, "BUY?"
    elif tk=="0":
        usdc, shares, side = tA, mA, "SELL?"
    else:
        return None  # token<->token (merge/split), no direct USDC price
    if shares==0: return None
    return {"price": usdc/shares, "shares": shares/1e6, "usdc": usdc/1e6, "side": side}


def main():
    print("=== STEP 1: Gamma resolved election markets ===")
    picks = gamma_find_resolved_election()
    print(f"resolved election-ish markets found via Gamma: {len(picks)}")
    if not picks:
        print("NONE FOUND"); return
    # Choose the highest-volume one that has fills on-chain.
    chosen=None; chosen_fills=None; chosen_pm=None
    for m in picks[:25]:
        pm = parse_market(m)
        if not pm["tokenIds"]: continue
        tid = pm["tokenIds"][0]
        fills = subgraph_fills_for_token(tid, first=5)
        if isinstance(fills, dict) and fills.get("errors"):
            print("subgraph error:", fills["errors"][:1]); continue
        if fills:
            chosen, chosen_fills, chosen_pm = m, fills, pm
            break
    if not chosen:
        print("No on-chain fills resolved for top picks (trying first pick metadata only).")
        chosen_pm = parse_market(picks[0])
        print(json.dumps(chosen_pm, indent=2)[:800]); return

    print("\n=== STEP 2: Chosen resolved election market (metadata) ===")
    print(f"  question     : {chosen_pm['question']}")
    print(f"  conditionId  : {chosen_pm['conditionId']}")
    print(f"  outcomes     : {chosen_pm['outcomes']}")
    print(f"  tokenIds     : {chosen_pm['tokenIds']}")
    print(f"  outcomePrices: {chosen_pm['outcomePrices']}  (realized settlement)")
    print(f"  closed/uma   : {chosen_pm['closed']} / {chosen_pm['umaResolutionStatus']}")
    print(f"  closedTime   : {chosen_pm['closedTime']}")
    print(f"  volume       : {chosen_pm['volume']}")

    tid = chosen_pm["tokenIds"][0]
    out_label = chosen_pm["outcomes"][0] if chosen_pm["outcomes"] else "outcome0"
    print(f"\n=== STEP 3: REAL on-chain fills for tokenId (outcome '{out_label}') ===")
    print(f"  tokenId = {tid}")
    for ev in chosen_fills:
        ip = implied_price(ev, tid)
        ts = int(ev["timestamp"])
        line = {
            "tx": ev["transactionHash"],
            "block_ts": ts,
            "utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ts)),
            "maker": ev["maker"], "taker": ev["taker"],
            "makerAssetId": ev["makerAssetId"][:12]+"...", "takerAssetId": ev["takerAssetId"][:12]+"...",
            "makerAmt": ev["makerAmountFilled"], "takerAmt": ev["takerAmountFilled"],
            "fee": ev["fee"],
            "implied": ip,
        }
        print(json.dumps(line))

    print("\n=== STEP 4: Cross-check data-api /trades for same conditionId ===")
    r = S.get(f"{DATA_API}/trades", params={"market":chosen_pm["conditionId"],"limit":3}, timeout=25)
    if r.status_code==200:
        for t in r.json()[:3]:
            print(json.dumps({k:t.get(k) for k in ("side","price","size","timestamp","outcome","title")}))
    else:
        print("data-api status", r.status_code, r.text[:150])

if __name__=="__main__":
    main()
