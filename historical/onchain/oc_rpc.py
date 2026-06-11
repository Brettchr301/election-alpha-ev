"""
oc_rpc.py -- COLLECTOR C: Polygon RPC eth_getLogs direct, on-chain completeness check.

MISSION
  Pull CTF Exchange OrderFilled event logs DIRECTLY from Polygon via JSON-RPC
  eth_getLogs (no subgraph, no data-api) for a representative set of RESOLVED
  ELECTION conditionIds, decode them locally, normalize to the shared schema, and
  VERIFY against the API/subgraph source (collector A == Goldsky orderbook subgraph
  orderFilledEvents). Quantify any fills the API sources missed (and vice-versa).

WHY RPC IS THE COMPLETENESS GROUND-TRUTH
  The subgraph and data-api are *derived indexes* of these very logs. eth_getLogs
  reads the canonical chain state. If the indexer dropped/lagged/reorg-skipped a
  fill, the raw logs still have it. So RPC is the audit oracle.

KEYLESS RPCs (probed 2026-06-05, archive logs for 2024 election blocks):
  WORKS (archive, multi-thousand-log windows):
    https://polygon.api.onfinality.io/public   <- primary (10k-block windows OK)
    https://polygon.gateway.tenderly.co        <- secondary (10k-block windows OK)
    https://polygon.drpc.org                    <- freetier, 10k-block range but result-count capped
  DOES NOT WORK for historical getLogs:
    publicnode (history pruned), 1rpc (50-block cap),
    polygon-rpc.com / ankr (now require API key, 401).

STRATEGY (makes RPC tractable over a multi-million-block election history)
  For each market we don't blind-scan all of history. We:
    1. Get the market's on-chain fill time window from the subgraph reference
       (first..last fill ts). This is the SAME window the raw logs live in; using
       it only bounds the scan, it does NOT inject subgraph fills into the RPC set.
    2. Convert ts -> block via a cached binary-search over eth_getBlockByNumber.
    3. eth_getLogs over [firstBlock, lastBlock] in CHUNKS (default 8000 blocks),
       address in {CTF Exchange, NegRisk Exchange}, topic0 = OrderFilled.
    4. Decode every log locally (ABI below). Keep only logs whose makerAssetId or
       takerAssetId == one of the market's outcome tokenIds.
    5. Normalize -> (conditionId, tokenId, outcome, side, price, shares, usdc,
       fee_usd, block, block_ts, tx, log_index, source='rpc', exchange).
  Then dedupe RPC vs subgraph on (tx, log_index)-equivalent key and report the
  symmetric-difference counts = the completeness delta.

OrderFilled ABI (CONFIRMED by decoding a live log):
  event OrderFilled(
    bytes32 orderHash  indexed,   # topic1
    address maker      indexed,   # topic2
    address taker      indexed,   # topic3
    uint256 makerAssetId,         # data word 0   (0 == USDC.e collateral leg)
    uint256 takerAssetId,         # data word 1
    uint256 makerAmountFilled,    # data word 2   (6-dec units)
    uint256 takerAmountFilled,    # data word 3   (6-dec units)
    uint256 fee )                 # data word 4
  topic0 = 0xd0a08e8c493f9c94f29311604c9de1b4e8c8d4c06bd0c789af57f2d65bfec0f6

INTEGRITY GATES (mission): direction-normalize to the held side; keep only fills
  with block_ts < closedTime (pre-resolution); fees via ../fees.py polymarket_fee;
  treat both CTF + NegRisk exchanges as the same market via conditionId.

Touches ONLY this file + oc_rpc.parquet (+ _election_markets.json / _oc_rpc_report.json
  cache it writes in this dir). Does NOT touch election-live-capture or finegrain.
"""
import requests, json, os, sys, time, bisect

requests.packages.urllib3.disable_warnings()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # historical/  -> for fees.py
try:
    from fees import polymarket_fee
except Exception as e:
    polymarket_fee = None
    print("WARN fees.py import failed:", e)

# ---- endpoints -------------------------------------------------------------
GAMMA    = "https://gamma-api.polymarket.com"
SUBGRAPH = "https://api.goldsky.com/api/public/project_cl6mb8i9h0003e201j6li0diw/subgraphs/orderbook-subgraph/prod/gn"
RPCS = [
    "https://polygon.api.onfinality.io/public",
    "https://polygon.gateway.tenderly.co",
    "https://polygon.drpc.org",
]

# ---- contracts (Polygon mainnet, chainId 137) ------------------------------
CTF_EXCHANGE      = "0x4bFb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E".lower()
NEG_RISK_EXCHANGE = "0xC5d563A36AE78145C45a50134d48A1215220f80a".lower()
EXCHANGES         = [CTF_EXCHANGE, NEG_RISK_EXCHANGE]
TOPIC0_ORDERFILLED = "0xd0a08e8c493f9c94f29311604c9de1b4e8c8d4c06bd0c789af57f2d65bfec0f6"

S = requests.Session(); S.verify = False
S.headers.update({"User-Agent": "oc-rpc-collectorC/1.0"})

CHUNK_BLOCKS = 8000        # within onfinality/tenderly's 10k tolerance, headroom for dense windows
RPC_TIMEOUT  = 45
MAX_RETRIES  = 4

# scan strategy -------------------------------------------------------------
SG_CAP = 60000             # max subgraph fills pulled per token (mega-markets are huge)
FULL_SCAN_MAX_BLOCKS = 250000   # <= this many blocks -> exhaustive full scan
N_SAMPLE_WINDOWS = 5            # for big markets: resolution-eve + (N-1) earlier windows
SAMPLE_WINDOW_BLOCKS = 9000     # size of each sampled verification window (~5h on Polygon)


# ===========================================================================
# RPC plumbing (rotate endpoints, back off, be patient)
# ===========================================================================
_rpc_idx = 0
def rpc_call(method, params, allow_rotate=True):
    """Single JSON-RPC call with endpoint rotation + exponential backoff."""
    global _rpc_idx
    last = None
    for attempt in range(MAX_RETRIES):
        url = RPCS[_rpc_idx % len(RPCS)]
        try:
            r = S.post(url, json={"jsonrpc": "2.0", "id": 1, "method": method,
                                  "params": params}, timeout=RPC_TIMEOUT)
            if r.status_code == 200:
                j = r.json()
                if "result" in j:
                    return j["result"]
                err = j.get("error", {})
                msg = (err.get("message") or "").lower()
                # range/result-too-big => signal caller to shrink (don't rotate blindly)
                if any(k in msg for k in ("range", "more than", "limited to", "too large",
                                          "exceed", "result set", "10000")):
                    raise RangeTooBig(err)
                last = err
            else:
                last = f"HTTP {r.status_code}: {r.text[:120]}"
        except RangeTooBig:
            raise
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:100]}"
        if allow_rotate:
            _rpc_idx += 1
        time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(f"rpc_call {method} failed after {MAX_RETRIES}: {last}")


class RangeTooBig(Exception):
    pass


def get_block_number():
    return int(rpc_call("eth_blockNumber", []), 16)


# block <-> timestamp via cached lookups + binary search ---------------------
_blk_ts_cache = {}
def block_ts(bn):
    if bn in _blk_ts_cache:
        return _blk_ts_cache[bn]
    b = rpc_call("eth_getBlockByNumber", [hex(bn), False])
    ts = int(b["timestamp"], 16)
    _blk_ts_cache[bn] = ts
    return ts


def block_for_ts(target_ts, lo, hi):
    """Binary-search the block whose timestamp is the last <= target_ts (bounded)."""
    lo_ts, hi_ts = block_ts(lo), block_ts(hi)
    if target_ts <= lo_ts:
        return lo
    if target_ts >= hi_ts:
        return hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        mts = block_ts(mid)
        if mts <= target_ts:
            lo = mid
        else:
            hi = mid
    return lo


# ===========================================================================
# log decode
# ===========================================================================
def decode_orderfilled(log):
    data = log["data"][2:]
    w = [int(data[i:i + 64], 16) for i in range(0, len(data), 64)]
    if len(w) < 5:
        return None
    return {
        "orderHash": log["topics"][1],
        "maker": "0x" + log["topics"][2][-40:],
        "taker": "0x" + log["topics"][3][-40:],
        "makerAssetId": w[0],
        "takerAssetId": w[1],
        "makerAmountFilled": w[2],
        "takerAmountFilled": w[3],
        "fee": w[4],
        "block": int(log["blockNumber"], 16),
        "tx": log["transactionHash"],
        "log_index": int(log["logIndex"], 16),
        "address": log["address"].lower(),
    }


def implied(dec, token_id):
    """Direction-normalize a fill to the price of token_id (the side held).
    assetId 0 is the USDC.e collateral leg. price = USDC/shares in [0,1]."""
    tid = int(token_id)
    mk, tk = dec["makerAssetId"], dec["takerAssetId"]
    mA, tA = dec["makerAmountFilled"], dec["takerAmountFilled"]
    if mk == 0 and tk == tid:        # USDC in -> tokens out: BUY of tid
        usdc, shares, side = mA, tA, "BUY"
    elif tk == 0 and mk == tid:      # tokens in -> USDC out: SELL of tid
        usdc, shares, side = tA, mA, "SELL"
    elif mk == 0:                    # USDC leg present but other token (shouldn't match tid filter)
        usdc, shares, side = mA, tA, "BUY"
    elif tk == 0:
        usdc, shares, side = tA, mA, "SELL"
    else:
        return None                  # token<->token (merge/split), no USDC price
    if shares == 0:
        return None
    return {"price": usdc / shares, "shares": shares / 1e6, "usdc": usdc / 1e6, "side": side}


def fee_usd(price, shares):
    if polymarket_fee is None:
        return None
    try:
        return polymarket_fee(price, shares, role="taker", category="politics", include_gas=True)
    except Exception:
        return None


# ===========================================================================
# subgraph reference (collector A equivalent) -- used (a) to bound the block
# scan and (b) as the comparison baseline for the completeness delta.
# ===========================================================================
def subgraph_fills_for_token(token_id, page=1000, max_rows=200000):
    tid = str(token_id); rows = {}; capped = False
    for field in ("makerAssetId", "takerAssetId"):
        cur = 0
        while len(rows) < max_rows:
            q = (f'{{ orderFilledEvents(first:{page}, orderBy:timestamp, orderDirection:asc,'
                 f' where:{{ {field}:"{tid}", timestamp_gt:"{cur}" }}){{'
                 f' id transactionHash timestamp maker taker makerAssetId takerAssetId'
                 f' makerAmountFilled takerAmountFilled fee }} }}')
            r = S.post(SUBGRAPH, json={"query": q}, timeout=40)
            j = r.json()
            if "errors" in j:
                raise RuntimeError(j["errors"])
            evs = j["data"]["orderFilledEvents"]
            if not evs:
                break
            for e in evs:
                rows[e["id"]] = e
            cur = evs[-1]["timestamp"]
            if len(evs) < page:
                break
        else:
            capped = True  # hit max_rows on this field before exhausting
    subgraph_fills_for_token.last_capped = capped
    return sorted(rows.values(), key=lambda e: (int(e["timestamp"]), e["id"]))


def subgraph_key(ev):
    """Normalize a subgraph event's id to (tx_lower, log_index) for set comparison.
    Goldsky id is typically '<txHash>0x...<logIndex>' or '<txHash>_<idx>'; we
    fall back to (tx, makerAmt, takerAmt, ts) if log_index isn't recoverable."""
    tx = ev["transactionHash"].lower()
    eid = ev["id"]
    li = None
    # common goldsky pattern: id = txhash + '0x' + hexindex, or txhash + idx
    tail = eid.lower().replace(tx, "")
    tail = tail.lstrip("0x").lstrip("_").lstrip("-")
    if tail:
        try:
            li = int(tail, 16) if tail.startswith(("0x",)) or not tail.isdigit() else int(tail)
        except Exception:
            try:
                li = int(tail)
            except Exception:
                li = None
    return (tx, li)


# ===========================================================================
# main per-market pull
# ===========================================================================
def chunked_getlogs(from_block, to_block, token_ids):
    """eth_getLogs across [from_block,to_block] in chunks, both exchanges, OrderFilled.
    Returns list of decoded+matched fill dicts (matched to token_ids)."""
    tid_set = set(int(t) for t in token_ids)
    out = []
    n_logs_total = 0
    n_chunks = 0
    b = from_block
    chunk = CHUNK_BLOCKS
    while b <= to_block:
        end = min(b + chunk - 1, to_block)
        try:
            logs = rpc_call("eth_getLogs", [{
                "address": EXCHANGES,
                "topics": [TOPIC0_ORDERFILLED],
                "fromBlock": hex(b),
                "toBlock": hex(end),
            }])
        except RangeTooBig:
            # shrink and retry this window
            if chunk <= 250:
                # split in half regardless
                pass
            chunk = max(250, chunk // 2)
            continue
        n_chunks += 1
        n_logs_total += len(logs)
        for lg in logs:
            dec = decode_orderfilled(lg)
            if not dec:
                continue
            if dec["makerAssetId"] in tid_set or dec["takerAssetId"] in tid_set:
                out.append(dec)
        b = end + 1
        # gently restore chunk size after a shrink
        if chunk < CHUNK_BLOCKS:
            chunk = min(CHUNK_BLOCKS, chunk * 2)
        time.sleep(0.15)
    return out, n_logs_total, n_chunks


def build_sample_windows(fb, lb, closed_ts, chain_head):
    """Representative verification windows for a market too large to full-scan.
    Always include the resolution-eve window (peak election-night microstructure)
    plus evenly spaced earlier windows across the market's life. Non-overlapping."""
    w = SAMPLE_WINDOW_BLOCKS
    wins = []
    # resolution-eve window: end at the block of closed_ts (or lb), back up one window
    eve_end = lb
    if closed_ts:
        try:
            eve_end = min(lb, block_for_ts(closed_ts, fb, chain_head))
        except Exception:
            eve_end = lb
    wins.append((max(fb, eve_end - w + 1), eve_end))
    # evenly spaced earlier anchors across [fb, eve_end]
    if N_SAMPLE_WINDOWS > 1 and eve_end - fb > w:
        for k in range(1, N_SAMPLE_WINDOWS):
            frac = k / N_SAMPLE_WINDOWS
            center = int(fb + frac * (eve_end - fb))
            a = max(fb, center - w // 2)
            wins.append((a, min(eve_end, a + w - 1)))
    # sort + merge overlaps
    wins.sort()
    merged = []
    for a, b in wins:
        if merged and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def process_market(mkt, chain_head):
    """Full RPC pull + normalization + per-market completeness vs subgraph."""
    cid = mkt["conditionId"]
    token_ids = [str(t) for t in mkt["tokenIds"]]
    outcomes = mkt.get("outcomes") or []
    closed_ts = parse_closed_ts(mkt.get("closedTime"))
    qshort = (mkt.get("question") or "")[:60]
    print(f"\n=== {qshort} ===")
    print(f"  conditionId {cid}  tokens {len(token_ids)}  closedTime {mkt.get('closedTime')}")

    # 1) subgraph reference fills (collector A) across all tokens
    sg_by_token = {}
    sg_all = []
    sg_capped = False
    for tid in token_ids:
        evs = subgraph_fills_for_token(tid, max_rows=SG_CAP)
        sg_capped = sg_capped or getattr(subgraph_fills_for_token, "last_capped", False)
        sg_by_token[tid] = evs
        sg_all += evs
    if not sg_all:
        print("  subgraph returned 0 fills -- skipping (no on-chain window to bound).")
        return None
    ts_all = [int(e["timestamp"]) for e in sg_all]
    first_ts, last_ts = min(ts_all), max(ts_all)
    print(f"  subgraph fills: {len(sg_all)} (capped={sg_capped})  window "
          f"{time.strftime('%Y-%m-%d', time.gmtime(first_ts))}..{time.strftime('%Y-%m-%d', time.gmtime(last_ts))}")

    # 2) ts -> block (binary search, bounded by genesis-ish lo and head)
    LO = 30000000  # well before Polymarket CTF deploy; safe lower bound
    fb = block_for_ts(first_ts - 5, LO, chain_head)
    lb = block_for_ts(last_ts + 5, LO, chain_head)
    fb = max(0, fb - 2); lb = min(chain_head, lb + 2)
    span = lb - fb
    print(f"  block window: {fb}..{lb}  ({span} blocks)")

    # 2b) decide scan windows. If span small -> FULL scan. If large -> sampled
    #     verification windows (resolution-eve peak + evenly spaced earlier
    #     windows). Each window is exhaustively scanned, so within it RPC sees
    #     100% of on-chain logs and the delta vs subgraph is honest LIKE-FOR-LIKE.
    if span <= FULL_SCAN_MAX_BLOCKS:
        scan_windows = [(fb, lb)]
        mode = "full"
    else:
        scan_windows = build_sample_windows(fb, lb, closed_ts, chain_head)
        mode = "sampled"
    scanned_blocks = sum(b - a + 1 for a, b in scan_windows)
    print(f"  scan mode: {mode}  windows={len(scan_windows)}  scanned_blocks={scanned_blocks}")

    # 3) chunked eth_getLogs (RAW chain), decode, match tokens, per window
    t0 = time.time()
    rpc_decoded = []; raw_logs = 0; n_chunks = 0
    for (wa, wb) in scan_windows:
        dec, rl, nc = chunked_getlogs(wa, wb, token_ids)
        rpc_decoded += dec; raw_logs += rl; n_chunks += nc
    print(f"  RPC: scanned {raw_logs} OrderFilled logs over {n_chunks} chunks "
          f"-> {len(rpc_decoded)} match this market ({time.time()-t0:.1f}s)")

    # 4) normalize RPC fills + per-fill block_ts (cache block timestamps)
    rows = []
    # gather unique blocks, fetch their ts once
    blocks = sorted(set(d["block"] for d in rpc_decoded))
    for bn in blocks:
        block_ts(bn)  # warm cache
    tok_to_outcome = {str(token_ids[i]): (outcomes[i] if i < len(outcomes) else f"outcome{i}")
                      for i in range(len(token_ids))}
    for d in rpc_decoded:
        # which of this market's tokens is the held side?
        tid = str(d["takerAssetId"]) if str(d["takerAssetId"]) in tok_to_outcome else str(d["makerAssetId"])
        ip = implied(d, tid)
        if not ip:
            continue
        bts = _blk_ts_cache.get(d["block"])
        pre = (closed_ts is None) or (bts is not None and bts < closed_ts)
        rows.append({
            "source": "rpc",
            "conditionId": cid,
            "question": mkt.get("question"),
            "tokenId": tid,
            "outcome": tok_to_outcome.get(tid),
            "exchange": "negrisk" if d["address"] == NEG_RISK_EXCHANGE else "ctf",
            "side": ip["side"],
            "price": round(ip["price"], 6),
            "shares": round(ip["shares"], 6),
            "usdc": round(ip["usdc"], 6),
            "fee_usd": (round(fee_usd(ip["price"], ip["shares"]), 6)
                        if fee_usd(ip["price"], ip["shares"]) is not None else None),
            "raw_fee": d["fee"] / 1e6,
            "maker": d["maker"],
            "taker": d["taker"],
            "block": d["block"],
            "block_ts": bts,
            "tx": d["tx"].lower(),
            "log_index": d["log_index"],
            "pre_resolution": pre,
            "closed_ts": closed_ts,
        })

    # 5) completeness delta vs subgraph (collector A), LIKE-FOR-LIKE within the
    #    scanned block windows. RPC only saw fills inside scan_windows, so the
    #    subgraph baseline must be restricted to the SAME block ranges (mapped to
    #    timestamp ranges) or the comparison is unfair.
    win_ts_ranges = []
    for (wa, wb) in scan_windows:
        try:
            win_ts_ranges.append((block_ts(wa), block_ts(wb)))
        except Exception:
            pass

    def in_windows_ts(ts):
        return any(lo <= ts <= hi for lo, hi in win_ts_ranges)

    sg_in_scope = [e for e in sg_all if in_windows_ts(int(e["timestamp"]))]
    rpc_tx = set(r["tx"] for r in rows)
    sg_tx  = set(e["transactionHash"].lower() for e in sg_in_scope)

    only_rpc_tx = rpc_tx - sg_tx          # txs RPC saw that subgraph missed (in-scope)
    only_sg_tx  = sg_tx - rpc_tx          # txs subgraph has that RPC didn't return
    inter_tx    = rpc_tx & sg_tx

    delta = {
        "scan_mode": mode,
        "scan_windows": len(scan_windows),
        "scanned_blocks": scanned_blocks,
        "subgraph_total_fills": len(sg_all),
        "subgraph_capped": sg_capped,
        "rpc_fills_in_windows": len(rows),
        "subgraph_fills_in_windows": len(sg_in_scope),
        "rpc_unique_tx_in_windows": len(rpc_tx),
        "subgraph_unique_tx_in_windows": len(sg_tx),
        "tx_in_both": len(inter_tx),
        "tx_only_in_rpc": len(only_rpc_tx),         # fills the API SOURCE MISSED
        "tx_only_in_subgraph": len(only_sg_tx),     # in subgraph but not RPC match
        "sample_only_rpc_tx": sorted(only_rpc_tx)[:5],
        "sample_only_sg_tx": sorted(only_sg_tx)[:5],
    }
    print(f"  DELTA[{mode}]  in-window rpc_fills={len(rows)} sg_fills={len(sg_in_scope)} | "
          f"tx both={len(inter_tx)} only_rpc={len(only_rpc_tx)} only_sg={len(only_sg_tx)}")

    # native granularity from RPC block timestamps
    bts_sorted = sorted(r["block_ts"] for r in rows if r["block_ts"] is not None)
    gaps = [b - a for a, b in zip(bts_sorted, bts_sorted[1:]) if b > a]
    gaps.sort()
    gran = {"n": len(bts_sorted),
            "median_gap_s": gaps[len(gaps)//2] if gaps else None,
            "min_gap_s": gaps[0] if gaps else None}

    return {"rows": rows, "delta": delta, "gran": gran,
            "question": mkt.get("question"), "conditionId": cid}


def parse_closed_ts(s):
    if not s:
        return None
    s = s.strip().replace("Z", "+00:00")
    # gamma gives '2024-11-06 15:17:41+00' style
    import datetime
    for fmt in ("%Y-%m-%d %H:%M:%S%z", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M:%S+00",
                "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            ss = s
            if fmt.endswith("+00") and not ss.endswith("+00"):
                continue
            dt = datetime.datetime.strptime(ss.replace("+00:00", "+0000"), fmt.replace("%z", "%z"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            return int(dt.timestamp())
        except Exception:
            continue
    # last resort: split off tz
    try:
        base = s.split("+")[0].strip()
        dt = datetime.datetime.strptime(base[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=datetime.timezone.utc)
        return int(dt.timestamp())
    except Exception:
        return None


def load_selected():
    """Pick a diverse representative set from the cached election market list."""
    path = os.path.join(HERE, "_election_markets.json")
    mkts = json.load(open(path, encoding="utf-8"))
    by_cid = {m["conditionId"]: m for m in mkts}
    want = [
        "0xdd22472e552920b8438158ea7238bfadfa4f736aa4cee91a6b86c39ead110917",  # Trump pres YES won
        "0xc6485bb7ea46",  # Harris pres (prefix match)
        "0xcd1b6b71a1",     # Trump popular vote
        "0xebddfcf7b4",     # NYC mayoral Mamdani
        "0x4037ced85e",     # Irish presidential (cross-validated in recon)
        "0xa4f51ae091",     # South Korea presidential
    ]
    selected = []
    for w in want:
        if w in by_cid:
            selected.append(by_cid[w]); continue
        # prefix match
        hit = next((m for m in mkts if m["conditionId"].startswith(w)), None)
        if hit:
            selected.append(hit)
    # de-dup by conditionId
    seen = set(); out = []
    for m in selected:
        if m["conditionId"] in seen:
            continue
        seen.add(m["conditionId"]); out.append(m)
    return out


def main():
    sel = load_selected()
    print(f"Representative resolved election markets selected: {len(sel)}")
    for m in sel:
        try:
            print("  -", m["conditionId"][:14], (m.get("question") or "")[:55].encode("ascii", "replace").decode())
        except Exception:
            print("  -", m["conditionId"][:14])

    head = get_block_number()
    print(f"Polygon chain head: {head}")

    all_rows = []
    report = {"chain_head": head, "rpcs": RPCS, "chunk_blocks": CHUNK_BLOCKS,
              "markets": []}
    for m in sel:
        try:
            res = process_market(m, head)
        except Exception as e:
            print(f"  ERROR on {m['conditionId'][:14]}: {type(e).__name__}: {e}")
            report["markets"].append({"conditionId": m["conditionId"],
                                      "error": f"{type(e).__name__}: {e}"})
            continue
        if not res:
            continue
        all_rows += res["rows"]
        report["markets"].append({
            "conditionId": res["conditionId"],
            "question": res["question"],
            "delta": res["delta"],
            "granularity": res["gran"],
        })

    # write parquet (normalized schema)
    try:
        import pandas as pd
        df = pd.DataFrame(all_rows)
        out_path = os.path.join(HERE, "oc_rpc.parquet")
        df.to_parquet(out_path, index=False)
        print(f"\nWROTE {out_path}  rows={len(df)}")
    except Exception as e:
        print("parquet write failed:", e)
        out_path = None

    # aggregate completeness
    md = [mr["delta"] for mr in report["markets"] if "delta" in mr]
    agg = {
        "markets_ok": len(md),
        "total_rpc_fills_in_windows": sum(d.get("rpc_fills_in_windows", 0) for d in md),
        "total_subgraph_fills_in_windows": sum(d.get("subgraph_fills_in_windows", 0) for d in md),
        "total_tx_in_both": sum(d.get("tx_in_both", 0) for d in md),
        "total_tx_only_in_rpc": sum(d.get("tx_only_in_rpc", 0) for d in md),
        "total_tx_only_in_subgraph": sum(d.get("tx_only_in_subgraph", 0) for d in md),
        "total_parquet_rows": len(all_rows),
    }
    report["aggregate"] = agg
    json.dump(report, open(os.path.join(HERE, "_oc_rpc_report.json"), "w"), indent=2)
    print("\n=== AGGREGATE COMPLETENESS ===")
    print(json.dumps(agg, indent=2))
    print("report -> _oc_rpc_report.json")


if __name__ == "__main__":
    main()
