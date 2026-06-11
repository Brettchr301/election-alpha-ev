"""
pm-goldsky-orderfills : acquire REAL executed Polymarket order-fill events (L2)
from the public no-auth Goldsky orderbook subgraph.

These are achievable / executed prices (NOT settled last_price).

Pipeline:
  1. Build a token->market map (conditionId, tokenId/asset, outcome label,
     outcome_won, question, category, volume) from:
       - historical/onchain/_election_markets.json (81 resolved political mkts)
       - Gamma API enumeration of resolved political markets (tag-based) + a
         cross-domain liquid sample (sports / econ / crypto) for transfer tests.
  2. For each token, page orderFilledEvents from Goldsky (where makerAssetId OR
     takerAssetId == token). Each event = one executed fill.
  3. Normalize: price = USDC/shares, size = shares, side from which leg is the
     token (collateral assetId == "0"). Attach outcome + outcome_won.
  4. Save data/pm_orderfills_l2.parquet (resumable per-token parts).

NO fabrication. Every count comes from a live query.
"""
import os, sys, json, time, glob
import requests
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
PARTS = os.path.join(DATA, "_pm_orderfills_parts")
os.makedirs(PARTS, exist_ok=True)
OUT = os.path.join(DATA, "pm_orderfills_l2.parquet")
MAPOUT = os.path.join(DATA, "_pm_orderfills_tokenmap.json")
LOG = os.path.join(DATA, "_pm_orderfills_run.log")

SG = "https://api.goldsky.com/api/public/project_cl6mb8i9h0003e201j6li0diw/subgraphs/orderbook-subgraph/prod/gn"
GAMMA = "https://gamma-api.polymarket.com/markets"

S = requests.Session()
S.headers.update({"content-type": "application/json"})
COLLATERAL = "0"  # USDC collateral assetId in CTF Exchange OrderFilled

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def backoff_post(url, payload, tries=6):
    for i in range(tries):
        try:
            r = S.post(url, json=payload, timeout=60)
            if r.status_code == 200:
                j = r.json()
                if "errors" in j:
                    raise RuntimeError(str(j["errors"])[:300])
                return j
            if r.status_code in (429, 502, 503, 504):
                time.sleep(2 ** i)
                continue
            r.raise_for_status()
        except Exception as e:
            if i == tries - 1:
                raise
            time.sleep(1.5 ** i)
    raise RuntimeError("exhausted retries")

def backoff_get(url, params, tries=6):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 502, 503, 504):
                time.sleep(2 ** i); continue
            r.raise_for_status()
        except Exception as e:
            if i == tries - 1:
                raise
            time.sleep(1.5 ** i)
    raise RuntimeError("exhausted retries")

# ---------------------------------------------------------------------------
# 1. token -> market map
# ---------------------------------------------------------------------------
def add_market(tokmap, conditionId, tokenIds, outcomes, outcomePrices,
               question, category, vol, source):
    if not tokenIds:
        return
    try:
        prices = [float(x) for x in outcomePrices] if outcomePrices else []
    except Exception:
        prices = []
    for i, tid in enumerate(tokenIds):
        tid = str(tid)
        out_label = outcomes[i] if outcomes and i < len(outcomes) else None
        won = None
        if prices and i < len(prices):
            won = 1 if prices[i] >= 0.5 else 0
        tokmap[tid] = {
            "conditionId": conditionId,
            "tokenId": tid,
            "outcome": out_label,
            "outcome_won": won,
            "question": question,
            "category": category,
            "volume": vol,
            "source": source,
        }

def build_token_map():
    tokmap = {}
    # (a) existing resolved political markets file
    elec = os.path.join(ROOT, "historical/onchain/_election_markets.json")
    if os.path.exists(elec):
        for m in json.load(open(elec)):
            add_market(tokmap, m.get("conditionId"), m.get("tokenIds"),
                       m.get("outcomes"), m.get("outcomePrices"),
                       m.get("question"), "politics", m.get("vol"),
                       "election_markets_json")
    log(f"tokenmap after _election_markets.json: {len(tokmap)} tokens")

    # (b) Gamma enumeration: resolved political + cross-domain liquid sample.
    # tag_id approach is unreliable; instead pull top-volume CLOSED markets and
    # classify by question/tag text. Page by volume desc.
    def gamma_pull(params, cap, label):
        got = 0; offset = 0; pulled = 0
        while pulled < cap:
            p = dict(params); p["limit"] = 100; p["offset"] = offset
            try:
                j = backoff_get(GAMMA, p)
            except Exception as e:
                log(f"  gamma {label} offset={offset} ERR {e}")
                break
            if not j:
                break
            for m in j:
                tids = m.get("clobTokenIds")
                if isinstance(tids, str):
                    try: tids = json.loads(tids)
                    except Exception: tids = None
                outs = m.get("outcomes")
                if isinstance(outs, str):
                    try: outs = json.loads(outs)
                    except Exception: outs = None
                ops = m.get("outcomePrices")
                if isinstance(ops, str):
                    try: ops = json.loads(ops)
                    except Exception: ops = None
                if not tids:
                    continue
                add_market(tokmap, m.get("conditionId"), tids, outs, ops,
                           m.get("question"), label, m.get("volumeNum"),
                           f"gamma_{label}")
                got += 1
            pulled += len(j)
            offset += len(j)
            if len(j) < 100:
                break
        log(f"  gamma {label}: scanned {pulled}, added markets {got}")

    # politics: tag_id 2 is "Politics" on Gamma; also use related_tags
    gamma_pull({"closed": "true", "order": "volumeNum", "ascending": "false",
                "tag_id": 2, "related_tags": "true"}, cap=3000, label="politics")
    # cross-domain liquid samples for transfer tests
    gamma_pull({"closed": "true", "order": "volumeNum", "ascending": "false",
                "tag_id": 1, "related_tags": "true"}, cap=800, label="sports")
    gamma_pull({"closed": "true", "order": "volumeNum", "ascending": "false",
                "tag_id": 21, "related_tags": "true"}, cap=600, label="crypto")

    json.dump(tokmap, open(MAPOUT, "w"))
    log(f"tokenmap TOTAL: {len(tokmap)} tokens across "
        f"{len(set(v['conditionId'] for v in tokmap.values()))} conditionIds")
    return tokmap

# ---------------------------------------------------------------------------
# 2. pull orderFilledEvents per token
# ---------------------------------------------------------------------------
FIELDS = ("id transactionHash timestamp maker taker makerAssetId takerAssetId "
          "makerAmountFilled takerAmountFilled fee")

def fills_for_token(token_id, page=1000, max_rows=20000):
    tid = str(token_id)
    rows = {}
    capped = False
    for field in ("makerAssetId", "takerAssetId"):
        cur = "0"
        while len(rows) < max_rows:
            q = (f'{{ orderFilledEvents(first:{page}, orderBy:timestamp, '
                 f'orderDirection:asc, where:{{ {field}:"{tid}", '
                 f'timestamp_gt:"{cur}" }}){{ {FIELDS} }} }}')
            j = backoff_post(SG, {"query": q})
            evs = j["data"]["orderFilledEvents"]
            if not evs:
                break
            for e in evs:
                rows[e["id"]] = e
            cur = evs[-1]["timestamp"]
            if len(evs) < page:
                break
        else:
            capped = True
    return list(rows.values()), capped

def normalize_fill(e, tid, meta):
    """price (USDC per share), size (shares), side for the *token* leg."""
    tid = str(tid)
    mk_a = str(e["makerAssetId"]); tk_a = str(e["takerAssetId"])
    mk_amt = int(e["makerAmountFilled"]); tk_amt = int(e["takerAmountFilled"])
    # CTF: one leg is collateral (assetId "0"), other is the outcome token.
    # amounts are in 1e6 (USDC 6dp) and shares (1e6). price = usdc/shares.
    if mk_a == COLLATERAL and tk_a == tid:
        # maker gave USDC, received `tid` shares -> taker SOLD the token to maker
        usdc = mk_amt; shares = tk_amt; side = "SELL"
    elif tk_a == COLLATERAL and mk_a == tid:
        # maker gave `tid` shares, received USDC -> taker BOUGHT the token
        usdc = tk_amt; shares = mk_amt; side = "BUY"
    else:
        # token-vs-token (neg-risk conversion) or non-matching; skip price
        return None
    if shares == 0:
        return None
    price = (usdc / 1e6) / (shares / 1e6)  # = usdc/shares
    if not (0.0 < price < 1.0001):
        return None
    return {
        "conditionId": meta["conditionId"],
        "asset": tid,
        "tokenId": tid,
        "price": round(price, 6),
        "size": shares / 1e6,
        "size_usdc": usdc / 1e6,
        "side": side,
        "ts": int(e["timestamp"]),
        "outcome": meta["outcome"],
        "outcome_won": meta["outcome_won"],
        "question": meta["question"],
        "category": meta["category"],
        "volume": meta["volume"],
        "source": meta["source"],
        "tx": e["transactionHash"],
        "fill_id": e["id"],
        "fee": int(e["fee"]) / 1e6,
    }

def part_path(tid):
    return os.path.join(PARTS, f"tok_{tid[:24]}.parquet")

from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

def process_token(tid, meta, done):
    pp = part_path(tid)
    if os.path.basename(pp) in done and os.path.exists(pp):
        return ("skip", tid, 0)
    try:
        evs, capped = fills_for_token(tid)
    except Exception as e:
        return ("err", tid, str(e)[:120])
    recs = []
    for e in evs:
        r = normalize_fill(e, tid, meta)
        if r:
            recs.append(r)
    if recs:
        pd.DataFrame(recs).to_parquet(pp, index=False)
    return ("ok", tid, len(recs))

def main():
    t0 = time.time()
    tokmap = build_token_map()
    tokens = list(tokmap.keys())
    # politics first (core question), then cross-domain; within each, vol desc
    catrank = {"politics": 0, "sports": 1, "crypto": 2}
    tokens.sort(key=lambda t: (catrank.get(tokmap[t].get("category"), 9),
                               -(tokmap[t].get("volume") or 0)))
    log(f"pulling fills for {len(tokens)} tokens "
        f"(politics-first, vol-sorted, max_rows=20k, 8 threads)")

    done = set()
    for p in glob.glob(os.path.join(PARTS, "tok_*.parquet")):
        done.add(os.path.basename(p))

    n_done = 0; n_fills_total = 0; n_ok = 0; n_err = 0
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(process_token, tid, tokmap[tid], done): tid
                for tid in tokens}
        for i, fut in enumerate(as_completed(futs)):
            status, tid, val = fut.result()
            with lock:
                n_done += 1
                if status == "ok":
                    n_ok += 1; n_fills_total += val
                elif status == "err":
                    n_err += 1
                if n_done % 100 == 0:
                    cat = tokmap[tid].get("category")
                    log(f"  {n_done}/{len(tokens)} done | ok={n_ok} "
                        f"err={n_err} fills={n_fills_total:,} "
                        f"(last {cat} {str(val)[:40]})")

    # merge parts
    frames = []
    for p in glob.glob(os.path.join(PARTS, "tok_*.parquet")):
        try:
            frames.append(pd.read_parquet(p))
        except Exception:
            pass
    if frames:
        full = pd.concat(frames, ignore_index=True)
        full = full.drop_duplicates(subset=["fill_id", "asset"])
        full.to_parquet(OUT, index=False)
        log("=" * 60)
        log(f"SAVED {OUT}")
        log(f"  total fills      : {len(full):,}")
        log(f"  distinct assets  : {full['asset'].nunique()}")
        log(f"  distinct markets : {full['conditionId'].nunique()}")
        resolved = full[full['outcome_won'].notna()]
        log(f"  fills w/ resolution : {len(resolved):,}")
        log(f"  distinct resolved markets : {resolved['conditionId'].nunique()}")
        log(f"  by category:")
        for cat, sub in full.groupby('category'):
            log(f"     {cat:14s} fills={len(sub):>8,} mkts={sub['conditionId'].nunique()}")
        log(f"  elapsed {time.time()-t0:.0f}s")
    else:
        log("NO FILLS WRITTEN")

if __name__ == "__main__":
    main()
