"""
oc_dune.py -- COLLECTOR B (DUNE cross-source) for resolved Polymarket ELECTION markets.

GOAL: Use the Dune Analytics API to pull Polymarket on-chain trade/fill tables as an
INDEPENDENT cross-check + gap-fill vs Collector A (Goldsky subgraph + data-api). Emit the
SAME normalized per-fill schema, keyed on (condition_id, token_id, block_ts, tx) so it
joins cleanly to Collector A's onchain fills and (on condition_id) to the finegrain /
unifier tables. Output: oc_dune.parquet (this dir only).

NORMALIZED PER-FILL SCHEMA (shared with Collector A onchain fills; see backfill.py):
  source        str    'dune'  (provenance: which collector/source produced this row)
  condition_id  str    Polymarket conditionId (0x...) -> joins to census/unifier.
  token_id      str    ERC1155 positionId (CLOB tokenId) of the outcome side held.
  outcome       str    Outcome label of token_id ('Yes'/'No'/candidate), if known.
  side          str    'BUY' | 'SELL' of token_id (direction-normalized).
  price         float  Implied price of token_id in [0,1] = usdc / shares.
  shares        float  Outcome-token amount (human, /1e6).
  usdc          float  USDC.e notional (human, /1e6).
  block_ts      int    Block timestamp (unix s) = the clock.
  tx            str    Transaction hash.
  maker         str    Maker address (NA if not provided by source).
  taker         str    Taker address (NA if not provided by source).
  fee_usd       float  Taker fee in USD via ../fees.py polymarket_fee (politics + gas).
  pre_resolution bool  block_ts < closedTime (the integrity / no-leak gate).

DUNE STATUS (probed 2026-06-05): api.dune.com requires X-Dune-API-Key. With no key and
with a bogus key the API returns HTTP 401 {"error":"invalid API Key"}. No keyless public
CSV/export path is reachable (dune.com query CSV -> 404 HTML; core-api -> 403). A free key
requires interactive browser signup (email verification), which cannot be completed
autonomously in this environment. Therefore this run reports Dune UNAVAILABLE and writes a
schema-correct EMPTY parquet (no fabrication, no silent source substitution).

IF a key becomes available: set env DUNE_API_KEY (or pass --key) and re-run. The full pull
+ normalize + cross-check logic below activates automatically. The canonical Polymarket
trade table on Dune is the community `polymarket_polygon.OrderFilled` decoded-events table
(a.k.a. `polymarket.trades` in some materializations) -- the SAME CTF Exchange OrderFilled
logs Collector A reads from the subgraph, so Dune is a true independent decode of identical
on-chain events (cross-check), not a richer source.
"""
import os, sys, json, time, argparse
import requests
requests.packages.urllib3.disable_warnings()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # historical/ for fees.py
try:
    from fees import polymarket_fee
except Exception:
    polymarket_fee = None

import pandas as pd

GAMMA = "https://gamma-api.polymarket.com"
DUNE_BASE = "https://api.dune.com/api/v1"

# Normalized column order (shared with Collector A onchain fills).
COLS = ["source", "condition_id", "token_id", "outcome", "side", "price", "shares",
        "usdc", "block_ts", "tx", "maker", "taker", "fee_usd", "pre_resolution"]
DTYPES = {
    "source": "string", "condition_id": "string", "token_id": "string",
    "outcome": "string", "side": "string", "price": "float64", "shares": "float64",
    "usdc": "float64", "block_ts": "int64", "tx": "string", "maker": "string",
    "taker": "string", "fee_usd": "float64", "pre_resolution": "boolean",
}

S = requests.Session(); S.verify = False
S.headers.update({"User-Agent": "oc-dune-collector/1.0"})


# ---------------------------------------------------------------------------
# Dune availability + (key-gated) pull
# ---------------------------------------------------------------------------
def dune_check(api_key):
    """Return (available: bool, detail: str). Probes the auth boundary honestly."""
    if not api_key:
        # Confirm the 401 boundary so the report is evidence-backed.
        try:
            r = S.get(f"{DUNE_BASE}/query/1/results", timeout=20)
            return False, f"no DUNE_API_KEY; api.dune.com/query/1/results -> HTTP {r.status_code} {r.text[:80]!r}"
        except Exception as e:
            return False, f"no DUNE_API_KEY and probe failed: {e}"
    # With a key, verify it authenticates against a cheap endpoint.
    try:
        r = S.get(f"{DUNE_BASE}/query/1/results", headers={"X-Dune-API-Key": api_key}, timeout=25)
        if r.status_code == 401:
            return False, f"DUNE_API_KEY present but rejected (401 {r.text[:80]!r})"
        return True, f"DUNE_API_KEY accepted (probe HTTP {r.status_code})"
    except Exception as e:
        return False, f"DUNE_API_KEY present but probe errored: {e}"


def dune_run_query(api_key, query_id, params=None, poll_s=3, max_wait=600):
    """Execute a saved Dune query and return its result rows. Key-gated."""
    h = {"X-Dune-API-Key": api_key}
    body = {"query_parameters": params} if params else {}
    r = S.post(f"{DUNE_BASE}/query/{query_id}/execute", headers=h, json=body, timeout=40)
    r.raise_for_status()
    exec_id = r.json()["execution_id"]
    t0 = time.time()
    while time.time() - t0 < max_wait:
        st = S.get(f"{DUNE_BASE}/execution/{exec_id}/status", headers=h, timeout=30).json()
        state = st.get("state")
        if state == "QUERY_STATE_COMPLETED":
            break
        if state in ("QUERY_STATE_FAILED", "QUERY_STATE_CANCELLED"):
            raise RuntimeError(f"Dune query {query_id} {state}: {st}")
        time.sleep(poll_s)
    res = S.get(f"{DUNE_BASE}/execution/{exec_id}/results", headers=h, timeout=60).json()
    return res.get("result", {}).get("rows", [])


def gamma_resolved_label(condition_id, cache={}):
    """closedTime (resolution clock) + outcome labels for the pre-resolution gate."""
    if condition_id in cache:
        return cache[condition_id]
    try:
        r = S.get(f"{GAMMA}/markets", params={"condition_ids": condition_id}, timeout=20)
        arr = r.json()
        m = arr[0] if isinstance(arr, list) and arr else None
    except Exception:
        m = None
    info = {"closed_ts": None, "tokens": None, "outcomes": None}
    if m:
        ct = m.get("closedTime")
        if ct:
            try:
                info["closed_ts"] = int(time.mktime(time.strptime(ct[:19], "%Y-%m-%d %H:%M:%S")))
            except Exception:
                pass
        for k, dst in (("clobTokenIds", "tokens"), ("outcomes", "outcomes")):
            v = m.get(k)
            if isinstance(v, str):
                try: v = json.loads(v)
                except Exception: v = None
            info[dst] = v
    cache[condition_id] = info
    return info


def normalize_dune_rows(rows):
    """Map Dune Polymarket OrderFilled rows -> the shared normalized schema.

    Dune's decoded `polymarket_polygon.OrderFilled` table exposes (column names vary by
    materialization): evt_tx_hash, evt_block_time, maker, taker, makerAssetId, takerAssetId,
    makerAmountFilled, takerAmountFilled, fee. Same legs as the subgraph: assetId '0' = USDC.e.
    """
    out = []
    for ev in rows:
        def g(*names):
            for n in names:
                if n in ev and ev[n] is not None:
                    return ev[n]
            return None
        tx = g("evt_tx_hash", "transactionHash", "tx_hash")
        bt = g("evt_block_time", "block_time", "timestamp")
        if isinstance(bt, str):
            try:
                bt = int(time.mktime(time.strptime(bt[:19], "%Y-%m-%d %H:%M:%S")))
            except Exception:
                bt = None
        mk = str(g("makerAssetId", "maker_asset_id") or "")
        tk = str(g("takerAssetId", "taker_asset_id") or "")
        mA = int(g("makerAmountFilled", "maker_amount_filled") or 0)
        tA = int(g("takerAmountFilled", "taker_amount_filled") or 0)
        cond = g("condition_id", "conditionId")
        # Identify outcome leg (nonzero assetId) and direction.
        if mk == "0":
            usdc, shares, side, tid = mA, tA, "BUY", tk
        elif tk == "0":
            usdc, shares, side, tid = tA, mA, "SELL", mk
        else:
            continue  # token<->token merge/split: no direct USDC price
        if shares == 0:
            continue
        price = usdc / shares
        info = gamma_resolved_label(cond) if cond else {"closed_ts": None, "tokens": None, "outcomes": None}
        outcome = None
        if info["tokens"] and info["outcomes"] and tid in [str(x) for x in info["tokens"]]:
            outcome = info["outcomes"][[str(x) for x in info["tokens"]].index(tid)]
        fee_usd = None
        if polymarket_fee is not None:
            try:
                fee_usd = polymarket_fee(price, shares / 1e6, role="taker",
                                         category="politics", include_gas=True)
            except Exception:
                fee_usd = None
        pre = None
        if bt is not None and info["closed_ts"] is not None:
            pre = bt < info["closed_ts"]
        out.append({
            "source": "dune", "condition_id": cond, "token_id": tid, "outcome": outcome,
            "side": side, "price": price, "shares": shares / 1e6, "usdc": usdc / 1e6,
            "block_ts": bt, "tx": tx, "maker": g("maker"), "taker": g("taker"),
            "fee_usd": fee_usd, "pre_resolution": pre,
        })
    return out


def empty_frame():
    df = pd.DataFrame({c: pd.Series(dtype=DTYPES[c]) for c in COLS})
    return df


def write_parquet(df, path):
    # enforce column order + dtypes
    for c in COLS:
        if c not in df.columns:
            df[c] = pd.Series(dtype=DTYPES[c])
    df = df[COLS]
    for c, t in DTYPES.items():
        try:
            df[c] = df[c].astype(t)
        except Exception:
            pass
    df.to_parquet(path, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.environ.get("DUNE_API_KEY"))
    ap.add_argument("--query-id", default=os.environ.get("DUNE_QUERY_ID"),
                    help="Saved Dune query id returning Polymarket OrderFilled rows for "
                         "resolved election conditionIds (with query params if needed).")
    ap.add_argument("--out", default=os.path.join(HERE, "oc_dune.parquet"))
    args = ap.parse_args()

    status = {"collector": "B-dune", "ts": int(time.time()),
              "out": args.out, "rows": 0, "available": False, "detail": "", "fills": 0,
              "markets": 0, "races": 0}

    ok, detail = dune_check(args.key)
    status["available"] = ok
    status["detail"] = detail
    print(f"[oc_dune] Dune available={ok} :: {detail}")

    df = empty_frame()
    if ok and args.query_id:
        try:
            rows = dune_run_query(args.key, args.query_id)
            print(f"[oc_dune] Dune query {args.query_id} returned {len(rows)} raw rows")
            norm = normalize_dune_rows(rows)
            df = pd.DataFrame(norm) if norm else empty_frame()
            status["fills"] = len(df)
        except Exception as e:
            status["detail"] += f" | PULL ERROR: {e}"
            print(f"[oc_dune] pull error: {e}")
    elif ok and not args.query_id:
        status["detail"] += " | key OK but no --query-id / DUNE_QUERY_ID given; nothing to pull."
        print("[oc_dune] key OK but no query id supplied; writing empty schema-correct parquet.")
    else:
        print("[oc_dune] Dune UNAVAILABLE -> writing empty schema-correct parquet (no fabrication).")

    df = write_parquet(df, args.out)
    status["rows"] = int(len(df))
    if len(df):
        status["markets"] = int(df["condition_id"].nunique())
    with open(os.path.join(HERE, "oc_dune_status.json"), "w") as f:
        json.dump(status, f, indent=2)
    print(f"[oc_dune] wrote {args.out} rows={len(df)} cols={list(df.columns)}")
    print(f"[oc_dune] status -> {json.dumps(status)}")


if __name__ == "__main__":
    main()
