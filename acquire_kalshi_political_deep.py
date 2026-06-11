#!/usr/bin/env python
"""
ACQUISITION: kalshi-political-deep
Enumerate ALL settled Kalshi POLITICAL/ELECTIONS series (not just the 21 hardcoded
in acquire_kalshi_hist.py) via the public /series catalog, then pull per-fill trades
(+ 1-min candles) for every settled historical market.

GOAL: maximize INDEPENDENT resolved units (race-clusters) to fix the underpowered
audit classes (event_driven, microstructure_OFI, cross_venue_lead_lag).

NO AUTH. Public historical tier. Honest counts only; partial/blocked logged with reason.

PHASES (resumable via on-disk state):
  discover -> list political/elections series -> /historical/markets per series
              -> collect settled markets (result in yes/no). State: _deep_markets.json
  trades   -> per market: /historical/trades paginated (cursor, 1000/page) to
              _deep_trade_parts/<ticker>.parquet (skip done)
  candles  -> per market: /historical/markets/{t}/candlesticks 1-min, last LOOKBACK_DAYS
              to _deep_candle_parts/<ticker>.parquet (skip done)
  merge    -> fold parts into data/kalshi_political_deep.parquet, write report json

Usage:
  python acquire_kalshi_political_deep.py discover
  python acquire_kalshi_political_deep.py trades
  python acquire_kalshi_political_deep.py candles
  python acquire_kalshi_political_deep.py merge
  python acquire_kalshi_political_deep.py all      # discover->trades->candles->merge
"""
from __future__ import annotations
import requests, sys, time, json, io
from pathlib import Path
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE   = Path(r".")
OUT    = HERE / "data" / "kalshi_political_deep.parquet"
EXISTING = HERE / "data" / "kalshi_hist_sample.parquet"  # 152 already-pulled markets
STATE  = HERE / "data" / "_deep_markets.json"
TR_PARTS = HERE / "data" / "_deep_trade_parts"
CA_PARTS = HERE / "data" / "_deep_candle_parts"
REPORT = HERE / "data" / "kalshi_political_deep_report.json"
LOG    = HERE / "data" / "_deep_acquire.log"
TR_PARTS.mkdir(parents=True, exist_ok=True)
CA_PARTS.mkdir(parents=True, exist_ok=True)

EXT = "https://external-api.kalshi.com/trade-api/v2"
S = requests.Session(); S.headers.update({"User-Agent": "election-alpha-research/1.0"})

POL_CATS = {"Politics", "Elections"}
LOOKBACK_DAYS = 7  # final price-discovery window for 1-min candles

_logf = open(LOG, "a", encoding="utf-8")
def log(*a):
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    _logf.write(m + "\n"); _logf.flush()

def get(url, params=None, tries=5):
    last = None
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 429:
                wait = 2.0 * (i + 1); last = "429"; time.sleep(wait); continue
            return r
        except Exception as e:
            last = str(e); time.sleep(1.2 * (i + 1))
    return None

def f(x):
    try: return float(x)
    except Exception: return None


def discover():
    log("=" * 70); log("DISCOVER: enumerate political/elections series + settled markets")
    r = get(EXT + "/series")
    ser = r.json().get("series", []) if (r and r.ok) else []
    pol = [s for s in ser if s.get("category") in POL_CATS]
    log(f"series total={len(ser)} political/elections={len(pol)}")

    # existing markets to flag (we still pull them under the new file too if missing,
    # but mark which are NEW vs already in kalshi_hist_sample)
    existing_mk = set()
    if EXISTING.exists():
        ex = pd.read_parquet(EXISTING, columns=["market_ticker"])
        existing_mk = set(ex["market_ticker"].dropna().unique())
    log(f"existing markets in kalshi_hist_sample: {len(existing_mk)}")

    markets = {}
    series_with_data = 0
    cutoff = get(EXT + "/historical/cutoff")
    cutoff = cutoff.json() if (cutoff and cutoff.ok) else {}
    log("cutoff:", json.dumps(cutoff))

    # RESUME: load any partial checkpoint so a killed run doesn't lose progress
    scanned = set()
    if STATE.exists():
        prev = json.loads(STATE.read_text(encoding="utf-8"))
        for m in prev.get("markets", []):
            markets[m["market_ticker"]] = m
        scanned = set(prev.get("scanned_series", []))
        series_with_data = prev.get("series_with_settled_data", 0)
        log(f"RESUME: loaded {len(markets)} markets, {len(scanned)} series already scanned")

    def checkpoint(done_flag, i, npol):
        recs = list(markets.values())
        STATE.write_text(json.dumps({
            "ts": pd.Timestamp.utcnow().isoformat(),
            "done": done_flag,
            "n_political_series": npol,
            "series_scanned": i,
            "series_with_settled_data": series_with_data,
            "n_settled_markets": len(recs),
            "n_new_markets": sum(1 for m in recs if m.get("is_new")),
            "cutoff": cutoff,
            "scanned_series": sorted(scanned),
            "markets": recs,
        }, indent=2), encoding="utf-8")

    for i, s in enumerate(pol):
        tk = s["ticker"]
        if tk in scanned:
            continue
        # paginate markets within series (cursor) up to a few pages
        cur = None; got = 0; pages = 0
        while pages < 5:
            params = {"series_ticker": tk, "limit": 1000}
            if cur: params["cursor"] = cur
            rm = get(EXT + "/historical/markets", params=params)
            if not (rm and rm.ok):
                break
            jj = rm.json()
            mks = jj.get("markets", [])
            for m in mks:
                if m.get("result") in ("yes", "no"):
                    mt = m.get("ticker")
                    if mt and mt not in markets:
                        markets[mt] = {
                            "series_ticker": tk,
                            "category": s.get("category"),
                            "market_ticker": mt,
                            "question": m.get("title") or m.get("subtitle") or "",
                            "result": m.get("result"),
                            "open_time": m.get("open_time"),
                            "close_time": m.get("close_time"),
                            "is_new": mt not in existing_mk,
                        }
                        got += 1
            cur = jj.get("cursor")
            pages += 1
            if not cur or not mks:
                break
        if got:
            series_with_data += 1
        scanned.add(tk)
        if (i + 1) % 100 == 0:
            log(f"  ...{i+1}/{len(pol)} series scanned; settled markets so far={len(markets)} (series_with_data={series_with_data})")
            checkpoint(False, i + 1, len(pol))

    recs = list(markets.values())
    n_new = sum(1 for m in recs if m["is_new"])
    log(f"DISCOVER done: settled markets={len(recs)} NEW(not in hist_sample)={n_new} series_with_data={series_with_data}")
    checkpoint(True, len(pol), len(pol))
    return recs


def load_markets():
    if not STATE.exists():
        return discover()
    st = json.loads(STATE.read_text(encoding="utf-8"))
    if not st.get("done"):
        log("state not marked done -> resuming discover")
        return discover()
    return st["markets"]


def fetch_trades():
    markets = load_markets()
    done = {p.stem for p in TR_PARTS.glob("*.parquet")}
    todo = [m for m in markets if m["market_ticker"] not in done]
    log(f"TRADES: markets={len(markets)} done={len(done)} todo={len(todo)}")
    t0 = time.time()
    for k, m in enumerate(todo):
        mt = m["market_ticker"]
        rows = []; cur = None; pages = 0
        while pages < 200:  # 200*1000 = 200k fills/market hard cap
            params = {"ticker": mt, "limit": 1000}
            if cur: params["cursor"] = cur
            rt = get(EXT + "/historical/trades", params=params)
            if not (rt and rt.ok):
                break
            jj = rt.json()
            trades = jj.get("trades", [])
            for t in trades:
                rows.append({
                    "rec_type": "trade", "platform": "kalshi", "is_play_money": False,
                    "series_ticker": m["series_ticker"], "category": m["category"],
                    "market_ticker": mt, "question": m["question"],
                    "as_of": pd.to_datetime(t.get("created_time"), errors="coerce", utc=True),
                    "close_time": pd.to_datetime(m["close_time"], errors="coerce", utc=True),
                    "open_time": pd.to_datetime(m["open_time"], errors="coerce", utc=True),
                    "result": m["result"], "yes_label": 1 if m["result"] == "yes" else 0,
                    "yes_price": f(t.get("yes_price_dollars")),
                    "no_price": f(t.get("no_price_dollars")),
                    "count": f(t.get("count_fp")),
                    "taker_side": t.get("taker_side"),
                    "taker_outcome_side": t.get("taker_outcome_side"),
                    "is_block_trade": t.get("is_block_trade"),
                    "trade_id": t.get("trade_id"),
                })
            cur = jj.get("cursor")
            pages += 1
            if not cur or not trades:
                break
        # write part (even empty -> mark done with sentinel so we skip next run)
        df = pd.DataFrame(rows)
        if df.empty:
            df = pd.DataFrame([{"rec_type": "trade", "market_ticker": mt, "as_of": pd.NaT,
                                "_empty": True}])
        df.to_parquet(TR_PARTS / f"{mt}.parquet", index=False)
        if (k + 1) % 25 == 0 or (k + 1) == len(todo):
            rate = (k + 1) / max(time.time() - t0, 1e-6)
            log(f"  trades {k+1}/{len(todo)} (last {mt} fills={len(rows)}) {rate:.1f} mk/s")
    log("TRADES done")


def fetch_candles(only_with_trades=False):
    markets = load_markets()
    done = {p.stem for p in CA_PARTS.glob("*.parquet")}
    if only_with_trades:
        # restrict to markets that already have a non-empty trade part: these are
        # the liquid/active markets where any microstructure edge could exist, and
        # bounding candles to their active window keeps the 1-min fetch tractable.
        have = set()
        for p in TR_PARTS.glob("*.parquet"):
            try:
                d = pd.read_parquet(p, columns=["as_of"])
                if d["as_of"].notna().any():
                    have.add(p.stem)
            except Exception:
                pass
        markets = [m for m in markets if m["market_ticker"] in have]
        log(f"CANDLES: restricted to {len(markets)} markets with trade data")
    todo = [m for m in markets if m["market_ticker"] not in done]
    log(f"CANDLES: markets={len(markets)} done={len(done)} todo={len(todo)}")
    WIN = 500 * 60
    # use trade windows if available to bound candle fetch to active period
    t0 = time.time()
    for k, m in enumerate(todo):
        mt = m["market_ticker"]
        close_dt = pd.to_datetime(m["close_time"], errors="coerce", utc=True)
        open_dt = pd.to_datetime(m["open_time"], errors="coerce", utc=True)
        # determine last-trade time from trade part if present
        last_trade = None; first_trade = None
        tp = TR_PARTS / f"{mt}.parquet"
        if tp.exists():
            try:
                td = pd.read_parquet(tp, columns=["as_of"])
                td = td["as_of"].dropna()
                if len(td):
                    last_trade = td.max(); first_trade = td.min()
            except Exception:
                pass
        end_dt = close_dt
        if last_trade is not None and pd.notna(close_dt):
            end_dt = min(close_dt, last_trade + pd.Timedelta(hours=1))
        elif last_trade is not None:
            end_dt = last_trade + pd.Timedelta(hours=1)
        if pd.isna(end_dt):
            CA_PARTS.joinpath(f"{mt}.parquet").write_bytes(
                pd.DataFrame([{"_empty": True, "market_ticker": mt}]).to_parquet(index=False) or b"")
            continue
        floor_candidates = [d for d in [open_dt, first_trade] if d is not None and pd.notna(d)]
        floor_dt = max(floor_candidates) if floor_candidates else end_dt - pd.Timedelta(days=LOOKBACK_DAYS)
        start_dt = max(floor_dt, end_dt - pd.Timedelta(days=LOOKBACK_DAYS))
        open_ts = int(start_dt.timestamp()); close_ts = int(end_dt.timestamp())
        rows = []; curts = open_ts; chunks = 0
        while curts < close_ts and chunks < 120:
            cc = get(EXT + f"/historical/markets/{mt}/candlesticks",
                     params={"start_ts": curts, "end_ts": min(curts + WIN, close_ts),
                             "period_interval": 1})
            if cc and cc.ok:
                for c in cc.json().get("candlesticks", []):
                    ts = pd.to_datetime(c.get("end_period_ts"), unit="s", utc=True)
                    if pd.isna(ts) or (pd.notna(close_dt) and ts >= close_dt):
                        continue
                    px = c.get("price", {}) or {}; yb = c.get("yes_bid", {}) or {}; ya = c.get("yes_ask", {}) or {}
                    rows.append({
                        "rec_type": "candle", "platform": "kalshi", "is_play_money": False,
                        "series_ticker": m["series_ticker"], "category": m["category"],
                        "market_ticker": mt, "question": m["question"],
                        "as_of": ts, "close_time": close_dt, "open_time": open_dt,
                        "result": m["result"], "yes_label": 1 if m["result"] == "yes" else 0,
                        "yes_price": f(px.get("close")), "yes_bid": f(yb.get("close")),
                        "yes_ask": f(ya.get("close")),
                        "volume": f(c.get("volume")), "open_interest": f(c.get("open_interest")),
                    })
            curts += WIN; chunks += 1
        df = pd.DataFrame(rows)
        if df.empty:
            df = pd.DataFrame([{"rec_type": "candle", "market_ticker": mt, "as_of": pd.NaT,
                                "_empty": True}])
        df.to_parquet(CA_PARTS / f"{mt}.parquet", index=False)
        if (k + 1) % 25 == 0 or (k + 1) == len(todo):
            rate = (k + 1) / max(time.time() - t0, 1e-6)
            log(f"  candles {k+1}/{len(todo)} (last {mt} rows={len(rows)}) {rate:.1f} mk/s")
    log("CANDLES done")


def merge():
    log("MERGE: folding parts -> kalshi_political_deep.parquet")
    frames = []
    for p in TR_PARTS.glob("*.parquet"):
        try:
            d = pd.read_parquet(p)
            if "_empty" in d.columns:
                d = d[d.get("_empty") != True]
            if not d.empty:
                frames.append(d)
        except Exception as e:
            log("  [warn] read fail", p.name, e)
    for p in CA_PARTS.glob("*.parquet"):
        try:
            d = pd.read_parquet(p)
            if "_empty" in d.columns:
                d = d[d.get("_empty") != True]
            if not d.empty:
                frames.append(d)
        except Exception as e:
            log("  [warn] read fail", p.name, e)
    if not frames:
        log("MERGE: no data"); return
    df = pd.concat(frames, ignore_index=True)
    if "_empty" in df.columns:
        df = df.drop(columns=["_empty"])
    df.to_parquet(OUT, index=False)

    # report
    markets = load_markets()
    n_markets_disk = df["market_ticker"].nunique()
    trades = df[df["rec_type"] == "trade"]
    candles = df[df["rec_type"] == "candle"]
    new_mk = {m["market_ticker"] for m in markets if m.get("is_new")}
    # race-cluster proxy: distinct series_ticker = race family; market = resolved unit
    rep = {
        "ts": pd.Timestamp.utcnow().isoformat(),
        "out_file": str(OUT),
        "total_rows": int(len(df)),
        "trade_rows": int(len(trades)),
        "candle_rows": int(len(candles)),
        "unique_markets_with_data": int(n_markets_disk),
        "unique_series_clusters": int(df["series_ticker"].nunique()),
        "settled_markets_discovered": len(markets),
        "new_markets_vs_hist_sample": len(new_mk),
        "markets_with_trade_data": int(trades["market_ticker"].nunique()),
        "markets_with_candle_data": int(candles["market_ticker"].nunique()),
        "candle_coverage_pct": round(100 * candles["market_ticker"].nunique() / max(n_markets_disk, 1), 1),
        "earliest_as_of": str(df["as_of"].min()),
        "latest_as_of": str(df["as_of"].max()),
        "categories": {k: int(v) for k, v in df.drop_duplicates("market_ticker")["category"].value_counts().items()},
        "result_dist_markets": {k: int(v) for k, v in df.drop_duplicates("market_ticker")["result"].value_counts().items()},
    }
    REPORT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    log("MERGE done:", json.dumps(rep, indent=2))
    return rep


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("discover", "all"): discover()
    if cmd in ("trades", "all"): fetch_trades()
    if cmd in ("candles", "all"): fetch_candles(only_with_trades=("--liquid" in sys.argv))
    if cmd == "candles_liquid": fetch_candles(only_with_trades=True)
    if cmd in ("merge", "all"): merge()
