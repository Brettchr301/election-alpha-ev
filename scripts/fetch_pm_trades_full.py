"""
pm-trades-expand: pull EXECUTED FILLS (achievable prices) for ALL resolved
political Polymarket markets we can enumerate, beyond the 40-market sample cap.

Universe   : data/pm_resolved_expand_markets.parquet (20,229 resolved political
             markets already mapped to race_group_id, office, state, is_primary).
             We process in DESCENDING volume order so the liquid subset (the part
             that actually matters for a tradeable verdict) lands first.
Endpoint   : GET https://data-api.polymarket.com/trades?market=<conditionId>&limit=1000&offset=N
             Returns executed fills (BUY/SELL, price, size, ts) MOST-RECENT-FIRST.
Offset cap : Empirically the API serves offset in [0, 3000] only (offset>=3001 -> HTTP 400).
             So we pull offsets {0,1000,2000,3000} = up to 4000 MOST-RECENT fills/market.
             Markets with >4000 lifetime fills are TRUNCATED to the most-recent 4000;
             we flag _truncated=True and record the API-reachable count.
Resumable  : writes per-batch parts to data/_pm_trades_full_parts/part_*.parquet and a
             data/_pm_trades_full_done.json checkpoint of completed conditionIds.
             Safe to kill/restart. A final merge step concatenates parts ->
             data/pm_trades_full.parquet.
Honest     : every count is from a live query; HTTP errors and truncations are recorded.
"""
import json
import os
import sys
import time
import glob
import pandas as pd
import requests

ROOT = "."
UNIVERSE = f"{ROOT}/data/pm_resolved_expand_markets.parquet"
PARTS_DIR = f"{ROOT}/data/_pm_trades_full_parts"
DONE_JSON = f"{ROOT}/data/_pm_trades_full_done.json"
OUT = f"{ROOT}/data/pm_trades_full.parquet"
URL = "https://data-api.polymarket.com/trades"

PAGE = 1000
OFFSETS = [0, 1000, 2000, 3000]   # API-reachable window -> most-recent <=4000 fills
SLEEP = 0.30                      # ~200ms server + pad; 40-burst showed 0x 429
BATCH_FLUSH = 200                 # markets per part file
MIN_VOL = float(os.environ.get("PM_MIN_VOL", "0"))   # 0 = all; set e.g. 10000 to cap
MAX_MARKETS = int(os.environ.get("PM_MAX_MARKETS", "0"))  # 0 = no cap

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "election-alpha-ev-research/1.0"})


def load_done():
    if os.path.exists(DONE_JSON):
        try:
            with open(DONE_JSON) as f:
                return set(json.load(f))
        except Exception:
            return set()
    return set()


def save_done(done):
    tmp = DONE_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(sorted(done), f)
    os.replace(tmp, DONE_JSON)


def fetch_market(cid):
    """Pull most-recent <=4000 fills. Returns (rows, reachable_count, status, truncated)."""
    rows = []
    last_full = False
    for off in OFFSETS:
        for attempt in range(5):
            try:
                resp = SESSION.get(URL, params={"market": cid, "limit": PAGE, "offset": off}, timeout=45)
            except requests.RequestException as e:
                time.sleep(2 * (attempt + 1))
                if attempt == 4:
                    return rows, len(rows), f"net_err@{off}:{e}", last_full
                continue
            if resp.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            if resp.status_code == 400:
                # offset past ceiling for this market -> just stop
                return rows, len(rows), "ok", last_full
            if resp.status_code != 200:
                return rows, len(rows), f"http_{resp.status_code}@{off}", last_full
            break
        else:
            return rows, len(rows), f"retries_exhausted@{off}", last_full
        try:
            batch = resp.json()
        except Exception as e:
            return rows, len(rows), f"json_err@{off}:{e}", last_full
        if not isinstance(batch, list) or len(batch) == 0:
            break
        rows.extend(batch)
        last_full = (len(batch) == PAGE)
        if len(batch) < PAGE:
            break
        time.sleep(SLEEP)
    # truncated if the last reachable page was full (i.e. there were more fills than we could reach)
    truncated = last_full and len(rows) >= PAGE * len(OFFSETS)
    return rows, len(rows), "ok", truncated


def main():
    os.makedirs(PARTS_DIR, exist_ok=True)
    m = pd.read_parquet(UNIVERSE).drop_duplicates("conditionId").copy()
    m["volumeNum"] = pd.to_numeric(m["volumeNum"], errors="coerce").fillna(0)
    if MIN_VOL > 0:
        m = m[m["volumeNum"] >= MIN_VOL]
    m = m.sort_values("volumeNum", ascending=False)
    if MAX_MARKETS > 0:
        m = m.head(MAX_MARKETS)

    meta_by_cid = m.set_index("conditionId").to_dict("index")
    done = load_done()
    todo = [c for c in m["conditionId"] if c not in done]
    print(f"Universe={len(m)} markets | already_done={len(done & set(m['conditionId']))} | todo={len(todo)}",
          flush=True)

    buf = []
    summary = []
    part_idx = len(glob.glob(f"{PARTS_DIR}/part_*.parquet"))
    t_start = time.time()

    for i, cid in enumerate(todo, 1):
        meta = meta_by_cid.get(cid, {})
        t0 = time.time()
        fills, reach, status, trunc = fetch_market(cid)
        dt = time.time() - t0
        for f in fills:
            f["_race_group_id"] = meta.get("race_group_id")
            f["_office"] = meta.get("office")
            f["_state"] = meta.get("state")
            f["_is_primary"] = meta.get("is_primary")
            f["_uni_slug"] = meta.get("slug")
            f["_uni_volume"] = meta.get("volumeNum")
            f["_uni_endDate"] = str(meta.get("endDate"))
            f["_truncated"] = bool(trunc)
        buf.extend(fills)
        done.add(cid)
        summary.append({"conditionId": cid, "fills": reach, "status": status,
                        "truncated": trunc, "office": meta.get("office"),
                        "volume": meta.get("volumeNum")})

        if i % 25 == 0 or status != "ok":
            elapsed = time.time() - t_start
            rate = i / elapsed if elapsed else 0
            eta_h = (len(todo) - i) / rate / 3600 if rate else 0
            print(f"[{i}/{len(todo)}] {cid[:12]}.. vol={meta.get('volumeNum',0):>12.0f} "
                  f"fills={reach:>5} {'TRUNC ' if trunc else ''}st={status} "
                  f"({dt:.1f}s) | {rate:.2f} mkt/s ETA {eta_h:.1f}h buf={len(buf)}",
                  flush=True)

        if len(buf) >= 50000 or (i % BATCH_FLUSH == 0):
            if buf:
                pdf = pd.DataFrame(buf)
                pdf.to_parquet(f"{PARTS_DIR}/part_{part_idx:05d}.parquet", index=False)
                part_idx += 1
                buf = []
            save_done(done)

        time.sleep(SLEEP)

    if buf:
        pd.DataFrame(buf).to_parquet(f"{PARTS_DIR}/part_{part_idx:05d}.parquet", index=False)
    save_done(done)

    # write summary
    sdf = pd.DataFrame(summary)
    sdf.to_parquet(f"{ROOT}/data/_pm_trades_full_summary.parquet", index=False)
    print(f"\nDONE pass. markets_this_run={len(summary)} "
          f"nonok={int((sdf['status']!='ok').sum()) if len(sdf) else 0} "
          f"truncated={int(sdf['truncated'].sum()) if len(sdf) else 0}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
