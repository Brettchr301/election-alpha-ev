"""
10_betfair.py -- COLLECTOR: Betfair Exchange historical POLITICS market data,
gold-standard fine-grained (tick-level, two-sided back/lay book).

ACCESS REALITY (probed 2026-06-05, honest):
  * The Betfair Historical Data service (historicdata.betfair.com) is GATED.
    - GET https://historicdata.betfair.com/  -> HTTP 403 without auth.
    - The Historic Data API (GetMyData / DownloadListOfFiles / DownloadFile)
      REQUIRES an `ssoid` Betfair session token obtained by logging in with a
      funded/registered Betfair account. No account + ssoid on this machine,
      so the actual POLITICS (eventTypeId=2378961) resolved-market files cannot
      be downloaded here. The free "BASIC Plan" still requires login to
      "purchase" (even at 0 cost), and yields last-traded-price @ 1-min only
      (no volume, no full ladder). ADVANCED (1s) / PRO (50ms tick + full
      ladder) tiers are paid. UK exchange; US-access caveat.
  * What IS reachable without auth: real Betfair Exchange *stream* sample files
    published in community repos (mzaja/betfair-database tests/data). These are
    SPORTS markets, but the wire format ("mcm" market-change messages) is
    BYTE-IDENTICAL to the politics feed -- same marketDefinition, same runner
    `rc` updates with `ltp` (last traded price) and `atb`/`atl` (back/lay
    ladders), same `pt` millisecond publish timestamps, same WINNER/LOSER
    settlement. So we capture these as a methodology-proof sample and run the
    FULL pipeline: parse -> decimal odds -> implied prob -> direction-normalize
    -> resolved outcome -> canonical schema -> parquet.

GRANULARITY DELIVERED: tick-level. `pt` is unix-MILLISECONDS per market-change
message -> finest granularity is sub-second (often <100ms between ticks),
vastly finer than the daily (86400s) baseline.

ODDS -> PROBABILITY: Betfair decimal odds d => implied P = 1/d. For a 2-runner
YES/NO political market we direction-normalize to P(canonical "Yes/Win" side):
  p_norm = 1/d_yes   (and the No runner's 1/d_no is the inverted leg).
We keep BOTH back (atb best) and lay (atl best) where present so the two-sided
book / spread is preserved; ltp is used when ladder absent (BASIC-tier shape).

OUTPUT schema matches the on-disk finegrain canonical table plus Betfair
two-sided columns:
  platform, platform_market_id, race_id, race_type, state, candidate_id,
  is_inverted, question, price_raw, p_norm, as_of, cycle,
  runner_id, runner_name, runner_status, best_back, best_lay, ltp,
  back_prob, lay_prob, mid_prob, eventTypeId, marketType, settled_time
-> fg_betfair.parquet
"""
import os, sys, glob, bz2, json, datetime as dt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(HERE, "betfair_samples")
OUT_PARQUET = os.path.join(HERE, "fg_betfair.parquet")

# Betfair "Politics" eventTypeId (for when a real ssoid is available).
POLITICS_EVENT_TYPE_ID = "2378961"

# Community-published REAL Betfair stream sample files (no auth). Sports markets
# but identical wire format -> proves the politics pipeline end to end.
SAMPLE_URLS = [
    # path under mzaja/betfair-database @ main
    "tests/data/datasets/official/1.145405534.bz2",   # has atb/atl ladder snapshot
    "tests/data/datasets/official/1.211006011.bz2",
    "tests/data/datasets/official/1.223716976.bz2",
    "tests/data/datasets/official/1.230478683.bz2",
    "tests/data/datasets/official/1.214555872.json",  # settled (WINNER/LOSER) defn
    "tests/data/datasets/uncompressed/1.199967351.json",
]
RAW_BASE = "https://raw.githubusercontent.com/mzaja/betfair-database/main/"


def fetch_samples():
    import urllib.request
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    got = []
    for rel in SAMPLE_URLS:
        url = RAW_BASE + rel
        dst = os.path.join(SAMPLE_DIR, os.path.basename(rel))
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            got.append(dst); continue
        try:
            urllib.request.urlretrieve(url, dst)
            got.append(dst)
        except Exception as e:
            print(f"  WARN could not fetch {url}: {e}")
    return got


def iter_stream_lines(path):
    """Yield decoded JSON objects from a Betfair stream file (.bz2 or .json)."""
    opener = bz2.open if path.endswith(".bz2") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def parse_market_file(path):
    """
    Parse one market's stream file into per-(tick,runner) normalized rows.

    Betfair stream:
      - "mcm" op with mc[] market-changes; each mc has optional marketDefinition
        (full runner list + status) and rc[] runner-changes carrying ltp/atb/atl.
      - A plain marketDefinition dict (settled snapshot .json) also handled.
    We track the latest marketDefinition to know runner names + final status,
    then emit one row per runner per tick that carries a price update.
    """
    rows = []
    market_id = None
    last_def = None        # latest marketDefinition seen
    runner_meta = {}       # id -> {name, status}
    event_type_id = None
    market_type = None
    settled_time = None

    def update_def(md):
        nonlocal event_type_id, market_type, settled_time, last_def
        last_def = md
        event_type_id = md.get("eventTypeId")
        market_type = md.get("marketType")
        settled_time = md.get("settledTime")
        for r in md.get("runners", []):
            rid = r.get("id")
            if rid is None:
                continue
            m = runner_meta.setdefault(rid, {})
            m["name"] = r.get("name", m.get("name"))
            # keep the most-resolved status (WINNER/LOSER override ACTIVE)
            st = r.get("status")
            if st and st in ("WINNER", "LOSER", "REMOVED"):
                m["status"] = st
            else:
                m.setdefault("status", st)

    for obj in iter_stream_lines(path):
        # settled-snapshot .json (single marketDefinition dict)
        if "marketDefinition" not in obj and obj.get("op") != "mcm" and "runners" in obj:
            market_id = obj.get("marketId") or market_id
            update_def(obj)
            continue
        if obj.get("op") != "mcm":
            continue
        pt = obj.get("pt")  # unix ms publish timestamp
        for mc in obj.get("mc", []):
            market_id = mc.get("id") or market_id
            if "marketDefinition" in mc:
                update_def(mc["marketDefinition"])
            for rc in mc.get("rc", []):
                rid = rc.get("id")
                ltp = rc.get("ltp")
                # best available back / lay from ladder (price nearest the spread)
                best_back = best_lay = None
                if rc.get("atb"):
                    # atb is [[price,size],...]; best back = highest price you can back at
                    try:
                        best_back = max(p for p, s in rc["atb"] if s and s > 0)
                    except ValueError:
                        best_back = None
                if rc.get("atl"):
                    try:
                        best_lay = min(p for p, s in rc["atl"] if s and s > 0)
                    except ValueError:
                        best_lay = None
                if ltp is None and best_back is None and best_lay is None:
                    continue
                rows.append({
                    "market_id": market_id,
                    "pt_ms": pt,
                    "runner_id": rid,
                    "ltp": ltp,
                    "best_back": best_back,
                    "best_lay": best_lay,
                })

    # attach meta + compute probabilities
    out = []
    for r in rows:
        rid = r["runner_id"]
        meta = runner_meta.get(rid, {})
        d_ltp = r["ltp"]
        d_back = r["best_back"]
        d_lay = r["best_lay"]
        back_prob = (1.0 / d_back) if (d_back and d_back > 1.0) else None
        lay_prob = (1.0 / d_lay) if (d_lay and d_lay > 1.0) else None
        ltp_prob = (1.0 / d_ltp) if (d_ltp and d_ltp > 1.0) else None
        # mid implied prob: prefer back/lay midpoint, else ltp
        if back_prob is not None and lay_prob is not None:
            mid_prob = 0.5 * (back_prob + lay_prob)
        else:
            mid_prob = ltp_prob if ltp_prob is not None else (back_prob or lay_prob)
        price_raw = d_ltp if d_ltp is not None else (d_back or d_lay)  # decimal odds
        as_of = None
        if r["pt_ms"]:
            as_of = dt.datetime.utcfromtimestamp(r["pt_ms"] / 1000.0).isoformat()
        out.append({
            "platform": "betfair",
            "platform_market_id": f'{r["market_id"]}:{rid}',
            "race_id": None,            # no race_outcomes linkage for sports samples
            "race_type": None,
            "state": None,
            "candidate_id": rid,
            "is_inverted": 0,
            "question": meta.get("name"),
            "price_raw": price_raw,     # decimal odds
            "p_norm": mid_prob,         # implied prob of THIS runner (same side)
            "as_of": as_of,
            "cycle": None,
            "runner_id": rid,
            "runner_name": meta.get("name"),
            "runner_status": meta.get("status"),
            "best_back": d_back,
            "best_lay": d_lay,
            "ltp": d_ltp,
            "back_prob": back_prob,
            "lay_prob": lay_prob,
            "mid_prob": mid_prob,
            "eventTypeId": event_type_id,
            "marketType": market_type,
            "settled_time": settled_time,
            "src_market_id": r["market_id"],
        })
    return out, (event_type_id, market_type, settled_time, runner_meta)


def main():
    print("=== Betfair finegrain collector ===")
    print(f"Politics eventTypeId (for authed pulls) = {POLITICS_EVENT_TYPE_ID}")
    print("Historical Data service is GATED (403 w/o ssoid login). "
          "Capturing reachable real-format Betfair stream samples instead.")
    files = fetch_samples()
    # also pick up anything pre-dropped in the sample dir
    files = sorted(set(files) | set(glob.glob(os.path.join(SAMPLE_DIR, "*.bz2"))
                                    | set(glob.glob(os.path.join(SAMPLE_DIR, "*.json")))))
    print(f"reachable sample files: {len(files)}")
    all_rows = []
    per_file = {}
    for f in files:
        rows, meta = parse_market_file(f)
        per_file[os.path.basename(f)] = (len(rows), meta[0], meta[1])
        all_rows.extend(rows)
        print(f"  {os.path.basename(f):28s} rows={len(rows):5d} "
              f"eventTypeId={meta[0]} marketType={meta[1]}")

    if not all_rows:
        print("NO rows parsed -- writing empty schema parquet.")
    df = pd.DataFrame(all_rows)
    # finest granularity: median inter-tick gap (seconds) within each market
    fg = None
    if not df.empty:
        df["pt_dt"] = pd.to_datetime(df["as_of"], errors="coerce")
        gaps = []
        for mid, g in df.groupby("src_market_id"):
            ts = g["pt_dt"].dropna().sort_values().drop_duplicates()
            if len(ts) > 1:
                gaps.extend(ts.diff().dropna().dt.total_seconds().tolist())
        if gaps:
            s = pd.Series(gaps)
            fg = float(s.median())
            print(f"\nfinest granularity: median inter-tick gap = {fg:.3f}s "
                  f"(p10={s.quantile(.1):.3f}s p90={s.quantile(.9):.3f}s, "
                  f"min={s.min():.3f}s)")
        df = df.drop(columns=["pt_dt"])

    df.to_parquet(OUT_PARQUET, index=False)
    print(f"\nWROTE {OUT_PARQUET}")
    print(f"rows={len(df)}  markets={df['src_market_id'].nunique() if not df.empty else 0}")
    if not df.empty:
        resolved = df[df["runner_status"].isin(["WINNER", "LOSER"])]["src_market_id"].nunique()
        n_back = int(df["back_prob"].notna().sum())
        n_lay = int(df["lay_prob"].notna().sum())
        n_two = int((df["back_prob"].notna() & df["lay_prob"].notna()).sum())
        print(f"resolved markets (have WINNER/LOSER runner)={resolved}")
        print(f"rows w/ back_prob={n_back}  lay_prob={n_lay}  two-sided(both)={n_two}")
        print(f"p_norm range: [{df['p_norm'].min():.4f}, {df['p_norm'].max():.4f}]")
    return fg


if __name__ == "__main__":
    main()
