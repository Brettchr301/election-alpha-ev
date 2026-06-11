"""
Manifold RESOLVED BINARY market enumeration for cross-domain calibration large-N.

Public API (api.manifold.markets/v0), no key. All play-money (is_play_money=True).

Goal: MAXIMIZE independent resolved units. The independent unit here is a
RESOLVED MARKET (one clean YES/NO outcome), NOT a bet. We enumerate the full
/markets feed (lite, 1000/page, paginated by `before` id), keep resolved BINARY
markets with a clean YES or NO resolution (drop MKT=ambiguous, CANCEL=void),
and attach a closing probability + a coarse domain category (keyword classifier
on the question text -> politics vs general subdomains).

Closing prob: the lite endpoint does NOT carry resolutionProbability/probability.
For a configurable subset we fetch the full market (/market/{id}) to get the
pre-resolution probability ('probability' at close / 'resolutionProbability').
Politics markets are always enriched (small N, needed for calibration); a capped
random sample of general markets is enriched so we have closing prob across
domains without hammering the API.

Honest: every count from a real query. Prints markets scanned / resolved /
kept / dropped-by-reason, and a category breakdown.

Output: data/manifold_resolved.parquet
"""
import requests, time, sys, json, re, random
import pandas as pd

BASE = "https://api.manifold.markets/v0"
S = requests.Session()
S.headers.update({"User-Agent": "election-alpha-ev/manifold-resolved"})

PAGE_LIMIT = 1000
MAX_PAGES = int(sys.argv[1]) if len(sys.argv) > 1 else 120   # 120*1000 = up to 120k markets scanned
TARGET_RESOLVED = int(sys.argv[2]) if len(sys.argv) > 2 else 8000  # stop once we have this many kept binaries
ENRICH_GENERAL_CAP = 1500   # cap on full-market fetches for general-domain closing prob
SLEEP = 0.12                # base politeness delay between page calls

random.seed(7)

POLITICS_RE = re.compile(
    r"\b(election|senate|house|president|presidential|governor|primary|midterm|"
    r"congress|republican|democrat|gop|electoral|\bvote\b|ballot|caucus|nominee|"
    r"incumbent|trump|biden|harris|desantis|swing state|popular vote|parliament|"
    r"prime minister|referendum|impeach|nomination|candidate|poll|senator|"
    r"governorship|legislature)\b", re.I)
CAT_RES = [
    ("politics", POLITICS_RE),
    ("sports", re.compile(r"\b(nba|nfl|mlb|nhl|super bowl|world cup|olympic|"
        r"champions league|premier league|playoff|tournament|win the|match|"
        r"game|season|cup|finals|beat|defeat|score|team)\b", re.I)),
    ("crypto", re.compile(r"\b(bitcoin|btc|ethereum|eth|crypto|solana|doge|"
        r"token|coin|blockchain|nft|stablecoin)\b", re.I)),
    ("econ_finance", re.compile(r"\b(stock|s&p|nasdaq|gdp|inflation|fed|rate|"
        r"recession|price|market cap|ipo|earnings|unemployment|interest rate|"
        r"\$\d)\b", re.I)),
    ("ai_tech", re.compile(r"\b(ai\b|gpt|openai|llm|model|agi|google|apple|"
        r"tesla|spacex|launch|release|chip|software|app)\b", re.I)),
    ("science_health", re.compile(r"\b(covid|vaccine|disease|climate|temperature|"
        r"nasa|mars|study|fda|drug|cancer|nobel)\b", re.I)),
]

def categorize(q):
    if not q:
        return "other"
    for name, rx in CAT_RES:
        if rx.search(q):
            return name
    return "other"

def get(path, params=None, tries=5):
    for t in range(tries):
        try:
            r = S.get(f"{BASE}{path}", params=params or {}, timeout=45)
            if r.status_code == 429:
                wait = min(2 ** t, 30)
                print(f"  429 backoff {wait}s", flush=True)
                time.sleep(wait); continue
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if t == tries - 1:
                print(f"  ERR {path}: {e}", flush=True)
                return None
            time.sleep(1.0 * (t + 1))
    return None


def enumerate_resolved():
    kept = {}
    scanned = 0
    resolved_total = 0
    dropped = {"MKT": 0, "CANCEL": 0, "other_res": 0, "not_binary": 0}
    before = None
    for page in range(MAX_PAGES):
        params = {"limit": PAGE_LIMIT}
        if before:
            params["before"] = before
        d = get("/markets", params)
        if not d:
            print(f"  page {page}: empty/err, stopping", flush=True)
            break
        scanned += len(d)
        for m in d:
            if m.get("outcomeType") != "BINARY":
                dropped["not_binary"] += 1
                continue
            if not m.get("isResolved"):
                continue
            resolved_total += 1
            res = m.get("resolution")
            if res in ("YES", "NO"):
                kept[m["id"]] = {
                    "platform": "manifold",
                    "is_play_money": True,
                    "market_uid": m["id"],
                    "question": m.get("question"),
                    "slug": m.get("slug"),
                    "outcome_type": "BINARY",
                    "resolution": res,
                    "resolution_binary": 1 if res == "YES" else 0,
                    "volume": m.get("volume"),
                    "total_liquidity": m.get("totalLiquidity"),
                    "unique_bettors": m.get("uniqueBettorCount"),
                    "created_time": m.get("createdTime"),
                    "close_time": m.get("closeTime"),
                    "last_bet_time": m.get("lastBetTime"),
                    "category": categorize(m.get("question")),
                    "closing_prob": None,   # filled by enrich
                    "resolution_prob": None,
                }
            elif res == "MKT":
                dropped["MKT"] += 1
            elif res == "CANCEL":
                dropped["CANCEL"] += 1
            else:
                dropped["other_res"] += 1
        before = d[-1]["id"]
        if (page + 1) % 10 == 0 or page == 0:
            print(f"  page {page+1}: scanned={scanned} resolved={resolved_total} "
                  f"kept_binary={len(kept)}", flush=True)
        if len(kept) >= TARGET_RESOLVED:
            print(f"  reached target {TARGET_RESOLVED} kept binaries at page {page+1}", flush=True)
            break
        if len(d) < PAGE_LIMIT:
            print(f"  page {page+1}: short page ({len(d)}), feed exhausted", flush=True)
            break
        time.sleep(SLEEP)
    return kept, scanned, resolved_total, dropped


def enrich(kept):
    """Fetch full market for closing prob. All politics + capped general sample."""
    pol_ids = [k for k, v in kept.items() if v["category"] == "politics"]
    other_ids = [k for k, v in kept.items() if v["category"] != "politics"]
    random.shuffle(other_ids)
    enrich_ids = pol_ids + other_ids[:ENRICH_GENERAL_CAP]
    print(f"  enriching {len(enrich_ids)} markets "
          f"({len(pol_ids)} politics + {min(len(other_ids),ENRICH_GENERAL_CAP)} general) for closing prob", flush=True)
    done = 0
    for i, mid in enumerate(enrich_ids):
        m = get(f"/market/{mid}")
        if m:
            # probability = current/last prob (== resolution-time prob for resolved)
            cp = m.get("probability")
            rp = m.get("resolutionProbability")
            kept[mid]["closing_prob"] = cp
            kept[mid]["resolution_prob"] = rp
            done += 1
        if (i + 1) % 200 == 0:
            print(f"    enriched {i+1}/{len(enrich_ids)}", flush=True)
        time.sleep(0.05)
    print(f"  enriched OK: {done}/{len(enrich_ids)}", flush=True)
    return done


def main():
    print(f"Enumerating Manifold resolved BINARY (max_pages={MAX_PAGES}, target={TARGET_RESOLVED})", flush=True)
    kept, scanned, resolved_total, dropped = enumerate_resolved()
    print(f"\nSCAN DONE: scanned={scanned} resolved_total={resolved_total} "
          f"kept_clean_binary={len(kept)}", flush=True)
    print(f"  dropped: {dropped}", flush=True)
    if not kept:
        print("NO markets kept", flush=True)
        return
    enriched = enrich(kept)
    df = pd.DataFrame(list(kept.values()))
    # dt convenience cols
    for c in ["created_time", "close_time", "last_bet_time"]:
        df[c + "_dt"] = pd.to_datetime(df[c], unit="ms", errors="coerce", utc=True)
    out = "data/manifold_resolved.parquet"
    df.to_parquet(out, index=False)
    print(f"\nWROTE {out}: {len(df)} resolved binary markets", flush=True)
    print("\nCATEGORY BREAKDOWN:")
    print(df["category"].value_counts().to_string())
    print("\nRESOLUTION BALANCE:")
    print(df["resolution"].value_counts().to_string())
    print(f"\nmarkets with closing_prob: {df['closing_prob'].notna().sum()}")
    print(f"date span: {df['created_time_dt'].min()} -> {df['created_time_dt'].max()}")
    # report json
    rep = {
        "scanned": scanned, "resolved_total": resolved_total,
        "kept_clean_binary": int(len(df)), "dropped": dropped,
        "enriched_with_closing_prob": int(df['closing_prob'].notna().sum()),
        "category_counts": df["category"].value_counts().to_dict(),
        "resolution_counts": df["resolution"].value_counts().to_dict(),
        "n_with_volume_gt0": int((df["volume"].fillna(0) > 0).sum()),
    }
    with open("data/manifold_resolved_report.json", "w") as f:
        json.dump(rep, f, indent=2)
    print("\nreport -> data/manifold_resolved_report.json")


if __name__ == "__main__":
    main()
