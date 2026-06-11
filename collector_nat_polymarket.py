#!/usr/bin/env python
"""
COLLECTOR A — Polymarket, ALL offices/cycles -> data/nat_polymarket.parquet

Mines the offline HuggingFace Polymarket dump for EVERY resolved US political /
election winner market (President, Senate, Governor, House, primaries, ballot
measures) across all cycles, attaches pre-resolution timestamped price history,
and emits a single canonical normalized table.

DESIGN / INTEGRITY (matches harness round-2 contract-match rebuild):
  - One canonical fillable contract per market = token1 (YES side of the Polymarket
    binary). decision price and the binary label face the SAME token (no inversion).
      outcome = 1  iff token1 settled YES (outcome_prices[0] ~ 1).
  - LEAK-FREE: only trade quotes strictly before end_date are kept (the upstream
    hf_token_prices.parquet already enforces ts < end_date; we re-assert as_of <
    election_date here).
  - DEDUP: market id is globally unique on Polymarket; one row per (market_uid, as_of).
    A "race" (office,state,cycle) may legitimately have several candidate contracts;
    downstream dedup picks the canonical winner-resolving one. We expose office/state/
    cycle so that is possible.

Schema of nat_polymarket.parquet (one row per token-day quote):
    market_uid     str   stable id = "poly:<market_id>"
    platform       str   "polymarket"
    office         str   PRESIDENT|SENATE|GOVERNOR|HOUSE|PRIMARY|BALLOT|PARTY_CONTROL|OTHER
    state          str   2-letter US state / "US" / "" if unknown
    election_date  ts    market end_date (UTC) = resolution/election date
    as_of          ts    quote timestamp (UTC), strictly < election_date
    price          float token1 (YES) traded price at as_of, in [0,1]
    outcome        int   canonical YES label: 1 if token1 resolved YES else 0
    question       str   raw market question (for audit)
    cycle          int   election cycle year

Reuses data/hf_markets.parquet + data/hf_token_prices.parquet produced by
collector_hf.py so we do NOT re-stream the 38 GB trades.parquet. If those are
missing, run collector_hf.py first.
"""
import re
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(r".")
DATA = ROOT / "data"
OUT = DATA / "nat_polymarket.parquet"

# ---- US state vocabulary --------------------------------------------------
STATES = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
    "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
    "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS",
    "missouri": "MO", "montana": "MT", "nebraska": "NE", "nevada": "NV",
    "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
    "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK",
    "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
    "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
    "vermont": "VT", "virginia": "VA", "washington": "WA", "west virginia": "WV",
    "wisconsin": "WI", "wyoming": "WY", "district of columbia": "DC",
}
# longest-name-first so "west virginia" matches before "virginia"
STATE_KEYS = sorted(STATES.keys(), key=len, reverse=True)


def detect_state(q):
    ql = q.lower()
    for name in STATE_KEYS:
        if re.search(r"\b" + re.escape(name) + r"\b", ql):
            return STATES[name]
    return ""


# ---- noise filter: drop procedural / non-winner-of-race markets -----------
NOISE_RE = re.compile(
    r"funding bill|government shutdown|shut down|pass(es)? (the )?(funding|bill|budget)|"
    r"announce|file to run|run by |yea votes|how many|truth social|posts? from|"
    r"odds >|odds >|fed chair|cabinet|confirm(ed|ation)|sworn in|inaugurat|"
    r"removed from office|impeach|resign|indict|arrest|debate|town hall|"
    r"on (january|february|march|april|may|june|july|august|september|october|november|december)|"
    r"approval rating|electoral vote|popular vote margin|by how many",
    re.IGNORECASE,
)

# ---- office classifier (order matters: most specific first) ---------------
def detect_office(q):
    ql = q.lower()
    # ballot measures / propositions / amendments
    if re.search(r"\bproposition\b|\bprop \d|ballot measure|ballot initiative|"
                 r"constitutional amendment|\bamendment \d|recall (election|of)", ql):
        return "BALLOT"
    # primaries / nominations / caucuses
    if re.search(r"\bprimary\b|\bcaucus\b|\bnominee\b|\bnomination\b|win the .* primary|"
                 r"democratic|republican nominee", ql) and not re.search(r"general election", ql):
        # still might be a presidential primary; that's fine, label PRIMARY
        if re.search(r"\bprimary\b|\bcaucus\b|\bnominee\b|\bnomination\b", ql):
            return "PRIMARY"
    # governor
    if re.search(r"\bgovernor\b|gubernatorial", ql):
        return "GOVERNOR"
    # senate (US Senate seat / race / runoff)
    if re.search(r"\bsenate\b|senator|senate seat|senate race|senate runoff", ql):
        return "SENATE"
    # house / congressional district
    if re.search(r"\bhouse seat\b|congressional district|\bu\.?s\.? house\b|"
                 r"house race|win .*\bhouse\b|\bhd-\d|\bcd-\d|district \d+ (race|seat)", ql):
        return "HOUSE"
    # party control of a chamber
    if re.search(r"control (of )?(the )?(senate|house|congress)|win (the )?(senate|house)|"
                 r"majority in (the )?(senate|house)|which party will (control|win)", ql):
        return "PARTY_CONTROL"
    # president / presidential general
    if re.search(r"\bpresident\b|presidential election|win the (20\d\d )?election|"
                 r"electoral college|win the white house", ql):
        return "PRESIDENT"
    return "OTHER"


def main():
    mk_path = DATA / "hf_markets.parquet"
    px_path = DATA / "hf_token_prices.parquet"
    assert mk_path.exists(), f"missing {mk_path}; run collector_hf.py first"
    assert px_path.exists(), f"missing {px_path}; run collector_hf.py first"

    me = pd.read_parquet(mk_path)
    px = pd.read_parquet(px_path)
    me["id"] = me["id"].astype(str)
    me["token1"] = me["token1"].astype(str)
    me["question"] = me["question"].fillna("")
    me["end_date"] = pd.to_datetime(me["end_date"], utc=True)

    # --- restrict to genuine US race winner contracts ----------------------
    # drop noise
    noise = me["question"].apply(lambda s: bool(NOISE_RE.search(s)))
    me = me[~noise].copy()

    me["office"] = me["question"].apply(detect_office)
    me["state"] = me["question"].apply(detect_state)

    # keep only recognized political offices
    me = me[me["office"] != "OTHER"].copy()

    # US-context guard: require a US state, "US"/"U.S." mention, party words, or a
    # clearly-domestic office phrase, to avoid foreign elections (Portugal, etc.)
    qlc = me["question"].str.lower()
    us_ctx = (
        (me["state"] != "")
        | qlc.str.contains(r"\bu\.?s\.?\b|united states|america|congress|white house|"
                           r"\bgop\b|democrat|republican|\bsenate\b|\bhouse\b|governor",
                           regex=True, na=False)
    )
    me = me[us_ctx].copy()
    # PRESIDENT with no US/America/electoral context and a foreign state -> drop
    qlc = me["question"].str.lower()
    drop_pres = ((me["office"] == "PRESIDENT") &
                 (~qlc.str.contains(r"\bu\.?s\.?\b|united states|america|white house|electoral",
                                    regex=True, na=False)) &
                 (me["state"] == ""))
    me = me[~drop_pres.values].copy()

    me["state"] = me.apply(
        lambda r: ("US" if r["state"] == "" and r["office"] in
                   ("PRESIDENT", "PARTY_CONTROL") else r["state"]), axis=1)

    me = me.drop_duplicates("id").reset_index(drop=True)
    print(f"[natA] candidate US race contracts: {len(me)}", flush=True)
    print("[natA] by office:", me.groupby("office").size().to_dict(), flush=True)
    print("[natA] by cycle :", me.groupby("cycle").size().to_dict(), flush=True)

    # --- join pre-resolution daily quotes ----------------------------------
    keep_cols = ["id", "token1", "question", "office", "state", "cycle",
                 "end_date", "label"]
    mm = me[keep_cols].rename(columns={"end_date": "election_date"})
    df = px.merge(mm, on="token1", how="inner")

    df["market_uid"] = "poly:" + df["id"].astype(str)
    df["platform"] = "polymarket"
    df["price"] = df["price"].astype(float).clip(0.0, 1.0)
    df["outcome"] = df["label"].astype(int)
    df["as_of"] = pd.to_datetime(df["as_of"], utc=True)
    df["election_date"] = pd.to_datetime(df["election_date"], utc=True)

    # LEAK assertion: every quote strictly before election_date
    bad = (df["as_of"] >= df["election_date"]).sum()
    assert bad == 0, f"LOOKAHEAD: {bad} quotes at/after election_date"

    out = df[["market_uid", "platform", "office", "state", "election_date",
              "as_of", "price", "outcome", "question", "cycle"]].copy()
    out = out.sort_values(["market_uid", "as_of"]).reset_index(drop=True)
    out.to_parquet(OUT, index=False)

    # --- coverage report ---------------------------------------------------
    n_q = out.groupby("market_uid").size()
    days_before = (out["election_date"] - out["as_of"]).dt.total_seconds() / 86400.0
    out["_dbefore"] = days_before
    # a race with >=7d pre-election history: has any quote with election_date-as_of >= 7d
    has7d = out.groupby("market_uid")["_dbefore"].max() >= 7.0
    races7 = set(has7d[has7d].index)

    meta = out.drop_duplicates("market_uid")[
        ["market_uid", "office", "state", "cycle"]].set_index("market_uid")
    meta["has7d"] = meta.index.isin(races7)

    print(f"\n[natA] WROTE {OUT}")
    print(f"[natA] rows (token-day quotes): {len(out):,}")
    print(f"[natA] unique resolved markets : {out['market_uid'].nunique():,}")
    print(f"[natA] markets w/ >=7d pre-election history: {len(races7):,}")
    print(f"[natA] outcome base rate (YES): {out.drop_duplicates('market_uid')['outcome'].mean():.3f}")

    print("\n[natA] UNIQUE MARKETS with >=7d history, by OFFICE x CYCLE:")
    g7 = meta[meta["has7d"]].groupby(["office", "cycle"]).size().unstack(fill_value=0)
    print(g7.to_string())
    print("\n[natA] totals by office (>=7d):")
    print(meta[meta["has7d"]].groupby("office").size().to_string())
    print("\n[natA] totals by cycle (>=7d):")
    print(meta[meta["has7d"]].groupby("cycle").size().to_string())

    # --- explicit coverage limitation -------------------------------------
    print(f"\n[natA] price-history coverage window: "
          f"{out['as_of'].min()} .. {out['as_of'].max()}")
    print("[natA] NOTE: the HF trades.parquet begins 2022-11-21 (AFTER the 2022 "
          "midterms), so this source has NO pre-election price history for 2022 "
          "cycle or earlier. Those cycles must come from other collectors "
          "(arb DB / PredictIt / GitHub midterm dumps).")

    return out


if __name__ == "__main__":
    main()
