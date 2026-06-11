"""
data.py -- Clean data adapters for the dartboard harness.

ONE place to load + join the price panel with outcomes and to attach the
pre-registered DISCOVERY/HOLDOUT cluster split. Every dart consumes a
`DartData` instance; darts never read parquet directly. This guarantees a
single, audited join and a single source of the split.

Sources (verified schemas):
  data/resolved_markets_v2.parquet  -- canonical DAILY price panel (77,020 rows,
      940 markets/race_keys). Cols: canonical_market_uid, race_key, source,
      platform, is_play_money, office, state, cycle, election_date, as_of,
      yes_price, question.
  data/market_outcomes_v2.parquet   -- resolved ground truth (940). Cols add
      yes_label, winner_party.
  data/features_v2.parquet          -- pre-built per-market features at horizons
      (decision_price, consensus_price, drift_*, days_to_resolution, ...).
  historical/onchain/oc_primary.parquet / oc_series.parquet -- per-FILL tape.
  data/xvenue_panel.parquet         -- paired cross-venue snapshots.

Flags exposed on the panel:
  is_play_money    -- True only for Manifold here.
  fee_free_politics-- True when a YES/NO entry incurs ZERO real-money trading
      fee under historical/fees.py for that venue+category. For our venues this
      is: PredictIt entry (0 on entry; profit/withdrawal handled at scoring),
      and any play-money venue. Polymarket politics is NOT fee-free (0.04
      parabola since the 2026 schedule). See fee_free_politics() below.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from .split import cluster_assignment, CLUSTER_COL

ROOT = Path(__file__).resolve().parents[1]

# Map our panel `platform` strings to the fee-model venue names in fees.py.
PLATFORM_TO_VENUE = {
    "polymarket": "polymarket",
    "polymarket_gh": "polymarket",
    "predictit": "predictit",
    "manifold": "manifold",
    "kalshi": "kalshi",
}


def platform_to_venue(platform: str) -> str:
    return PLATFORM_TO_VENUE.get(str(platform).lower(), str(platform).lower())


def _intraday_cluster_map() -> dict:
    """Best-effort map from an intraday venue's market key to a PANEL race_cluster.

    We map what we honestly can and leave the rest to per-market own-clusters:
      - Polymarket conditionId / market_uid -> race_key, via oc_primary (which has
        both conditionId and race_key) and via the panel's own conditionId column
        if present.
    Kalshi market_tickers in this sample (PRESPARTY*, POPVOTE*, PRES, SENATEMOV,
    KX* internationals) have no counterpart in the daily panel's race_keys, so
    they fall through to own-clusters by design (honest, small n).
    """
    m: dict = {}
    # Polymarket: conditionId -> race_key from the on-chain tape
    try:
        oc = pd.read_parquet(ROOT / "historical" / "onchain" / "oc_primary.parquet",
                             columns=["conditionId", "market_uid", "race_key"])
        for cid, rk in zip(oc["conditionId"].astype(str), oc["race_key"].astype(str)):
            if rk and rk != "nan":
                m.setdefault(cid, rk)
        for mu, rk in zip(oc["market_uid"].astype(str), oc["race_key"].astype(str)):
            if rk and rk != "nan":
                m.setdefault(mu, rk)
    except Exception:
        pass
    return m


def _oc_yes_label_by_condition() -> dict:
    """conditionId -> resolved YES label (0/1) from oc_primary's outcome_won.

    outcome_won in oc_primary is per-token; we recover the YES-side label by
    taking, per conditionId, the outcome_won of a 'Yes' fill (flipping a 'No'
    fill). Used to settle PM fills whose markets are in the on-chain tape."""
    out: dict = {}
    try:
        oc = pd.read_parquet(ROOT / "historical" / "onchain" / "oc_primary.parquet",
                             columns=["conditionId", "outcome", "outcome_won"])
        oc = oc.dropna(subset=["outcome_won"])
        is_yes = oc["outcome"].astype(str).str.lower().eq("yes")
        oc = oc.assign(yes_label=np.where(is_yes, oc["outcome_won"],
                                          1 - oc["outcome_won"]).astype(int))
        g = oc.groupby(oc["conditionId"].astype(str))["yes_label"].agg(
            lambda s: int(round(s.mean())))
        out = g.to_dict()
    except Exception:
        pass
    return out


def fee_free_politics(platform: str, is_play_money: bool) -> bool:
    """True when a politics YES/NO ENTRY incurs zero real-money trading fee.

    - Play-money (Manifold): no real economics -> treated as fee-free but
      should NOT be used for real EV claims (filter on is_play_money instead).
    - PredictIt: charges nothing on entry (its fees are realized as
      profit/withdrawal, applied in scoring) -> entry is fee-free.
    - Polymarket politics: 0.04 parabolic taker fee since 2026 -> NOT fee-free.
    """
    v = platform_to_venue(platform)
    if is_play_money:
        return True
    if v == "predictit":
        return True
    return False


@dataclass
class DartData:
    """Container the harness hands to every Strategy.

    Attributes
    ----------
    panel : daily price panel joined with outcomes + split. One row per
        (canonical_market_uid, as_of). Key columns:
          canonical_market_uid, race_key (== race_cluster), source, platform,
          venue (fee-model name), is_play_money, fee_free_politics,
          office, state, cycle, election_date, as_of, yes_price, question,
          yes_label (resolved 0/1), winner_party, split ('discovery'/'holdout'),
          days_to_resolution (float days from as_of to election_date).
    features : features_v2 joined with split (per-market-per-horizon features).
    """
    panel: pd.DataFrame
    features: pd.DataFrame

    # ---- convenience views -------------------------------------------------
    def discovery(self) -> pd.DataFrame:
        return self.panel[self.panel["split"] == "discovery"].copy()

    def holdout(self) -> pd.DataFrame:
        return self.panel[self.panel["split"] == "holdout"].copy()

    def for_split(self, split: str) -> pd.DataFrame:
        if split == "all":
            return self.panel.copy()
        return self.panel[self.panel["split"] == split].copy()

    def features_for_split(self, split: str) -> pd.DataFrame:
        if split == "all":
            return self.features.copy()
        return self.features[self.features["split"] == split].copy()

    def at_horizon(self, split: str, horizon_days: int, tol_days: float = 1.5) -> pd.DataFrame:
        """One row per market: the quote whose days_to_resolution is closest to
        `horizon_days` (within +/- tol_days), for the requested split.

        Picks the single closest as_of per canonical_market_uid. Markets with no
        quote within tolerance of the horizon are dropped. Returns the panel row
        (so yes_price/yes_label/venue/etc. are all present)."""
        df = self.for_split(split).dropna(subset=["days_to_resolution"]).copy()
        df = df[(df["days_to_resolution"] - horizon_days).abs() <= tol_days]
        if df.empty:
            return df
        df["_dist"] = (df["days_to_resolution"] - horizon_days).abs()
        df = df.sort_values(["canonical_market_uid", "_dist", "as_of"])
        out = df.groupby("canonical_market_uid", as_index=False).first()
        return out.drop(columns=["_dist"])

    # ---- secondary sources -------------------------------------------------
    @cached_property
    def onchain_fills(self) -> pd.DataFrame:
        """Per-fill Polymarket tape (oc_primary). Adds race_cluster via race_key
        and the split assignment (clusters not in split.parquet -> NaN split)."""
        oc = pd.read_parquet(ROOT / "historical" / "onchain" / "oc_primary.parquet")
        assign = cluster_assignment()
        oc = oc.copy()
        oc["race_cluster"] = oc["race_key"]
        oc["split"] = oc["race_key"].map(assign)
        return oc

    @cached_property
    def xvenue(self) -> pd.DataFrame:
        """Paired cross-venue snapshots with split attached via race_key."""
        xv = pd.read_parquet(ROOT / "data" / "xvenue_panel.parquet").copy()
        assign = cluster_assignment()
        xv["race_cluster"] = xv["race_key"]
        xv["split"] = xv["race_key"].map(assign)
        return xv

    # ---- intraday (real) sources ------------------------------------------
    # These are the newly-acquired REAL intraday tapes. They are keyed so a dart
    # can (i) enter at a real pre-resolution intraday quote, (ii) re-price the
    # SAME book ~1-2 min later for the execution-lag test (using real candles,
    # NOT a no-op), and (iii) compute order-flow/microstructure on real fills.
    #
    # CLUSTERING: where a venue's market maps to a panel race_cluster (via
    # _intraday_cluster_map) we use that cluster so the dart shares the panel's
    # holdout split. Where it does NOT map, EACH market is its OWN cluster
    # ('<venue>::<market_key>') so trades still score with HONEST cluster counts
    # (a small but real n), and split is left NaN (discovery-only by convention).

    @cached_property
    def kalshi_candles(self) -> pd.DataFrame:
        """Kalshi 1-min OHLC candles (rec_type=='candle'): per market, a real
        two-sided intraday quote path.

        Columns exposed: market_uid (==market_ticker), series_ticker,
        race_cluster, split, ts (UTC, the candle end/quote time), yes_close,
        yes_bid, yes_ask, yes_mean, volume, open_interest, close_time,
        resolved_outcome (yes_label 0/1), pre_resolution (ts < close_time).
        Sorted by (market_uid, ts)."""
        k = pd.read_parquet(ROOT / "data" / "kalshi_hist_sample.parquet")
        c = k[k["rec_type"] == "candle"].copy()
        if c.empty:
            return c
        return self._shape_kalshi(c)

    @cached_property
    def kalshi_fills(self) -> pd.DataFrame:
        """Kalshi per-fill trade tape (rec_type=='trade'): created_time, price,
        count (size), taker_side, trade_id. Same keying/columns as candles plus
        size, taker_side, signed_yes_flow (taker_side=='yes' buys YES -> +size;
        =='no' -> the taker is buying NO == YES-negative -> -size)."""
        k = pd.read_parquet(ROOT / "data" / "kalshi_hist_sample.parquet")
        raw = k[k["rec_type"] == "trade"].copy()
        if raw.empty:
            return raw
        # Carry fill-only fields through on the RAW frame (no merge -> no fan-out
        # from duplicate timestamps), then shape with a fill-aware _shape_kalshi.
        raw = raw.reset_index(drop=True)
        raw["_size"] = pd.to_numeric(raw["count"], errors="coerce").fillna(0.0)
        raw["_taker_side"] = raw["taker_side"].astype(str).str.lower()
        raw["_trade_id"] = raw["trade_id"].astype(str)
        raw["_signed_yes_flow"] = np.where(raw["_taker_side"] == "yes",
                                           raw["_size"], -raw["_size"]).astype(float)
        t = self._shape_kalshi(raw, extra_cols={
            "_size": "size", "_taker_side": "taker_side",
            "_trade_id": "trade_id", "_signed_yes_flow": "signed_yes_flow"})
        return t.sort_values(["market_uid", "ts"]).reset_index(drop=True)

    def _shape_kalshi(self, df: pd.DataFrame, extra_cols: dict | None = None) -> pd.DataFrame:
        df = df.copy()
        df["market_uid"] = df["market_ticker"].astype(str)
        ts = pd.to_datetime(df["as_of"], utc=True, errors="coerce")
        df["ts"] = ts
        df["yes_close"] = pd.to_numeric(df["yes_price"], errors="coerce")
        for col in ("yes_bid", "yes_ask", "yes_mean", "volume", "open_interest"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df["resolved_outcome"] = pd.to_numeric(df["yes_label"], errors="coerce")
        ct = pd.to_datetime(df["close_time"], utc=True, errors="coerce")
        df["close_time"] = ct
        df["pre_resolution"] = (df["ts"] < ct) | ct.isna()
        cmap = _intraday_cluster_map()
        mapped = df["market_ticker"].astype(str).map(cmap)
        own = "kalshi::" + df["market_uid"]
        df["race_cluster"] = mapped.fillna(own)
        assign = cluster_assignment()
        df["split"] = df["race_cluster"].map(assign)   # NaN where own-cluster
        keep = ["market_uid", "series_ticker", "race_cluster", "split", "ts",
                "yes_close", "yes_bid", "yes_ask", "yes_mean", "volume",
                "open_interest", "close_time", "resolved_outcome",
                "pre_resolution"]
        if extra_cols:
            for src, dst in extra_cols.items():
                if src in df.columns:
                    df[dst] = df[src]
                    keep.append(dst)
        keep = [c for c in keep if c in df.columns]
        out = df[keep].dropna(subset=["ts", "yes_close"]).copy()
        out["resolved_outcome"] = out["resolved_outcome"].astype("Int64")
        return out.sort_values(["market_uid", "ts"]).reset_index(drop=True)

    @cached_property
    def pm_fills(self) -> pd.DataFrame:
        """Polymarket per-fill tape (pm_trades_sample): side(BUY/SELL), price,
        size, time. fee-FREE venue. Normalized to YES units:
          yes_price = price if outcome=='Yes' else 1-price
          signed_yes_flow: a BUY of Yes (+size) or a SELL of No (+size) is
            YES-positive; a SELL of Yes or BUY of No is YES-negative.
        Columns: market_uid (conditionId), race_cluster, split, ts, yes_price,
        size, side, outcome, signed_yes_flow, resolved_outcome (where known)."""
        pm = pd.read_parquet(ROOT / "data" / "pm_trades_sample.parquet").copy()
        if pm.empty:
            return pm
        is_yes = pm["outcome"].astype(str).str.lower().eq("yes")
        pm["yes_price"] = np.where(is_yes, pm["price"], 1.0 - pm["price"]).astype(float)
        is_buy = pm["side"].astype(str).str.upper().eq("BUY")
        # YES-positive if (BUY Yes) or (SELL No); YES-negative if (SELL Yes) or (BUY No)
        yes_pos = (is_yes & is_buy) | (~is_yes & ~is_buy)
        pm["signed_yes_flow"] = np.where(yes_pos, pm["size"], -pm["size"]).astype(float)
        pm["ts"] = pd.to_datetime(pm["block_dt"], utc=True, errors="coerce")
        if pm["ts"].isna().all() and "timestamp" in pm.columns:
            pm["ts"] = pd.to_datetime(pm["timestamp"], unit="s", utc=True, errors="coerce")
        pm["market_uid"] = pm["conditionId"].astype(str)
        cmap = _intraday_cluster_map()
        # PM rows carry _market_uid which lines up with oc_primary.market_uid;
        # map by conditionId first, then by _market_uid, else own-cluster.
        mapped = pm["conditionId"].astype(str).map(cmap)
        if "_market_uid" in pm.columns:
            mapped = mapped.fillna(pm["_market_uid"].astype(str).map(cmap))
        own = "pm::" + pm["market_uid"]
        pm["race_cluster"] = mapped.fillna(own)
        assign = cluster_assignment()
        pm["split"] = pm["race_cluster"].map(assign)
        # resolved YES outcome where the cluster is in oc_primary (which carries
        # outcome_won); otherwise unknown (NaN) and the dart must supply truth.
        res = _oc_yes_label_by_condition()
        pm["resolved_outcome"] = pm["conditionId"].astype(str).map(res).astype("Int64")
        keep = ["market_uid", "conditionId", "race_cluster", "split", "ts",
                "yes_price", "size", "side", "outcome", "signed_yes_flow",
                "resolved_outcome", "_office", "_state", "_election_date"]
        keep = [c for c in keep if c in pm.columns]
        return pm[keep].dropna(subset=["ts", "yes_price"]).sort_values(
            ["market_uid", "ts"]).reset_index(drop=True)

    def intraday_quotes(self, venue: str = "kalshi") -> pd.DataFrame:
        """Unified intraday QUOTE path (candles) for the lag re-price + entry.
        Returns columns: market_uid, race_cluster, split, ts, yes_close,
        yes_bid, yes_ask, resolved_outcome, pre_resolution. venue in
        {'kalshi'}. (PM has no candle book in-sample; use pm_fills for PM.)"""
        if venue == "kalshi":
            return self.kalshi_candles
        raise ValueError(f"no intraday candle book for venue {venue!r}")


def _load_panel() -> pd.DataFrame:
    rm = pd.read_parquet(ROOT / "data" / "resolved_markets_v2.parquet")
    mo = pd.read_parquet(ROOT / "data" / "market_outcomes_v2.parquet")[
        ["canonical_market_uid", "yes_label", "winner_party", "winner_name"]
    ]
    df = rm.merge(mo, on="canonical_market_uid", how="inner")

    # days_to_resolution from as_of -> election_date (calendar days, >=0).
    ed = pd.to_datetime(df["election_date"], utc=True, errors="coerce")
    ao = pd.to_datetime(df["as_of"], utc=True, errors="coerce")
    df["days_to_resolution"] = (ed - ao).dt.total_seconds() / 86400.0

    # venue + fee flags
    df["venue"] = df["platform"].map(platform_to_venue)
    df["fee_free_politics"] = [
        fee_free_politics(p, bool(m))
        for p, m in zip(df["platform"], df["is_play_money"])
    ]

    # split attach
    assign = cluster_assignment()
    df["split"] = df[CLUSTER_COL].map(assign)
    df = df[df["split"].notna()].copy()        # only clustered, split markets
    df["race_cluster"] = df[CLUSTER_COL]
    df["yes_label"] = df["yes_label"].astype(int)
    return df


def _load_features() -> pd.DataFrame:
    f = pd.read_parquet(ROOT / "data" / "features_v2.parquet")
    assign = cluster_assignment()
    f = f.copy()
    f["split"] = f[CLUSTER_COL].map(assign)
    f = f[f["split"].notna()].copy()
    f["race_cluster"] = f[CLUSTER_COL]
    return f


def load() -> DartData:
    """Build the DartData the whole harness uses."""
    return DartData(panel=_load_panel(), features=_load_features())


if __name__ == "__main__":
    d = load()
    p = d.panel
    print(f"panel rows={len(p)}  markets={p['canonical_market_uid'].nunique()}  "
          f"clusters={p['race_cluster'].nunique()}")
    print("split counts (rows):", p["split"].value_counts().to_dict())
    print("split clusters:",
          p.groupby("split")["race_cluster"].nunique().to_dict())
    print("venues:", p["venue"].value_counts().to_dict())
    print("fee_free_politics rows:", int(p["fee_free_politics"].sum()))
    h7 = d.at_horizon("discovery", 7)
    print(f"discovery @ T-7: {len(h7)} markets")
    print("features rows:", len(d.features))
