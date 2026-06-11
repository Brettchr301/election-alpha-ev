"""Post-process carry-termstructure.json: classify each variant and rank.

VERDICTS (using the harness gate primitives already computed per variant):
  leak          : placebo_leak True AND net_ev > 0  (an outcome-reader: a would-be
                  positive edge that survives random labels -> reject as leak).
  no-edge       : net_ev <= 0 (an honest loser; the placebo 'leak' flag on a
                  NEGATIVE EV is rule_b firing on same-sign negatives, NOT outcome
                  reading -- so it is NOT a leak, it just has no edge).
  underpowered  : n_clusters < MIN_CLUSTERS.
  discovery-survivor : net_ev>0 AND NOT placebo_leak AND n_clusters>=MIN_CLUSTERS
                  AND ci_excludes_zero AND p_two_sided is significant pre-BH.
                  (BH-FDR is applied GLOBALLY in the next phase, not here.)
  candidate     : net_ev>0, not leak, powered, but CI touches 0 / weak p.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "screen_results" / "carry-termstructure.json"
MIN_CLUSTERS = 20


def classify(r):
    ev = r.get("net_ev")
    if ev is None:
        return "no-trades"
    nc = r.get("n_clusters", 0)
    leak = bool(r.get("placebo_leak"))
    cez = bool(r.get("ci_excludes_zero"))
    p = r.get("p_two_sided")
    if ev > 0 and leak:
        return "leak"
    if ev <= 0:
        return "no-edge"
    if nc < MIN_CLUSTERS:
        return "underpowered"
    if cez and (p is not None and p == p and p < 0.05):
        return "discovery-survivor"
    return "candidate"


def main():
    d = json.load(open(P))
    rows = d["variants"]
    for r in rows:
        r["verdict"] = classify(r)
    from collections import Counter
    vc = Counter(r["verdict"] for r in rows)
    print("variants:", len(rows))
    print("verdicts:", dict(vc))
    print("sources:", {k: v["clusters"] for k, v in d["sources"].items()})

    traded = [r for r in rows if r.get("net_ev") is not None]
    powered = [r for r in traded if r.get("n_clusters", 0) >= MIN_CLUSTERS]
    print(f"\ntraded={len(traded)} powered(>= {MIN_CLUSTERS} clusters)={len(powered)}")

    # top by net EV among powered (discovery)
    top = sorted(powered, key=lambda r: r["net_ev"], reverse=True)[:8]
    print("\nTOP by net EV (powered):")
    for r in top:
        print(f"  {r['name']:34s} src={r['source']:6s} ev={r['net_ev']:+.4f} "
              f"CI=[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] nclus={r['n_clusters']:4d} "
              f"null={r.get('placebo_null_mean')} leak={r['placebo_leak']} "
              f"p={r.get('p_two_sided')} -> {r['verdict']}")

    survivors = [r for r in rows if r["verdict"] == "discovery-survivor"]
    print(f"\ndiscovery-survivors (positive, not-leak, powered, CI>0, p<.05): "
          f"{len(survivors)}")
    for r in sorted(survivors, key=lambda r: r["net_ev"], reverse=True):
        print(f"  {r['name']:34s} ev={r['net_ev']:+.4f} "
              f"CI=[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] nclus={r['n_clusters']} "
              f"yield={r.get('capital_locked_simple_yield'):+.4f}")

    # write classified copy back
    json.dump(d, open(P, "w"), indent=2, default=str)
    return d, top, survivors


if __name__ == "__main__":
    main()
