import json, glob, re, hashlib
from collections import OrderedDict, Counter

CANON_KEYS = ["name","class","template_or_variant","of_template","hypothesis",
              "signal","rule","params","data_sources","expected_verdict"]

VALID_CLASSES = {"stat-arb","factor-model","microstructure","mean-reversion","momentum",
    "smart-money","market-making","event-driven","behavioral","calendar","sentiment",
    "ML","ensemble","portfolio","carry","cross-venue","fundamentals","cross-domain"}

def norm_text(s):
    if s is None: return ""
    return re.sub(r"\s+"," ", str(s).strip().lower())

def canon_params(p):
    if not isinstance(p, dict):
        return norm_text(p)
    # sort keys, normalize values
    items = sorted((norm_text(k), norm_text(v)) for k,v in p.items())
    return json.dumps(items, sort_keys=True)

def dedup_key(e):
    # true duplicate := same template/variant identity + signal + params (+class)
    return (
        norm_text(e.get("class")),
        norm_text(e.get("template_or_variant")),
        norm_text(e.get("of_template")),
        norm_text(e.get("signal")),
        canon_params(e.get("params")),
        norm_text(e.get("rule"))[:160],  # rule prefix to catch true repeats
    )

# Authoritative on-hand sources per task spec (the only files actually on disk).
# Aliases map author source-name variants onto the canonical on-hand set.
ONHAND_SOURCES = {
    "resolved_panel_daily","resolved_markets_v2","resolved_markets_expanded",
    "features_v2","features_horizon","polymarket_onchain_fills",
    "oc_primary","oc_series","xvenue_panel","le_theta_matrix","market_outcomes",
}

def normalize_on_hand(e):
    """Overwrite author on_hand flags with the authoritative spec list so the
    on_hand_testable count is honest (some part-authors mis-flagged e.g.
    'fundamentals' as on_hand=true; it is NOT among the on-disk parquet files)."""
    for s in (e.get("data_sources") or []):
        s["on_hand"] = s.get("name") in ONHAND_SOURCES
    return e

def all_on_hand(e):
    ds = e.get("data_sources") or []
    if not ds:
        return False
    return all(bool(s.get("on_hand")) for s in ds)

entries = []

# ---- load registry parts (canonical shape) ----
for f in sorted(glob.glob("strategy_registry/part_*.json")):
    d = json.load(open(f, encoding="utf-8"))
    for e in d:
        rec = {k: e.get(k) for k in CANON_KEYS}
        rec["_src"] = f.split("part_")[1].replace(".json","")
        entries.append(rec)

# ---- fold in catalog (older shape) -> normalize to canonical ----
cat = json.load(open("STRATEGY_CATALOG.json", encoding="utf-8"))["catalog"]
def map_catalog(e):
    cls = e.get("class","")
    if cls == "factor": cls = "factor-model"
    rec = {
        "name": e.get("name"),
        "class": cls,
        "template_or_variant": "template",
        "of_template": "",
        "hypothesis": e.get("spec",""),
        "signal": e.get("signal",""),
        "rule": e.get("spec",""),
        "params": {},
        "data_sources": [{
            "name": "resolved_panel_daily",
            "granularity": "daily",
            "fields": [],
            "min_independent_N": "varies",
            "on_hand": bool(e.get("data_on_hand", False)),
        }],
        "expected_verdict": e.get("expected_verdict","coin-flip"),
    }
    rec["_src"] = "catalog"
    return rec

cat_recs = [map_catalog(e) for e in cat]

# ---- DEDUP within parts first ----
seen = {}
deduped = []
removed = 0
for rec in entries:
    k = dedup_key(rec)
    if k in seen:
        removed += 1
        continue
    seen[k] = True
    deduped.append(rec)

# ---- fold catalog: only add if not a duplicate of existing ----
# catalog uses different rule/signal text so dedup_key rarely collides;
# guard additionally on normalized name to avoid obvious re-list duplicates.
existing_names = {norm_text(r["name"]) for r in deduped}
existing_sig = {(norm_text(r["class"]), norm_text(r["signal"])[:120]) for r in deduped}
cat_added = 0
for rec in cat_recs:
    k = dedup_key(rec)
    nm = norm_text(rec["name"])
    sg = (norm_text(rec["class"]), norm_text(rec["signal"])[:120])
    if k in seen or nm in existing_names or sg in existing_sig:
        removed += 1
        continue
    seen[k] = True
    existing_names.add(nm); existing_sig.add(sg)
    deduped.append(rec)
    cat_added += 1

# ---- class normalization check ----
bad = set()
for r in deduped:
    if r["class"] not in VALID_CLASSES:
        bad.add(r["class"])
if bad:
    print("WARN non-canonical classes:", bad)

# ---- assign ids, strip _src into final ----
final = []
for i, r in enumerate(deduped, 1):
    normalize_on_hand(r)
    out = OrderedDict()
    out["id"] = i
    for k in CANON_KEYS:
        out[k] = r.get(k)
    final.append(out)

# ---- stats ----
class_cov = Counter(r["class"] for r in final)
n_templates = sum(1 for r in final if norm_text(r["template_or_variant"])=="template")
n_variants  = sum(1 for r in final if norm_text(r["template_or_variant"])=="variant")
on_hand = sum(1 for r in final if all_on_hand(r))
needs_acq = len(final) - on_hand

json.dump(final, open("STRATEGY_REGISTRY.json","w",encoding="utf-8"), indent=1)

print("RAW parts entries:", len(entries))
print("catalog entries:", len(cat_recs), "added:", cat_added)
print("dedup removed:", removed)
print("FINAL:", len(final))
print("templates:", n_templates, "variants:", n_variants, "other:", len(final)-n_templates-n_variants)
print("on_hand_testable:", on_hand, "needs_acquisition:", needs_acq)
print("class_coverage:", dict(sorted(class_cov.items(), key=lambda x:-x[1])))
