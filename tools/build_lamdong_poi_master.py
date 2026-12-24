# ==============================================================================
# TOOL: Lam Dong V5 POI Master List Builder (Stage V5-0)
# RESPONSIBILITY:
#   Merge every Lam Dong POI source already in the repo into ONE closed list of
#   target places for the V5 POI-gallery retrieval engine:
#     1) data/lamdong_v1/lamdong_curated_venues.csv     (tier=core, highest priority)
#     2) configs/places365/lamdong_anchor_pois.json      (tier=core, district markets dropped)
#     3) data/lamdong_v1/lamdong_osm_pois.jsonl          (tier=candidate, long-tail
#        landmarks / viewpoints / pagodas picked by tourism keywords)
#     4) venues still waiting for real coordinates       (review_status=needs_coordinates)
#   Duplicates are merged by normalized "core name" + distance; every merge is
#   logged so the team can review it. fame_tier is only a PROPOSAL for the team.
#
# Output: data/lamdong_v1/lamdong_poi_master.csv (+ summary JSON on stdout,
#         docs/places365/lamdong_v5_poi_master_report.json)
#
# Usage:  python tools/build_lamdong_poi_master.py [--max-total 250]
# ==============================================================================

import argparse
import csv
import json
import math
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from tools.build_hcmc_osm_pois import normalize_vn_text  # noqa: E402

DATA_DIR = os.path.join(ROOT_DIR, "data", "lamdong_v1")
CURATED_CSV = os.path.join(DATA_DIR, "lamdong_curated_venues.csv")
ANCHOR_JSON = os.path.join(ROOT_DIR, "configs", "places365", "lamdong_anchor_pois.json")
OSM_JSONL = os.path.join(DATA_DIR, "lamdong_osm_pois.jsonl")
REGION_JSON = os.path.join(ROOT_DIR, "configs", "regions", "lamdong.json")
OUT_CSV = os.path.join(DATA_DIR, "lamdong_poi_master.csv")
REPORT_JSON = os.path.join(ROOT_DIR, "docs", "places365", "lamdong_v5_poi_master_report.json")

MASTER_FIELDS = [
    "poi_id", "venue_slug", "name", "aliases", "category", "group", "lat", "lon", "zone",
    "district", "fame_tier", "tier", "source", "review_status", "notes",
]

LODGING_CATS = {"hotel_or_resort", "homestay", "hotel", "resort", "hostel"}
FAMOUS_CATS = {"landmark", "viewpoint", "religious", "museum", "park", "public_space", "market"}
OSM_CANDIDATE_CATS = {"landmark", "viewpoint", "religious", "museum", "park"}

# Markets kept despite the "no district market" rule (real tourist spots)
MARKET_ALLOWLIST = {"cho da lat", "cho dem da lat", "cho bao loc"}

# Venues named in the V4-4 report that still need real coordinates from the team
PENDING_VENUES: Tuple[Tuple[str, str], ...] = (
    ("Kombi Land", ""),
    ("Chuyện Của Nắng", ""),
    ("Gió Cầu Đất", ""),
    ("Thung Lũng Đèn", ""),
    ("Phía Chân Đồi", ""),
    ("Tiệm Cà Phê Trong Rừng (Đà Lạt)", "cafe"),
    ("Cú Trên Cây", ""),
)

# Tourism keywords (normalized, no diacritics) -> priority (lower = picked first)
_KEYWORD_PRIORITY: Tuple[Tuple[str, int], ...] = (
    ("khu du lich", 0), ("kdl", 0), ("thac", 0), ("waterfall", 0), ("deo", 0), ("dinh nui", 0),
    ("nui", 1), ("doi", 1), ("ho ", 1), ("lake", 1), ("thung lung", 1), ("vuon", 1),
    ("lang ", 1), ("rung", 1), ("canh dong", 1), ("dinh ", 1), ("biet thu", 1), ("ga ", 1),
    ("thien vien", 2), ("tu vien", 2), ("chua", 2), ("nha tho", 2), ("dong", 2), ("tinh that", 2),
    ("bao tang", 2), ("cong vien", 3), ("quang truong", 3), ("tuong dai", 3), ("cau ", 3),
)
_ZONE_ORDER = {"dalat_core": 0, "baoloc_core": 1, "ql20_corridor_landmarks": 2}

# Generic words stripped before comparing names for duplicates. Multi-word phrases
# are removed first so that e.g. "Thiên Thành" keeps "thien thanh".
_GENERIC_PHRASES = (
    "thien vien", "tu vien", "nha tho", "thanh pho", "cong vien", "khach san", "ca phe", "da lat",
)
_GENERIC_TOKENS = {
    "thac", "waterfall", "falls", "fall", "ho", "lake", "chua", "pagoda", "temple",
    "church", "cathedral", "monastery", "nui", "mountain", "doi", "hill", "deo",
    "pass", "dalat", "tp", "cafe", "coffee", "tiem", "quan", "hotel", "homestay", "resort",
    "the", "and", "garden", "park",
}


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# Place-type words (normalized) -> canonical type. The FIRST type word of a name
# is its primary type: "Đèo Prenn" (pass) and "Thác Prenn" (waterfall) differ.
_TYPE_WORDS: Tuple[Tuple[str, str], ...] = (
    ("thac", "waterfall"), ("waterfall", "waterfall"), ("falls", "waterfall"),
    ("ho", "lake"), ("lake", "lake"), ("chua", "pagoda"), ("pagoda", "pagoda"), ("temple", "pagoda"),
    ("nha tho", "church"), ("church", "church"), ("cathedral", "church"),
    ("thien vien", "monastery"), ("tu vien", "monastery"), ("monastery", "monastery"),
    ("nui", "mountain"), ("mountain", "mountain"), ("doi", "hill"), ("hill", "hill"), ("hills", "hill"),
    ("deo", "pass"), ("pass", "pass"), ("cau", "bridge"), ("bridge", "bridge"),
    ("cong vien", "park"), ("park", "park"), ("vuon", "garden"), ("garden", "garden"),
    ("ga", "station"), ("station", "station"), ("cho", "market"), ("market", "market"),
    ("dinh", "palace_or_shrine"), ("biet thu", "villa"), ("villa", "villa"),
)


def core_name(name: str) -> str:
    s = " " + normalize_vn_text(name) + " "
    for ph in _GENERIC_PHRASES:
        s = s.replace(" " + ph + " ", " ")
    toks = [t for t in s.split() if t not in _GENERIC_TOKENS]
    return " ".join(toks)


def primary_type(name: str) -> str:
    """Canonical type of the first type word in the name ('' when none)."""
    toks = normalize_vn_text(name).split()
    for i in range(len(toks)):
        for word, typ in _TYPE_WORDS:
            w = word.split()
            if toks[i:i + len(w)] == w:
                return typ
    return ""


def _types_compatible(a: str, b: str) -> bool:
    ta, tb = primary_type(a), primary_type(b)
    return not ta or not tb or ta == tb


def slugify(name: str) -> str:
    return re.sub(r"\s+", "_", normalize_vn_text(name)).strip("_") or "poi"


def category_to_group(cat: str) -> str:
    c = str(cat or "").lower()
    if c == "cafe":
        return "cafe"
    if c in LODGING_CATS:
        return "lodging"
    return "landmark" if c else ""


def load_zones(region_json: str = REGION_JSON) -> List[Dict[str, Any]]:
    if not os.path.exists(region_json):
        return []
    with open(region_json, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return [z for z in cfg.get("zones") or [] if "lat_min" in z]


def zone_of(lat: Optional[float], lon: Optional[float], zones: Sequence[Dict[str, Any]]) -> str:
    if lat is None or lon is None:
        return ""
    for z in zones:
        if z["lat_min"] <= lat <= z["lat_max"] and z["lon_min"] <= lon <= z["lon_max"]:
            return str(z["zone_id"])
    return "other"


def keyword_priority(name: str) -> Optional[int]:
    n = " " + normalize_vn_text(name) + " "
    best: Optional[int] = None
    for kw, pr in _KEYWORD_PRIORITY:
        if (" " + kw) in n and (best is None or pr < best):
            best = pr
    return best


def _to_float(v: Any) -> Optional[float]:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def _name_list(rec: Dict[str, Any]) -> List[str]:
    return [rec["name"]] + [a for a in str(rec.get("aliases") or "").split("|") if a.strip()]


def _names_match(a: str, b: str) -> bool:
    """Same full normalized name, or same core name when the place types agree.
    A one-token core (e.g. 'dinh', 'prenn') only counts when both names share a primary type."""
    if normalize_vn_text(a) == normalize_vn_text(b):
        return True
    ca, cb = core_name(a), core_name(b)
    # token-set equality: "Chùa Tàu (Thiên Vương Cổ Sát)" == "Thiên Vương Cổ Sát (Chùa Tàu)"
    if not ca or set(ca.split()) != set(cb.split()) or not _types_compatible(a, b):
        return False
    if len(ca.split()) >= 2:
        return True
    ta, tb = primary_type(a), primary_type(b)
    return bool(ta) and ta == tb


def find_duplicate(rec: Dict[str, Any], kept: Sequence[Dict[str, Any]],
                   near_same_m: float = 60.0, name_radius_m: float = 1500.0,
                   same_exact_name_m: float = 6000.0) -> Optional[Tuple[Dict[str, Any], str]]:
    """Return (kept_record, reason) when `rec` is the same place as an already kept record.
    Two curated venues are never merged (the curated registry is authoritative), and
    records from different groups (landmark / cafe / lodging) are never merged."""
    lat, lon = _to_float(rec.get("lat")), _to_float(rec.get("lon"))
    rgroup = category_to_group(rec.get("category"))
    for k in kept:
        if rec.get("poi_id") and rec.get("poi_id") == k.get("poi_id"):
            return k, "same_poi_id"
        if rec.get("source") == "curated" and k.get("source") == "curated":
            continue
        klat, klon = _to_float(k.get("lat")), _to_float(k.get("lon"))
        dist = haversine_m(lat, lon, klat, klon) if None not in (lat, lon, klat, klon) else None
        # identical spot + same name: one place even if sources disagree on the category
        # (anchor "Biệt Thự Hằng Nga" = hotel, curated "... - Crazy House" = museum)
        if dist is not None and dist <= 5.0 and any(_names_match(a, b) for a in _name_list(rec) for b in _name_list(k)):
            return k, "same_name_same_spot"
        if rgroup and category_to_group(k.get("category")) and rgroup != category_to_group(k.get("category")):
            continue
        # Long features (passes, lakes, mountains) come as several OSM pieces / far
        # centroids with the same name: allow a wide radius for an exact or 2+ token core match
        if dist is not None and dist <= same_exact_name_m:
            if normalize_vn_text(rec["name"]) == normalize_vn_text(k["name"]):
                return k, f"same_exact_name ({int(dist)} m)"
            rc, kc = core_name(rec["name"]), core_name(k["name"])
            if (rc and len(rc.split()) >= 2 and set(rc.split()) == set(kc.split())
                    and _types_compatible(rec["name"], k["name"])):
                return k, f"same_core_name ({int(dist)} m)"
        if dist is not None and dist > name_radius_m:
            continue
        if any(_names_match(a, b) for a in _name_list(rec) for b in _name_list(k)):
            return k, f"same_name ({'?' if dist is None else int(dist)} m)"
        if (dist is not None and dist <= near_same_m and rgroup == "landmark"
                and _types_compatible(rec["name"], k["name"])):
            return k, f"same_spot_{int(dist)}m"
        if dist is not None and _types_compatible(rec["name"], k["name"]):
            rc, kc = core_name(rec["name"]), core_name(k["name"])
            if rc and kc and len(min(rc, kc, key=len).split()) >= 2 and (rc in kc or kc in rc):
                return k, f"name_contains ({int(dist)} m)"
    return None


def _merge_aliases(target: Dict[str, Any], extra_names: Iterable[str]) -> None:
    have = [a for a in str(target.get("aliases") or "").split("|") if a.strip()]
    seen = {normalize_vn_text(a) for a in have} | {normalize_vn_text(target["name"])}
    for n in extra_names:
        if n and normalize_vn_text(n) not in seen:
            have.append(n)
            seen.add(normalize_vn_text(n))
    target["aliases"] = "|".join(have)


def load_curated(path: str = CURATED_CSV) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.append({
                "poi_id": r["poi_id"], "venue_slug": r["venue_slug"], "name": r["name"],
                "aliases": r.get("aliases", ""), "category": r["category"], "lat": r["lat"], "lon": r["lon"],
                "district": r.get("district", ""), "source": "curated", "tier": "core",
            })
    return out


def load_anchor_pois(path: str = ANCHOR_JSON) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for a in data.get("anchors") or []:
        # wiki_query is a search phrase, not a reliable alias: keep it out of dedup
        out.append({
            "poi_id": a["poi_id"], "venue_slug": "", "name": a["name"], "aliases": "",
            "category": a.get("category", ""), "lat": a["lat"], "lon": a["lon"], "district": "",
            "source": "anchor_priority" if a.get("priority") else "anchor", "tier": "core",
            "search_query": a.get("wiki_query", ""),
        })
    return out


def load_osm(path: str = OSM_JSONL) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


_WEAK_TOKENS = {"dinh", "so", "xa", "huyen", "phuong", "thon", "khu", "moi", "cu", "lon", "nho"}


def has_distinctive_name(name: str) -> bool:
    """False for generic OSM names like 'Waterfall', 'Đỉnh núi', 'Hồ 3', 'Hồ 1019', 'Hồ Huyện Đội'."""
    toks = [t for t in core_name(name).split() if not t.isdigit() and t not in _WEAK_TOKENS]
    return any(len(t) >= 3 for t in toks)


def select_osm_candidates(osm: Sequence[Dict[str, Any]], zones: Sequence[Dict[str, Any]],
                          valid_fn=None) -> List[Dict[str, Any]]:
    """Long-tail landmark candidates: tourism keyword in name, inside a configured zone."""
    picked = []
    for o in osm:
        cat = str(o.get("category") or "")
        if cat not in OSM_CANDIDATE_CATS or str(o.get("record_status") or "ACTIVE") != "ACTIVE":
            continue
        if valid_fn is not None and not valid_fn(o):
            continue
        if not has_distinctive_name(o.get("name", "")):
            continue
        pr = keyword_priority(o.get("name", ""))
        z = zone_of(_to_float(o.get("lat")), _to_float(o.get("lon")), zones)
        if pr is None or z in ("", "other"):
            continue
        # Outside Da Lat only waterfalls / passes / resorts (0) and religious / museums (2):
        # remote peaks and numbered reservoirs have almost no tourist photos.
        if z != "dalat_core" and pr in (1, 3):
            continue
        picked.append({
            "poi_id": o["poi_id"], "venue_slug": "", "name": o["name"], "aliases": "",
            "category": cat, "lat": o["lat"], "lon": o["lon"], "district": o.get("district") or "",
            "source": "osm_longtail", "tier": "candidate", "_rank": (pr, _ZONE_ORDER.get(z, 9), o["name"]),
        })
    picked.sort(key=lambda r: r["_rank"])
    return picked


def propose_fame_tier(rec: Dict[str, Any]) -> str:
    if rec["source"] == "osm_longtail" or category_to_group(rec.get("category")) in ("cafe", "lodging"):
        return "long_tail"
    if rec["source"] in ("curated", "anchor_priority") and rec.get("category") in FAMOUS_CATS:
        return "famous"
    return "long_tail"


def build_master(curated: Sequence[Dict[str, Any]], anchors: Sequence[Dict[str, Any]],
                 osm_candidates: Sequence[Dict[str, Any]], zones: Sequence[Dict[str, Any]],
                 max_total: int = 250, pending: Sequence[Tuple[str, str]] = PENDING_VENUES) -> Dict[str, Any]:
    kept: List[Dict[str, Any]] = []
    merges: List[Dict[str, str]] = []
    dropped_markets: List[str] = []

    def _try_add(rec: Dict[str, Any]) -> bool:
        dup = find_duplicate(rec, kept)
        if dup is not None:
            k, why = dup
            _merge_aliases(k, [rec["name"]] + [a for a in str(rec.get("aliases") or "").split("|")])
            merges.append({"dropped": rec["name"], "dropped_source": rec["source"], "kept": k["name"], "reason": why})
            return False
        kept.append(dict(rec))
        return True

    for rec in curated:
        _try_add(rec)
    for rec in anchors:
        if rec.get("category") == "market" and normalize_vn_text(rec["name"]) not in MARKET_ALLOWLIST:
            dropped_markets.append(rec["name"])
            continue
        _try_add(rec)

    n_core = len(kept)
    budget = max(0, max_total - n_core - len(pending))
    osm_added = 0
    for rec in osm_candidates:
        if osm_added >= budget:
            break
        if _try_add({k: v for k, v in rec.items() if k != "_rank"}):
            osm_added += 1

    used_slugs: set = set()
    rows: List[Dict[str, Any]] = []
    for rec in kept:
        lat, lon = _to_float(rec["lat"]), _to_float(rec["lon"])
        slug = rec.get("venue_slug") or slugify(rec["name"])
        base, i = slug, 2
        while slug in used_slugs:
            slug, i = f"{base}_{i}", i + 1
        used_slugs.add(slug)
        rows.append({
            "poi_id": rec["poi_id"], "venue_slug": slug, "name": rec["name"], "aliases": rec.get("aliases", ""),
            "category": rec["category"], "group": category_to_group(rec["category"]),
            "lat": f"{lat:.6f}", "lon": f"{lon:.6f}", "zone": zone_of(lat, lon, zones),
            "district": rec.get("district", ""), "fame_tier": propose_fame_tier(rec), "tier": rec["tier"],
            "source": rec["source"], "review_status": "pending", "notes": "",
        })
    name_counts: Dict[str, int] = {}
    for r in rows:
        key = normalize_vn_text(r["name"])
        name_counts[key] = name_counts.get(key, 0) + 1
    for r in rows:
        if name_counts[normalize_vn_text(r["name"])] > 1:
            r["notes"] = "Trùng tên với POI khác ở xa (>6 km), cần xác nhận"

    for name, cat in pending:
        slug = slugify(name)
        if slug in used_slugs:
            continue
        used_slugs.add(slug)
        rows.append({
            "poi_id": f"lamdong_pending_{slug}", "venue_slug": slug, "name": name, "aliases": "",
            "category": cat, "group": category_to_group(cat), "lat": "", "lon": "", "zone": "",
            "district": "", "fame_tier": "long_tail", "tier": "core", "source": "pending_team",
            "review_status": "needs_coordinates", "notes": "Nhóm bổ sung tọa độ thật + loại hình",
        })

    def _count(key: str) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for r in rows:
            out[r[key] or "?"] = out.get(r[key] or "?", 0) + 1
        return dict(sorted(out.items()))

    summary = {
        "num_rows": len(rows),
        "num_core": sum(1 for r in rows if r["tier"] == "core"),
        "num_osm_longtail_added": osm_added,
        "num_osm_candidates_available": len(osm_candidates),
        "num_needs_coordinates": sum(1 for r in rows if r["review_status"] == "needs_coordinates"),
        "by_source": _count("source"), "by_group": _count("group"), "by_category": _count("category"),
        "by_zone": _count("zone"), "by_fame_tier_proposed": _count("fame_tier"),
        "dropped_district_markets": dropped_markets, "merged_duplicates": merges,
    }
    return {"rows": rows, "summary": summary}


def write_master(rows: Sequence[Dict[str, Any]], out_csv: str = OUT_CSV) -> None:
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MASTER_FIELDS)
        w.writeheader()
        w.writerows(rows)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build the Lam Dong V5 POI master list")
    ap.add_argument("--max-total", type=int, default=250)
    ap.add_argument("--out", default=OUT_CSV)
    ap.add_argument("--report", default=REPORT_JSON)
    args = ap.parse_args(argv)

    from src.retrieval.hcmc_localizer import is_valid_landmark_poi

    zones = load_zones()
    res = build_master(
        load_curated(), load_anchor_pois(),
        select_osm_candidates(load_osm(), zones, valid_fn=is_valid_landmark_poi),
        zones, max_total=args.max_total,
    )
    write_master(res["rows"], args.out)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(res["summary"], f, ensure_ascii=False, indent=2)
    s = dict(res["summary"])
    s["merged_duplicates"] = len(s["merged_duplicates"])
    s["dropped_district_markets"] = len(s["dropped_district_markets"])
    print(json.dumps(s, ensure_ascii=False, indent=2))
    print(f"[POI master] wrote {os.path.relpath(args.out, ROOT_DIR)} and {os.path.relpath(args.report, ROOT_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
