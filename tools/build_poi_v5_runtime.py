# ==============================================================================
# TOOL: Lam Dong V5-5 — build the runtime artifacts of the POI retrieval engine
# RESPONSIBILITY: Package everything LamDongPOIV5Engine needs into
#                 weights/lamdong_v5/ (no raw photo is shipped):
#                   poi_gallery_megaloc_lora_fp16.npy / _meta.json  gallery vectors
#                   poi_meta.json        supported POIs: name, aliases, category,
#                                        Vietnamese category label, group, lat/lon,
#                                        district, address
#                   megaloc_lora_poi.pt  team LoRA checkpoint (GĐ 3)
#                   poi_reranker.json    calibrated re-ranker (GĐ 4, runtime model)
#                   v5_runtime_manifest.json  SHA-256 of every file + provenance
# Usage: python tools/build_poi_v5_runtime.py
# ==============================================================================

import csv
import hashlib
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.retrieval.poi_gallery_index import PoiGalleryIndex  # noqa: E402
from tools.bench_poi_retrieval import CACHE_DIR, MASTER_CSV, load_sets  # noqa: E402

OUT_DIR = os.path.join(ROOT_DIR, "weights", "lamdong_v5")
DATA_DIR = os.path.join(ROOT_DIR, "data", "lamdong_v1")
BACKBONE = "megaloc_lora"

CATEGORY_LABEL_VI = {
    "landmark": "Địa danh tham quan", "viewpoint": "Điểm ngắm cảnh thiên nhiên", "religious": "Chùa / Nhà thờ / Thiền viện",
    "museum": "Bảo tàng / Di tích", "park": "Công viên / Khu du lịch", "public_space": "Quảng trường",
    "market": "Chợ", "cafe": "Quán cà phê", "hotel_or_resort": "Khách sạn / Resort", "homestay": "Homestay",
}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _addresses() -> Dict[str, Dict[str, str]]:
    """Best known address / district per poi_id from the curated venues and the OSM catalog."""
    out: Dict[str, Dict[str, str]] = {}
    osm = os.path.join(DATA_DIR, "lamdong_osm_pois.jsonl")
    if os.path.exists(osm):
        with open(osm, "r", encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                out[o["poi_id"]] = {"address": o.get("address") or "", "district": o.get("district") or "",
                                    "ward": o.get("ward") or ""}
    cur = os.path.join(DATA_DIR, "lamdong_curated_venues.csv")
    with open(cur, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            prev = out.get(r["poi_id"], {})
            out[r["poi_id"]] = {"address": r.get("address") or prev.get("address", ""),
                                "district": r.get("district") or prev.get("district", ""), "ward": prev.get("ward", "")}
    return out


def build() -> Dict[str, Any]:
    sets = load_sets()
    g = sets["gallery"]
    emb_path = os.path.join(CACHE_DIR, "emb", f"{BACKBONE}.npz")
    emb = {k: v.astype(np.float32) for k, v in np.load(emb_path).items()} if os.path.exists(emb_path) else {}
    if any(r["cand_id"] not in emb for r in g):  # a POI added later: embed its photos with the team LoRA (CPU ok)
        from tools.bench_poi_retrieval import embed_rows
        os.environ.setdefault("V5_MEGALOC_LORA", os.path.join(OUT_DIR, "megaloc_lora_poi.pt"))
        emb, _ = embed_rows(g, BACKBONE, os.path.join(CACHE_DIR, "images"), CACHE_DIR)
    index = PoiGalleryIndex(np.stack([emb[r["cand_id"]] for r in g]), [r["poi_id"] for r in g],
                            [r["cand_id"] for r in g], backbone=BACKBONE)
    index.save(OUT_DIR, name="poi_gallery")

    addr = _addresses()
    in_index = set(index.pois)
    with open(MASTER_CSV, "r", encoding="utf-8-sig", newline="") as f:
        master = [r for r in csv.DictReader(f) if r["poi_id"] in in_index]
    pois: List[Dict[str, Any]] = []
    for r in master:
        a = addr.get(r["poi_id"], {})
        pois.append({
            "poi_id": r["poi_id"], "venue_slug": r["venue_slug"], "name": r["name"],
            "aliases": [x for x in r["aliases"].split("|") if x], "category": r["category"],
            "category_label": CATEGORY_LABEL_VI.get(r["category"], "Địa điểm tham quan"), "group": r["group"],
            "fame_tier": r["fame_tier"], "lat": float(r["lat"]), "lon": float(r["lon"]),
            "district": r.get("district") or a.get("district", ""), "address": a.get("address", ""),
            "ward": a.get("ward", ""), "province": "Tỉnh Lâm Đồng",
        })
    meta_path = os.path.join(OUT_DIR, "poi_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"region_id": "lamdong", "pois": pois}, f, ensure_ascii=False, indent=1)

    files = ["poi_gallery_megaloc_lora_fp16.npy", "poi_gallery_megaloc_lora_meta.json", "poi_meta.json",
             "megaloc_lora_poi.pt", "poi_reranker.json"]
    missing = [fn for fn in files if not os.path.exists(os.path.join(OUT_DIR, fn))]
    if missing:
        raise SystemExit(f"missing runtime artifacts: {missing}")
    with open(os.path.join(OUT_DIR, "megaloc_lora_poi.json"), "r", encoding="utf-8") as f:
        train = json.load(f)
    with open(os.path.join(OUT_DIR, "poi_reranker.json"), "r", encoding="utf-8") as f:
        rr = json.load(f)
    manifest = {
        "schema_version": "lamdong_v5_runtime_v1.0", "region_id": "lamdong", "engine": "poi_retrieval_v5",
        "backbone": BACKBONE, "gallery_photos": len(index), "gallery_pois": len(index.pois),
        "lora_best_epoch": train.get("best_epoch"), "reranker_ablation": rr.get("ablation"),
        "confidence_tiers": rr.get("confidence_tiers", {"high": 0.6, "medium": 0.2}),
        "artifacts_sha256": {fn: _sha256(os.path.join(OUT_DIR, fn)) for fn in files},
    }
    with open(os.path.join(OUT_DIR, "v5_runtime_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return {k: v for k, v in manifest.items() if k != "artifacts_sha256"} | {
        "files": files, "npy_mb": round(os.path.getsize(os.path.join(OUT_DIR, files[0])) / 1e6, 1),
        "pois_with_address": sum(1 for p in pois if p["address"]), "pois_with_district": sum(1 for p in pois if p["district"])}


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
