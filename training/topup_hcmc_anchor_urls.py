# ==============================================================================
# TOOL: Polite Top-Up for Missing Priority HCMC Visual Anchor URLs (0 .jpg saved)
# RESPONSIBILITY: Fill priority anchors skipped due to Wikimedia 429 rate-limits
# ==============================================================================

import json
import os
import sys
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from training.collect_hcmc_poi_centric import (
    load_excluded_eval_titles_and_urls,
    search_wikimedia_for_anchor,
)


def main() -> None:
    anchors_path = os.path.join(ROOT_DIR, "configs", "places365", "hcmc_anchor_pois.json")
    cfg_path = os.path.join(ROOT_DIR, "configs", "places365", "hcmc_training_config.json")
    urls_path = os.path.join(ROOT_DIR, "training", "data_meta", "hcmc_anchor_urls.json")

    with open(anchors_path, "r", encoding="utf-8") as f:
        anchors = json.load(f)["anchors"]
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    allowed_lic = {x.strip().lower() for x in cfg["wikimedia"]["license_whitelist"]}
    excluded_titles, excluded_urls = load_excluded_eval_titles_and_urls(ROOT_DIR)

    if os.path.exists(urls_path):
        with open(urls_path, "r", encoding="utf-8") as f:
            anchor_urls = json.load(f)
    else:
        anchor_urls = {}

    missing = [a for a in anchors if a.get("priority") and a["poi_id"] not in anchor_urls]
    print(f"[Top-Up] Existing anchors={len(anchor_urls)} | Missing priority anchors={len(missing)}", flush=True)

    added = 0
    for idx, anc in enumerate(missing, start=1):
        pid = anc["poi_id"]
        # Try curated wiki_query first, then shorter Vietnamese name fallback
        queries = [str(anc["wiki_query"])]
        if anc["name"] not in queries:
            queries.append(str(anc["name"]))

        hits = []
        for q in queries:
            hits = search_wikimedia_for_anchor(
                query=q,
                lat=float(anc["lat"]),
                lon=float(anc["lon"]),
                allowed_lic=allowed_lic,
                excluded_titles=excluded_titles,
                excluded_urls=excluded_urls,
                max_results=8,
            )
            time.sleep(1.8)
            if hits:
                break

        if hits:
            anchor_urls[pid] = {
                "poi_id": pid,
                "name": anc["name"],
                "category": anc["category"],
                "lat": float(anc["lat"]),
                "lon": float(anc["lon"]),
                "urls": [h["image_url"] for h in hits],
            }
            added += 1
            print(f"  [{idx}/{len(missing)}] +OK {anc['name']} ({len(hits)} urls)", flush=True)
        else:
            print(f"  [{idx}/{len(missing)}] -0  {anc['name']}", flush=True)

        if idx % 5 == 0 or idx == len(missing):
            with open(urls_path, "w", encoding="utf-8") as f:
                json.dump(anchor_urls, f, ensure_ascii=False, indent=2)

    print(f"[Top-Up Done] Added {added} anchors | Total anchors with URLs={len(anchor_urls)}")


if __name__ == "__main__":
    main()
