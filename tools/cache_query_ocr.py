# ==============================================================================
# TOOL: Lam Dong V5-4 — cache EasyOCR lines for every VAL / T1 / T4 query photo
# RESPONSIBILITY: OCR is the slowest signal on CPU (~1-3 s / photo), so it is run
#                 once and stored in ..\poi_gallery_cache\ocr_lines.json
#                 (cand_id -> [{"text", "confidence", "bbox_area_ratio"}]).
#                 Resumable: photos already in the cache are skipped.
# Usage: python tools/cache_query_ocr.py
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

from tools.bench_poi_retrieval import CACHE_DIR, load_sets  # noqa: E402

OCR_CACHE = os.path.join(CACHE_DIR, "ocr_lines.json")


def load_ocr_cache(path: str = OCR_CACHE) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def main() -> int:
    from PIL import Image
    from src.core.ocr_extractor import SignboardOCRExtractor

    sets = load_sets()
    rows = sets["val"] + sets["t1"] + sets["t4"]
    cache = load_ocr_cache()
    todo = [r for r in rows if r["cand_id"] not in cache]
    print(f"[OCR] {len(rows)} query photos, {len(todo)} to process", flush=True)
    ocr = SignboardOCRExtractor(backend="easyocr", lazy_init=True)
    t0 = time.time()
    for i, r in enumerate(todo, 1):
        img = Image.open(os.path.join(CACHE_DIR, "images", r["file"])).convert("RGB")
        try:
            lines = ocr.extract_lines_detailed(img)
        except Exception as e:  # keep going; an empty result is a valid "no text"
            print(f"  [WARN] {r['cand_id']}: {type(e).__name__}", flush=True)
            lines = []
        cache[r["cand_id"]] = [{k: l.get(k) for k in ("text", "confidence", "bbox_area_ratio")} for l in lines]
        if i % 25 == 0 or i == len(todo):
            tmp = OCR_CACHE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False)
            os.replace(tmp, OCR_CACHE)
            print(f"[OCR] {i}/{len(todo)}  {(time.time() - t0) / i:.2f} s/photo", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
