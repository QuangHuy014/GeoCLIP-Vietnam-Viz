# ==============================================================================
# TOOL: Controlled Wikimedia Commons Evaluation Image Collector (P5 Task 2)
# RESPONSIBILITY: Download licensed CC0/PD/CC-BY/CC-BY-SA images, strip EXIF, dedup dHash
# ==============================================================================

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.image_input import InvalidImageError, decode_image_bytes
from src.evaluation.poi_v2_benchmark import compute_dhash, hamming_hex

WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "VivuPlanCapstoneEval/1.0 (https://github.com/UIT-VNUHCM; mailto:capstone-eval@example.org) Python-urllib/3.13"
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
BAD_TITLE_KEYWORDS = (
    "logo", "icon", "map", "diagram", "flag", "coat of arms",
    "stamp", "plan", "blueprint", "svg", "chart", "locator",
)

ATTR_FIELDS = [
    "image_uid", "file_rel", "query_id", "group_id", "preferred_split",
    "catalog_membership", "known_poi_id", "recognizable", "gt_category",
    "gt_region", "gt_lat", "gt_lon", "wikimedia_title", "source_url",
    "author", "license", "sha256", "dhash", "width", "height",
]


def normalize_license(raw: str) -> str:
    return re.sub(r"\s+", " ", (raw or "").strip())


def is_license_allowed(meta: Dict[str, Any], whitelist: Set[str]) -> Tuple[bool, str]:
    non_free = str((meta.get("NonFree") or {}).get("value", "")).strip().lower()
    if non_free == "true":
        return False, "NON_FREE"
    lic = normalize_license((meta.get("LicenseShortName") or {}).get("value", ""))
    if not lic:
        return False, "MISSING_LICENSE"
    allowed_norm = {normalize_license(w).lower() for w in whitelist}
    if lic.lower() in allowed_norm:
        return True, lic
    return False, lic


def clean_artist_text(meta: Dict[str, Any]) -> str:
    raw = str((meta.get("Artist") or {}).get("value", "Unknown"))
    text = re.sub(r"<[^>]+>", " ", raw)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:200] if text else "Unknown"


def is_candidate_metadata_valid(
    title: str,
    info: Dict[str, Any],
    catalog_membership: str,
) -> Tuple[bool, str]:
    mime = str(info.get("mime", "")).lower()
    if mime not in ALLOWED_MIMES:
        return False, f"BAD_MIME:{mime}"

    width = int(info.get("width") or 0)
    height = int(info.get("height") or 0)
    if width < 320 or height < 240:
        return False, f"TOO_SMALL:{width}x{height}"
    aspect = width / float(height)
    if aspect < 0.35 or aspect > 3.0:
        return False, f"BAD_ASPECT:{aspect:.2f}"

    if catalog_membership != "non_place_ood":
        lower_title = title.lower()
        for kw in BAD_TITLE_KEYWORDS:
            if re.search(rf"\b{re.escape(kw)}\b", lower_title):
                return False, f"BAD_TITLE_KEYWORD:{kw}"

    return True, "OK"


def http_get_bytes(url: str, timeout: int = 25, max_retries: int = 5) -> bytes:
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt + 1 < max_retries:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    wait_s = float(ra) + 2.0 if ra else 8.0 * (2 ** attempt)
                except ValueError:
                    wait_s = 8.0 * (2 ** attempt)
                time.sleep(min(wait_s, 60.0))
                continue
            raise
        except urllib.error.URLError:
            if attempt + 1 < max_retries:
                time.sleep(2.0 * (2 ** attempt))
                continue
            raise
    raise RuntimeError(f"Failed after {max_retries} retries: {url}")


def search_wikimedia_candidates(query: str, limit: int = 12) -> List[Dict[str, Any]]:
    params = urllib.parse.urlencode({
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrlimit": str(min(max(limit, 1), 50)),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": "1280",
    })
    raw = http_get_bytes(f"{WIKIMEDIA_API}?{params}")
    payload = json.loads(raw.decode("utf-8"))
    pages = list((payload.get("query") or {}).get("pages", {}).values())
    pages.sort(key=lambda p: p.get("index", 9999))
    return pages


def collect_images(
    plan_path: str,
    out_dir: str,
    resume: bool = True,
    dry_run: bool = False,
    max_total: Optional[int] = None,
) -> Dict[str, Any]:
    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)

    whitelist = set(plan["license_whitelist"])
    queries = plan["queries"]

    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    attr_path = os.path.join(out_dir, "attributions.csv")
    log_path = os.path.join(out_dir, "download_log.jsonl")

    seen_sha: Set[str] = set()
    seen_dhashes: List[str] = []
    seen_titles: Set[str] = set()
    query_counts = Counter()
    existing_rows: List[Dict[str, str]] = []
    next_uid = 1

    if resume and os.path.exists(attr_path):
        with open(attr_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing_rows.append(row)
                if row.get("sha256"):
                    seen_sha.add(row["sha256"])
                if row.get("dhash"):
                    seen_dhashes.append(row["dhash"])
                if row.get("wikimedia_title"):
                    seen_titles.add(row["wikimedia_title"])
                query_counts[row["query_id"]] += 1
                try:
                    num = int(row["image_uid"].split("_")[1])
                    next_uid = max(next_uid, num + 1)
                except Exception:
                    pass

    write_header = not os.path.exists(attr_path) or not resume
    attr_file = open(attr_path, "a" if (resume and os.path.exists(attr_path)) else "w", encoding="utf-8", newline="")
    writer = csv.DictWriter(attr_file, fieldnames=ATTR_FIELDS)
    if write_header:
        writer.writeheader()
        attr_file.flush()

    log_file = open(log_path, "a" if resume else "w", encoding="utf-8")

    saved_this_run = 0
    total_count = len(existing_rows)

    def _log(evt: Dict[str, Any]) -> None:
        log_file.write(json.dumps(evt, ensure_ascii=False) + "\n")
        log_file.flush()

    try:
        for q in queries:
            if max_total is not None and total_count >= max_total:
                break
            qid = q["query_id"]
            target = int(q["target_count"])
            have = query_counts[qid]
            if have >= target:
                continue

            limit = min(max(target * 5, 10), 40)
            try:
                pages = search_wikimedia_candidates(q["search_query"], limit=limit)
            except Exception as exc:
                _log({"query_id": qid, "event": "SEARCH_ERROR", "error": str(exc)})
                time.sleep(1.0)
                continue

            for page in pages:
                if query_counts[qid] >= target:
                    break
                if max_total is not None and total_count >= max_total:
                    break

                title = page.get("title", "")
                if title in seen_titles:
                    _log({"query_id": qid, "title": title, "event": "REJECT_DUP_TITLE"})
                    continue

                infos = page.get("imageinfo") or []
                if not infos:
                    continue
                info = infos[0]

                ok_meta, meta_reason = is_candidate_metadata_valid(title, info, q["catalog_membership"])
                if not ok_meta:
                    _log({"query_id": qid, "title": title, "event": "REJECT_META", "reason": meta_reason})
                    continue

                extmeta = info.get("extmetadata") or {}
                ok_lic, lic_val = is_license_allowed(extmeta, whitelist)
                if not ok_lic:
                    _log({"query_id": qid, "title": title, "event": "REJECT_LICENSE", "license": lic_val})
                    continue

                thumb_w = int(info.get("thumbwidth") or 0)
                dl_url = info.get("thumburl") if (info.get("thumburl") and thumb_w >= 640) else info.get("url")
                if not dl_url:
                    continue

                if dry_run:
                    _log({"query_id": qid, "title": title, "event": "DRY_RUN_OK", "license": lic_val, "url": dl_url})
                    query_counts[qid] += 1
                    seen_titles.add(title)
                    continue

                try:
                    raw_bytes = http_get_bytes(dl_url)
                    clean_img = decode_image_bytes(raw_bytes)
                except (InvalidImageError, Exception) as exc:
                    _log({"query_id": qid, "title": title, "event": "REJECT_DOWNLOAD_OR_DECODE", "error": str(exc)})
                    time.sleep(0.2)
                    continue

                # Re-encode stripped RGB JPEG so saved bytes have zero EXIF
                buf = io.BytesIO()
                clean_img.save(buf, format="JPEG", quality=92)
                clean_bytes = buf.getvalue()
                sha = hashlib.sha256(clean_bytes).hexdigest()
                if sha in seen_sha:
                    _log({"query_id": qid, "title": title, "event": "REJECT_EXACT_SHA"})
                    continue

                dhash = compute_dhash(clean_img)
                if any(hamming_hex(dhash, h) <= 4 for h in seen_dhashes):
                    _log({"query_id": qid, "title": title, "event": "REJECT_NEAR_DUP_DHASH", "dhash": dhash})
                    continue

                uid = f"IMG_{next_uid:04d}"
                next_uid += 1
                file_rel = f"images/{uid}.jpg"
                out_path = os.path.join(out_dir, "images", f"{uid}.jpg")
                with open(out_path, "wb") as f_out:
                    f_out.write(clean_bytes)

                row_out = {
                    "image_uid": uid,
                    "file_rel": file_rel,
                    "query_id": qid,
                    "group_id": q["group_id"],
                    "preferred_split": q.get("preferred_split", "auto"),
                    "catalog_membership": q["catalog_membership"],
                    "known_poi_id": q.get("known_poi_id", ""),
                    "recognizable": str(q.get("recognizable", False)).lower(),
                    "gt_category": q.get("gt_category", ""),
                    "gt_region": q.get("gt_region", "UNRESOLVED"),
                    "gt_lat": str(q.get("gt_lat", "")),
                    "gt_lon": str(q.get("gt_lon", "")),
                    "wikimedia_title": title,
                    "source_url": info.get("descriptionurl") or dl_url,
                    "author": clean_artist_text(extmeta),
                    "license": lic_val,
                    "sha256": sha,
                    "dhash": dhash,
                    "width": clean_img.width,
                    "height": clean_img.height,
                }
                writer.writerow(row_out)
                attr_file.flush()

                seen_sha.add(sha)
                seen_dhashes.append(dhash)
                seen_titles.add(title)
                query_counts[qid] += 1
                saved_this_run += 1
                total_count += 1
                _log({"query_id": qid, "image_uid": uid, "event": "SAVED", "license": lic_val, "title": title})
                time.sleep(1.5)

            print(f"[{qid}] {query_counts[qid]}/{target} ({q['search_query']}) | total={total_count}", flush=True)
            time.sleep(5.0)
    finally:
        attr_file.close()
        log_file.close()

    return {
        "total_images": total_count,
        "saved_this_run": saved_this_run,
        "out_dir": out_dir,
    }


def main():
    parser = argparse.ArgumentParser(description="Collect licensed Wikimedia images for P5 evaluation")
    parser.add_argument("--plan", default=os.path.join(root_dir, "configs", "places365", "eval_query_plan.json"))
    parser.add_argument("--out-dir", default=os.path.abspath(os.path.join(root_dir, "..", "eval_images", "v1_wikimedia")))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-total", type=int, default=None)
    args = parser.parse_args()

    res = collect_images(
        plan_path=args.plan,
        out_dir=args.out_dir,
        resume=args.resume,
        dry_run=args.dry_run,
        max_total=args.max_total,
    )
    print("[OK] Collection finished:", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
