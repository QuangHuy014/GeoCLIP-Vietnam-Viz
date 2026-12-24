# ==============================================================================
# TOOL: Lam Dong V5 GĐ 6.1 — V5 vs ChatGPT on the same internet photos
# RESPONSIBILITY:
#   prepare : stratified sample of T1 (40 famous / 40 long_tail, 1 photo per POI,
#             long_tail split by landmark / cafe / lodging in proportion), photos
#             re-encoded WITHOUT EXIF and renamed to neutral ids (Q001.jpg ...) so
#             neither the file name nor GPS tags give the answer away. Writes the
#             answer sheet the team fills in while chatting with ChatGPT, plus the
#             ground-truth key (kept in the repo, never in the folder sent to ChatGPT).
#   v5      : runs the production LamDongPOIV5Engine (same OCR as the API) on the
#             SAME cleaned files -> docs/places365/lamdong_v5_chatgpt_compare_v5.json
#   score   : parses ChatGPT's ranked answers, matches each name to the POI master
#             list (names + aliases, accent-insensitive), flags unclear cases for a
#             human in a review sheet (override_rank wins on the next run), and
#             compares Top-1 / Top-5 with V5 (exact McNemar test on the same photos).
#
# Prompt A (main): photo + "it was taken in Lâm Đồng" (V5 also only searches Lâm Đồng).
# Prompt B (optional, 40 photos): no province hint.
#
# Usage: python tools/eval_chatgpt_comparison.py prepare
#        python tools/eval_chatgpt_comparison.py v5
#        python tools/eval_chatgpt_comparison.py score
# No SerpApi / paid API is used by this tool.
# ==============================================================================

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from tools.build_hcmc_osm_pois import haversine_meters, normalize_vn_text  # noqa: E402
from tools.collect_poi_reference_images import distinctive_tokens, ownership_score  # noqa: E402

PARENT_DIR = os.path.dirname(ROOT_DIR)
DOCS_DIR = os.path.join(ROOT_DIR, "docs", "places365")
T1_MANIFEST = os.path.join(DOCS_DIR, "eval_manifest_lamdong_v5_t1.csv")
MASTER_CSV = os.path.join(ROOT_DIR, "data", "lamdong_v1", "lamdong_poi_master.csv")
T1_IMAGES = os.path.join(PARENT_DIR, "eval_images", "lamdong_v5_test_inbox")
COMPARE_DIR = os.path.join(PARENT_DIR, "eval_images", "chatgpt_compare")
ANSWERS_CSV = os.path.join(COMPARE_DIR, "chatgpt_answers.csv")
PROTOCOL_MD = os.path.join(DOCS_DIR, "lamdong_v5_chatgpt_protocol.md")
KEY_CSV = os.path.join(DOCS_DIR, "lamdong_v5_chatgpt_compare_manifest.csv")
V5_JSON = os.path.join(DOCS_DIR, "lamdong_v5_chatgpt_compare_v5.json")
REVIEW_CSV = os.path.join(DOCS_DIR, "lamdong_v5_chatgpt_review.csv")
ANSWERS_COPY = os.path.join(DOCS_DIR, "lamdong_v5_chatgpt_answers.csv")
RESULT_JSON = os.path.join(DOCS_DIR, "lamdong_v5_chatgpt_comparison.json")

SEED = 2026
N_FAMOUS, N_LONG_TAIL, N_VARIANT_B = 40, 40, 40
RIGHT_AREA_M = 1000.0
JPEG_QUALITY = 92

PROMPT_A = ("Ảnh này được chụp ở tỉnh Lâm Đồng (Việt Nam). Đây là địa điểm cụ thể nào "
            "(tên khu du lịch / quán cà phê / khách sạn / công trình — không chỉ tên thành phố)? "
            "Hãy liệt kê tối đa 5 khả năng, xếp từ chắc chắn nhất, mỗi dòng theo dạng "
            "\"1. Tên địa điểm\". Sau danh sách có thể giải thích ngắn.")
PROMPT_B = ("Ảnh này được chụp ở địa điểm cụ thể nào (tên địa điểm, không chỉ tên thành phố)? "
            "Hãy liệt kê tối đa 5 khả năng, xếp từ chắc chắn nhất, mỗi dòng theo dạng "
            "\"1. Tên địa điểm\". Sau danh sách có thể giải thích ngắn.")

ANSWER_FIELDS = ("query_id", "image_file", "ask_variant_b", "tester", "chat_date", "model_version",
                 "web_search", "answer_A", "answer_B", "note")
KEY_FIELDS = ("query_id", "eval_id", "poi_id", "poi_name", "fame_tier", "group", "gt_lat", "gt_lon",
              "ask_variant_b", "source_file", "sha256_clean")
REVIEW_FIELDS = ("query_id", "variant", "poi_name_ref", "answer_items", "matched_pois", "auto_rank",
                 "auto_verdict", "needs_review", "review_reason", "override_rank", "reviewer_note")

# words that alone do not name a specific place (city / province / kind of place / refusal)
_NON_SPECIFIC = set(
    "da lat dalat lam dong tinh thanh pho tp city province bao loc viet nam vietnam huyen xa phuong "
    "duc trong lac duong don duong di linh ha dam rong cat tien teh huoai "
    "mot cac nhung quan ca phe cafe coffee homestay khach san hotel resort villa khu du lich vung "
    "ngoai o gan trung tam tai cua va hoac the a an in of near at the area region view "
    "nui doi ho thac rung cho nha tho chua cong vien quang truong duong pho "
    "khong biet chac chinh ro xac dinh duoc nay day la anh unknown cannot can not sure identify tim thay co the kha nang "
    "place location photo image somewhere".split())
# words in an answer that say which kind of place it is (used to break ties such as
# "Mê Linh Coffee" -> Mê Linh Coffee Garden rather than Hồ Mê Linh)
_GROUP_WORDS = {"cafe": ("cafe", "coffee", "ca phe", "tiem", "quan"),
                "lodging": ("hotel", "khach san", "resort", "homestay", "villa", "nha nghi", "hostel")}


# ------------------------------------------------------------------------------
# Data helpers
# ------------------------------------------------------------------------------
def _read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: str, fields: Sequence[str], rows: Sequence[Dict[str, Any]], bom: bool = False) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig" if bom else "utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    os.replace(tmp, path)


def load_pois(path: str = MASTER_CSV) -> List[Dict[str, Any]]:
    out = []
    for r in _read_csv(path):
        if r.get("review_status") == "rejected":
            continue
        try:
            la, lo = float(r["lat"]), float(r["lon"])
        except (KeyError, TypeError, ValueError):
            la = lo = None
        out.append(dict(r, lat=la, lon=lo))
    return out


# ------------------------------------------------------------------------------
# 1) Sampling + clean copies
# ------------------------------------------------------------------------------
def _allocate(counts: Dict[str, int], total: int) -> Dict[str, int]:
    """Largest-remainder split of `total` in proportion to `counts` (never above a group's size)."""
    n = sum(counts.values())
    if n == 0:
        return {g: 0 for g in counts}
    total = min(total, n)
    raw = {g: total * c / n for g, c in counts.items()}
    alloc = {g: min(counts[g], int(math.floor(v))) for g, v in raw.items()}
    for g in sorted(counts, key=lambda g: (-(raw[g] - math.floor(raw[g])), g)):
        if sum(alloc.values()) >= total:
            break
        if alloc[g] < counts[g]:
            alloc[g] += 1
    return alloc


def sample_queries(t1_rows: Sequence[Dict[str, str]], n_famous: int = N_FAMOUS, n_long_tail: int = N_LONG_TAIL,
                   n_variant_b: int = N_VARIANT_B, seed: int = SEED) -> List[Dict[str, Any]]:
    """1 confirmed photo per POI; famous / long_tail quotas, long_tail split by group in proportion;
    selection is random (seeded) and NEVER looks at any system's prediction."""
    import numpy as np

    rng = np.random.default_rng(seed)
    by_poi: Dict[str, List[Dict[str, str]]] = {}
    for r in sorted(t1_rows, key=lambda r: r["eval_id"]):
        if r.get("label_confidence") == "confirmed":
            by_poi.setdefault(r["poi_id"], []).append(r)
    one = {p: rs[int(rng.integers(len(rs)))] for p, rs in sorted(by_poi.items())}
    picked: List[Dict[str, str]] = []
    for tier, quota in (("famous", n_famous), ("long_tail", n_long_tail)):
        pool: Dict[str, List[str]] = {}
        for p, r in one.items():
            if r["fame_tier"] == tier:
                pool.setdefault(r["group"], []).append(p)
        alloc = _allocate({g: len(v) for g, v in pool.items()}, quota)
        for g in sorted(pool):
            ids = sorted(pool[g])
            for i in sorted(rng.permutation(len(ids))[: alloc[g]]):
                picked.append(one[ids[int(i)]])
    order = rng.permutation(len(picked))
    queries = []
    for k, i in enumerate(order, 1):
        r = picked[int(i)]
        queries.append({"query_id": f"Q{k:03d}", "eval_id": r["eval_id"], "poi_id": r["poi_id"],
                        "poi_name": r["poi_name_ref"], "fame_tier": r["fame_tier"], "group": r["group"],
                        "gt_lat": r["gt_lat"], "gt_lon": r["gt_lon"], "source_file": r["file_reference"],
                        "ask_variant_b": "no"})
    # variant B: half famous / half long_tail of the sample
    for tier in ("famous", "long_tail"):
        ids = [q for q in queries if q["fame_tier"] == tier]
        for i in rng.permutation(len(ids))[: n_variant_b // 2]:
            ids[int(i)]["ask_variant_b"] = "yes"
    return queries


def clean_copy(src: str, dst: str) -> str:
    """Upright, metadata-free RGB JPEG (no EXIF / GPS / ICC comment); returns its SHA-256."""
    from PIL import Image, ImageOps

    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        rgb = im.convert("RGB")
        bare = Image.frombytes("RGB", rgb.size, rgb.tobytes())
    buf = io.BytesIO()
    bare.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    data = buf.getvalue()
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def prepare(force: bool = False, t1_csv: str = T1_MANIFEST, images_root: str = T1_IMAGES,
            out_dir: str = COMPARE_DIR, key_csv: str = KEY_CSV) -> Dict[str, Any]:
    answers = os.path.join(out_dir, "chatgpt_answers.csv")
    if os.path.exists(answers) and not force:
        filled = [r for r in _read_csv(answers) if (r.get("answer_A") or r.get("answer_B") or "").strip()]
        if filled:
            raise SystemExit(f"{answers} already has {len(filled)} answers — refusing to overwrite (use --force)")
    queries = sample_queries(_read_csv(t1_csv))
    img_dir = os.path.join(out_dir, "images")
    if os.path.isdir(img_dir):
        shutil.rmtree(img_dir)
    for q in queries:
        q["image_file"] = f"images/{q['query_id']}.jpg"
        q["sha256_clean"] = clean_copy(os.path.join(images_root, q["source_file"]), os.path.join(out_dir, q["image_file"]))
    _write_csv(key_csv, KEY_FIELDS, queries)
    _write_csv(answers, ANSWER_FIELDS, [{"query_id": q["query_id"], "image_file": q["image_file"],
                                         "ask_variant_b": q["ask_variant_b"]} for q in queries], bom=True)
    if os.path.exists(PROTOCOL_MD):
        shutil.copyfile(PROTOCOL_MD, os.path.join(out_dir, "HUONG_DAN.md"))
    with open(os.path.join(out_dir, "prompts.txt"), "w", encoding="utf-8") as f:
        f.write("=== Câu hỏi A (mọi ảnh) ===\n" + PROMPT_A + "\n\n=== Câu hỏi B (chỉ ảnh có ask_variant_b = yes) ===\n"
                + PROMPT_B + "\n")
    summ = {"queries": len(queries), "variant_b": sum(q["ask_variant_b"] == "yes" for q in queries)}
    for k in ("fame_tier", "group"):
        summ[k] = {}
        for q in queries:
            summ[k][q[k]] = summ[k].get(q[k], 0) + 1
    return summ


# ------------------------------------------------------------------------------
# 2) V5 on the same cleaned files
# ------------------------------------------------------------------------------
def run_v5(use_ocr: bool = True, out_dir: str = COMPARE_DIR, key_csv: str = KEY_CSV, out_json: str = V5_JSON,
           engine: Any = None) -> Dict[str, Any]:
    from PIL import Image

    if engine is None:
        from src.retrieval.poi_v5_engine import LamDongPOIV5Engine
        from src.retrieval.region_config import load_region_config
        ocr = None
        if use_ocr:
            from src.core.ocr_extractor import SignboardOCRExtractor
            ocr = SignboardOCRExtractor(backend="easyocr", lazy_init=True)
        engine = LamDongPOIV5Engine(root_dir=ROOT_DIR, region_config=load_region_config("lamdong", root_dir=ROOT_DIR),
                                    enable_ocr=use_ocr, ocr_extractor=ocr)
    preds: Dict[str, Any] = {}
    t0 = time.time()
    keys = _read_csv(key_csv)
    for i, q in enumerate(keys, 1):
        with Image.open(os.path.join(out_dir, "images", f"{q['query_id']}.jpg")) as im:
            res = engine.predict_pil(im.convert("RGB"), top_k=5)
        preds[q["query_id"]] = {
            "top5": [c["poi_id"] for c in res["candidates"]],
            "top5_names": [c["name"] for c in res["candidates"]],
            "confidence_pct": [c["confidence_pct"] for c in res["candidates"]],
            "level": res["confidence"]["level"], "p_top1": res["confidence"]["p_top1"],
            "latency_ms": (res.get("v5_evidence") or {}).get("latency_ms"),
        }
        if i % 10 == 0 or i == len(keys):
            print(f"[v5] {i}/{len(keys)}  {(time.time() - t0) / i:.2f} s/photo", flush=True)
    out = {"engine": "LamDongPOIV5Engine", "ocr": bool(use_ocr), "queries": len(preds),
           "created": time.strftime("%Y-%m-%d %H:%M"), "predictions": preds}
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    return out


# ------------------------------------------------------------------------------
# 3) Parsing + name matching
# ------------------------------------------------------------------------------
_NUM_ITEM = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?\s*(\d{1,2})\s*[\.\)\:]\s*(.+)$")
_BULLET = re.compile(r"^\s*[-*•]\s+(.+)$")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_HEAD_SPLIT = re.compile(r"\s[–—-]\s|\s*[:(\[|]|\s→\s")


def _item_head(text: str) -> str:
    """The place name of a list item: the bold part if any, else the text before a dash / colon / bracket."""
    b = _BOLD.search(text)
    head = b.group(1) if b else _HEAD_SPLIT.split(text, maxsplit=1)[0]
    return re.sub(r"[*_`#]+", "", head).strip(" .,;\"'“”")


def parse_answer(raw: str, max_items: int = 5) -> List[str]:
    """Ranked place names from ChatGPT's free text (numbered list -> bullets -> first bold / first line)."""
    lines = [l for l in str(raw or "").splitlines() if l.strip()]
    items: List[Tuple[int, str]] = []
    for l in lines:
        m = _NUM_ITEM.match(l)
        if m and 1 <= int(m.group(1)) <= 10:
            items.append((int(m.group(1)), _item_head(m.group(2))))
    if not items:
        items = [(i, _item_head(m.group(1))) for i, m in enumerate((_BULLET.match(l) for l in lines), 1) if m]
    if not items and lines:
        b = _BOLD.search(raw)
        items = [(1, _item_head(b.group(0)) if b else _item_head(lines[0]))]
    out: List[str] = []
    for _, name in items:
        if name and name not in out:
            out.append(name)
    return out[:max_items]


def is_non_specific(item: str) -> bool:
    toks = [t for t in normalize_vn_text(item).split() if not t.isdigit()]
    return all(t in _NON_SPECIFIC for t in toks)


def _strip_kind_words(padded_norm: str) -> str:
    s = padded_norm
    for words in _GROUP_WORDS.values():
        for w in words:
            s = s.replace(f" {w} ", " ")
    return re.sub(r"\s+", " ", s).strip()


def match_item(item: str, pois: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """-> {"status": matched|ambiguous|generic|unmatched, "poi_ids": [...best...]}"""
    best, ids = 0.0, []
    norm = " " + normalize_vn_text(item) + " "
    pois_by_group = {p["poi_id"]: p.get("group") for p in pois}
    for p in pois:
        s = ownership_score(item, p)
        if s <= 0:
            continue
        toks = distinctive_tokens(p["name"])
        full = normalize_vn_text(p["name"])
        # one short distinctive word alone ("lang" of "Hồ Lắng") is too ambiguous without the full name
        if s < 1.5 and len(toks) == 1 and len(toks[0]) <= 4 and f" {full} " not in norm:
            continue
        if s > best + 1e-9:
            best, ids = s, [p["poi_id"]]
        elif abs(s - best) <= 1e-9:
            ids.append(p["poi_id"])
    if not ids:  # "Khách sạn Dalat Palace" vs "Dalat Palace Hotel": compare names without the kind-of-place words
        bare_item = " " + _strip_kind_words(norm) + " "
        for p in pois:
            for n in [p["name"]] + [a for a in str(p.get("aliases") or "").split("|") if a.strip()]:
                bare = _strip_kind_words(" " + normalize_vn_text(n) + " ")
                if (len(bare.split()) >= 2 and not is_non_specific(bare) and f" {bare} " in bare_item
                        and p["poi_id"] not in ids):
                    ids.append(p["poi_id"])
    if len(ids) > 1:
        groups = [g for g, words in _GROUP_WORDS.items() if any(f" {w} " in norm for w in words)]
        if len(groups) == 1:
            same = [i for i in ids if pois_by_group.get(i) == groups[0]]
            if len(same) == 1:
                ids = same
    if ids:
        return {"status": "matched" if len(ids) == 1 else "ambiguous", "poi_ids": ids}
    return {"status": "generic" if is_non_specific(item) else "unmatched", "poi_ids": []}


def score_answer(raw: str, gt: Dict[str, Any], pois_by_id: Dict[str, Dict[str, Any]],
                 pois: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    items = parse_answer(raw)
    matches = [match_item(it, pois) for it in items]
    rank, reasons = 0, []
    for r, m in enumerate(matches, 1):
        if gt["poi_id"] in m["poi_ids"]:
            rank = r
            if m["status"] == "ambiguous":
                reasons.append(f"#{r} ambiguous name")
            break
    if not items:
        verdict = "NO_ANSWER"
    elif rank == 1:
        verdict = "EXACT"
    elif matches[0]["status"] == "generic":
        verdict = "GENERIC"
    else:
        verdict = "WRONG"
        top = [pois_by_id[i] for i in matches[0]["poi_ids"] if i in pois_by_id]
        try:
            gla, glo = float(gt["gt_lat"]), float(gt["gt_lon"])
            if top and all(p["lat"] is not None for p in top) and min(
                    haversine_meters(gla, glo, p["lat"], p["lon"]) for p in top) <= RIGHT_AREA_M:
                verdict = "RIGHT_AREA"
        except (TypeError, ValueError):
            pass
    if rank == 0:
        for r, (it, m) in enumerate(zip(items, matches), 1):
            if m["status"] == "unmatched":
                reasons.append(f"#{r} name not in POI list: {it}")
            elif m["status"] == "ambiguous":
                reasons.append(f"#{r} ambiguous name")
    if items and not any(_NUM_ITEM.match(l) for l in str(raw).splitlines()):
        reasons.append("no numbered list (parsed the first name only)")
    return {"items": items, "matches": matches, "rank": rank, "verdict": verdict, "reasons": reasons}


# ------------------------------------------------------------------------------
# 4) Metrics
# ------------------------------------------------------------------------------
def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> Dict[str, Any]:
    """Two-sided exact McNemar (binomial on the discordant pairs)."""
    b = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    c = sum(1 for x, y in zip(a_correct, b_correct) if y and not x)
    n = b + c
    if n == 0:
        return {"a_only": b, "b_only": c, "p_value": 1.0}
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return {"a_only": b, "b_only": c, "p_value": round(min(1.0, p), 4)}


def _pct(xs: Sequence[bool]) -> Optional[float]:
    return round(100.0 * sum(xs) / len(xs), 2) if xs else None


def _block(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {"n": len(rows),
            "v5_top1": _pct([r["v5_rank"] == 1 for r in rows]),
            "v5_top5": _pct([1 <= r["v5_rank"] <= 5 for r in rows]),
            "gpt_top1": _pct([r["rank"] == 1 for r in rows]),
            "gpt_top5": _pct([1 <= r["rank"] <= 5 for r in rows]),
            "gpt_right_area_top1": _pct([r["verdict"] == "RIGHT_AREA" for r in rows]),
            "gpt_generic": _pct([r["verdict"] in ("GENERIC", "NO_ANSWER") for r in rows])}


def compare(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out = {"all": _block(rows),
           "by_fame_tier": {t: _block([r for r in rows if r["fame_tier"] == t]) for t in ("famous", "long_tail")},
           "by_group": {g: _block([r for r in rows if r["group"] == g]) for g in ("landmark", "cafe", "lodging")}}
    out["mcnemar_top1"] = mcnemar_exact([r["v5_rank"] == 1 for r in rows], [r["rank"] == 1 for r in rows])
    out["mcnemar_top5"] = mcnemar_exact([1 <= r["v5_rank"] <= 5 for r in rows], [1 <= r["rank"] <= 5 for r in rows])
    for t in ("famous", "long_tail"):
        sub = [r for r in rows if r["fame_tier"] == t]
        out["by_fame_tier"][t]["mcnemar_top5"] = mcnemar_exact([1 <= r["v5_rank"] <= 5 for r in sub],
                                                               [1 <= r["rank"] <= 5 for r in sub])
    return out


def markdown_table(res: Dict[str, Any], label: str) -> str:
    lines = [f"| {label} | n | V5 Top-1 | ChatGPT Top-1 | V5 Top-5 | ChatGPT Top-5 | ChatGPT đúng khu (Top-1 sai tên) | ChatGPT chung chung |",
             "|---|---|---|---|---|---|---|---|"]

    def _row(name: str, b: Dict[str, Any]) -> str:
        f = lambda v: "—" if v is None else f"{v:.1f}"  # noqa: E731
        return (f"| {name} | {b['n']} | {f(b['v5_top1'])} | {f(b['gpt_top1'])} | {f(b['v5_top5'])} | "
                f"{f(b['gpt_top5'])} | {f(b['gpt_right_area_top1'])} | {f(b['gpt_generic'])} |")

    lines.append(_row("Tất cả", res["all"]))
    for t, b in res["by_fame_tier"].items():
        lines.append(_row(t, b))
    for g, b in res["by_group"].items():
        if b["n"]:
            lines.append(_row(g, b))
    m1, m5 = res["mcnemar_top1"], res["mcnemar_top5"]
    lines.append(f"\nMcNemar Top-1: V5 đúng riêng {m1['a_only']} / ChatGPT đúng riêng {m1['b_only']}, p = {m1['p_value']}; "
                 f"Top-5: {m5['a_only']} / {m5['b_only']}, p = {m5['p_value']}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------
# 5) Score
# ------------------------------------------------------------------------------
def score(answers_csv: str = ANSWERS_CSV, key_csv: str = KEY_CSV, v5_json: str = V5_JSON,
          review_csv: str = REVIEW_CSV, out_json: str = RESULT_JSON, master_csv: str = MASTER_CSV,
          answers_copy: Optional[str] = ANSWERS_COPY) -> Dict[str, Any]:
    keys = {r["query_id"]: r for r in _read_csv(key_csv)}
    answers = {r["query_id"]: r for r in _read_csv(answers_csv)}
    with open(v5_json, "r", encoding="utf-8") as f:
        v5 = json.load(f)["predictions"]
    pois = load_pois(master_csv)
    pois_by_id = {p["poi_id"]: p for p in pois}
    old = {(r["query_id"], r["variant"]): r for r in _read_csv(review_csv)} if os.path.exists(review_csv) else {}

    review_rows, scored = [], {"A": [], "B": []}
    for qid, gt in sorted(keys.items()):
        a = answers.get(qid, {})
        v5_top = (v5.get(qid) or {}).get("top5", [])
        v5_rank = v5_top.index(gt["poi_id"]) + 1 if gt["poi_id"] in v5_top else 0
        for var in ("A", "B"):
            raw = str(a.get(f"answer_{var}") or "").strip()
            if not raw:
                continue
            s = score_answer(raw, gt, pois_by_id, pois)
            prev = old.get((qid, var), {})
            ov = str(prev.get("override_rank") or "").strip()
            rank = int(ov) if ov.isdigit() else s["rank"]
            verdict = s["verdict"]
            if ov.isdigit():
                verdict = "EXACT" if rank == 1 else (verdict if verdict != "EXACT" else "WRONG")
            review_rows.append({
                "query_id": qid, "variant": var, "poi_name_ref": gt["poi_name"],
                "answer_items": " | ".join(s["items"]),
                "matched_pois": " | ".join(",".join(pois_by_id[i]["name"] for i in m["poi_ids"]) or m["status"]
                                           for m in s["matches"]),
                "auto_rank": s["rank"], "auto_verdict": s["verdict"],
                "needs_review": "yes" if s["reasons"] else "", "review_reason": "; ".join(s["reasons"]),
                "override_rank": ov, "reviewer_note": prev.get("reviewer_note", ""),
            })
            scored[var].append({"query_id": qid, "fame_tier": gt["fame_tier"], "group": gt["group"],
                                "rank": rank, "verdict": verdict, "v5_rank": v5_rank})
    _write_csv(review_csv, REVIEW_FIELDS, review_rows, bom=True)
    if answers_copy and os.path.abspath(answers_copy) != os.path.abspath(answers_csv):
        shutil.copyfile(answers_csv, answers_copy)

    meta = {"model_version": sorted({a.get("model_version", "") for a in answers.values() if a.get("model_version")}),
            "web_search": sorted({a.get("web_search", "") for a in answers.values() if a.get("web_search")}),
            "chat_date": sorted({a.get("chat_date", "") for a in answers.values() if a.get("chat_date")})}
    result = {"created": time.strftime("%Y-%m-%d %H:%M"), "queries": len(keys), "chatgpt": meta,
              "v5_ocr": None, "prompt_A": PROMPT_A, "prompt_B": PROMPT_B,
              "answered": {v: len(rs) for v, rs in scored.items()},
              "needs_review": sum(1 for r in review_rows if r["needs_review"] and not r["override_rank"]),
              "variant_A": compare(scored["A"]) if scored["A"] else None,
              "variant_B": compare(scored["B"]) if scored["B"] else None,
              "per_query": scored}
    with open(v5_json, "r", encoding="utf-8") as f:
        result["v5_ocr"] = json.load(f).get("ocr")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Lam Dong V5 vs ChatGPT comparison (GĐ 6.1)")
    ap.add_argument("cmd", choices=["prepare", "v5", "score"])
    ap.add_argument("--force", action="store_true", help="prepare: overwrite an answer sheet that has answers")
    ap.add_argument("--no-ocr", action="store_true", help="v5: run without signboard OCR")
    ap.add_argument("--answers", default=ANSWERS_CSV)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        print(json.dumps(prepare(force=args.force), ensure_ascii=False, indent=1))
        print(f"-> {COMPARE_DIR}")
    elif args.cmd == "v5":
        out = run_v5(use_ocr=not args.no_ocr)
        keys = {r["query_id"]: r for r in _read_csv(KEY_CSV)}
        p = out["predictions"]
        t1 = sum(p[q]["top5"][:1] == [keys[q]["poi_id"]] for q in p)
        t5 = sum(keys[q]["poi_id"] in p[q]["top5"] for q in p)
        print(f"V5 on {len(p)} photos: Top-1 {100 * t1 / len(p):.1f} %  Top-5 {100 * t5 / len(p):.1f} %")
    else:
        res = score(answers_csv=args.answers)
        print(f"answered: {res['answered']}  needs_review (no override yet): {res['needs_review']}")
        for var in ("A", "B"):
            if res[f"variant_{var}"]:
                print("\n" + markdown_table(res[f"variant_{var}"], f"Câu hỏi {var}"))
        print(f"\n-> {RESULT_JSON}\n-> {REVIEW_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
