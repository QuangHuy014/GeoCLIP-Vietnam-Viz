# ==============================================================================
# TOOL: Eval Manifest Builder & Zero-Leakage Auditor (V4-4 -> V5)
# RESPONSIBILITY:
#   1) build       : scan an eval image folder (outside the repo) and write a
#                    manifest CSV with sha256 + dhash + ground truth taken from
#                    curated venues. Supported layouts:
#                      a) <root>/<group>/<venue_slug>/<image>   (group: landmark|cafe|lodging)
#                      b) <root>/<venue_slug>/<image>
#                      c) <root>/labels.csv  with columns  file,venue_slug[,group,label_confidence]
#   2) build-blind : manifest for the source/imagelamdong blind set
#   3) check       : automated anti-leakage audit
#                      - 0 duplicated SHA-256 inside / across eval sets
#                      - 100% eval-vs-reference-inbox image pairs have dHash > 4
#                      - 0 raw image files inside weights/
#                    Writes docs/places365/lamdong_leakage_report.json
#   4) check-embed : vector-level audit of eval images vs the runtime anchor bank
#
# The V4-4 FB-Real (Facebook screenshot) eval set was dropped in V5.
#
# Usage:
#   python tools/eval_leakage_audit.py build --root <folder> --out <manifest.csv>
#   python tools/eval_leakage_audit.py build-blind
#   python tools/eval_leakage_audit.py check
#   python tools/eval_leakage_audit.py check-embed
# ==============================================================================

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from tools.ingest_tourism_reference_bank import (  # noqa: E402
    IMAGE_EXTS,
    _load_rgb,
    _sha256_file,
    compute_dhash_pil,
    hamming_hex,
    iter_image_files,
)

PARENT_DIR = os.path.dirname(ROOT_DIR)
DOCS_DIR = os.path.join(ROOT_DIR, "docs", "places365")
CURATED_CSV = os.path.join(ROOT_DIR, "data", "lamdong_v1", "lamdong_curated_venues.csv")

HARD20_DIR = os.path.join(PARENT_DIR, "eval_images", "lamdong_hard20_eval")
BLIND_DIR = os.path.join(ROOT_DIR, "imagelamdong")
V5_TEST_DIR = os.path.join(PARENT_DIR, "eval_images", "lamdong_v5_test_inbox")
INBOX_DIR = os.path.join(PARENT_DIR, "eval_images", "lamdong_reference_inbox")

BLIND_MANIFEST = os.path.join(DOCS_DIR, "eval_manifest_lamdong_blind_imagelamdong.csv")
BLIND_LABELS = os.path.join(DOCS_DIR, "eval_labels_lamdong_blind_imagelamdong.csv")
LEAK_REPORT = os.path.join(DOCS_DIR, "lamdong_leakage_report.json")

# Eval sets audited by default (missing folders are simply empty).
DEFAULT_EVAL_DIRS = {"hard20": HARD20_DIR, "blind_imagelamdong": BLIND_DIR, "v5_test": V5_TEST_DIR}

MANIFEST_FIELDS = [
    "eval_id", "group", "venue_slug", "poi_name_ref", "gt_category", "gt_lat", "gt_lon",
    "label_confidence", "file_reference", "sha256", "dhash", "source_note",
]

LODGING_CATS = {"hotel_or_resort", "homestay", "hotel", "resort", "hostel"}


def category_to_group(cat: str) -> str:
    c = str(cat or "").lower()
    if c == "cafe":
        return "cafe"
    if c in LODGING_CATS:
        return "lodging"
    return "landmark"


def load_curated_index(csv_path: str = CURATED_CSV) -> Dict[str, Dict[str, Any]]:
    idx: Dict[str, Dict[str, Any]] = {}
    if not os.path.exists(csv_path):
        return idx
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            slug = str(row.get("venue_slug") or "").strip()
            if slug:
                idx[slug] = row
    return idx


def _labels_from_csv(root: str, labels_csv: str) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    with open(labels_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            fn = str(row.get("file") or "").strip()
            if not fn:
                continue
            out.append({
                "path": os.path.join(root, fn),
                "rel": fn.replace("\\", "/"),
                "venue_slug": str(row.get("venue_slug") or "").strip(),
                "group": str(row.get("group") or "").strip(),
                "label_confidence": str(row.get("label_confidence") or "confirmed").strip() or "confirmed",
                "source_note": str(row.get("source_note") or "").strip(),
            })
    return out


def _labels_from_tree(root: str) -> List[Dict[str, str]]:
    """Layout <root>/<group>/<venue_slug>/<image>."""
    out: List[Dict[str, str]] = []
    for fp in iter_image_files(root):
        rel = os.path.relpath(fp, root).replace("\\", "/")
        parts = rel.split("/")
        if len(parts) >= 3:
            group, slug = parts[0], parts[1]
        elif len(parts) == 2:
            group, slug = "", parts[0]
        else:
            group, slug = "", ""
        out.append({"path": fp, "rel": rel, "venue_slug": slug, "group": group,
                    "label_confidence": "confirmed", "source_note": "folder_tree_layout"})
    return out


def build_manifest(
    images_root: str,
    out_csv: str,
    id_prefix: str,
    labels_csv: Optional[str] = None,
    curated_csv: str = CURATED_CSV,
) -> Dict[str, Any]:
    """Write an eval manifest. Rows whose venue_slug is unknown are kept but marked UNLABELED."""
    curated = load_curated_index(curated_csv)
    if labels_csv and os.path.exists(labels_csv):
        items = _labels_from_csv(images_root, labels_csv)
    else:
        items = _labels_from_tree(images_root)

    rows: List[Dict[str, Any]] = []
    unknown_slugs: List[str] = []
    for i, it in enumerate(items, start=1):
        if not os.path.exists(it["path"]):
            continue
        im = _load_rgb(it["path"])
        if im is None:
            continue
        slug = it["venue_slug"]
        ven = curated.get(slug) if slug else None
        if slug and ven is None:
            unknown_slugs.append(slug)
        conf = it["label_confidence"] if ven else "unlabeled"
        cat = str(ven.get("category")) if ven else ""
        rows.append({
            "eval_id": f"{id_prefix}_{i:03d}",
            "group": it["group"] or (category_to_group(cat) if ven else ""),
            "venue_slug": slug if ven else "",
            "poi_name_ref": str(ven.get("name")) if ven else "",
            "gt_category": cat,
            "gt_lat": str(ven.get("lat")) if ven else "",
            "gt_lon": str(ven.get("lon")) if ven else "",
            "label_confidence": conf,
            "file_reference": it["rel"],
            "sha256": _sha256_file(it["path"]),
            "dhash": compute_dhash_pil(im),
            "source_note": it.get("source_note", ""),
        })

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    try:
        manifest_rel = os.path.relpath(out_csv, ROOT_DIR).replace("\\", "/")
    except ValueError:  # different drive on Windows
        manifest_rel = out_csv
    summary = {
        "manifest": manifest_rel,
        "images_root": images_root,
        "num_rows": len(rows),
        "num_scored": sum(1 for r in rows if r["label_confidence"] == "confirmed"),
        "num_needs_confirmation": sum(1 for r in rows if r["label_confidence"] == "needs_confirmation"),
        "num_unlabeled": sum(1 for r in rows if r["label_confidence"] == "unlabeled"),
        "unknown_venue_slugs": sorted(set(unknown_slugs)),
        "by_group": {g: sum(1 for r in rows if r["group"] == g) for g in ("landmark", "cafe", "lodging")},
    }
    return summary


def load_manifest_rows(csv_path: str) -> List[Dict[str, str]]:
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _fingerprint_dir(d: str) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for fp in iter_image_files(d):
        im = _load_rgb(fp)
        if im is None:
            continue
        out.append({"path": fp, "sha256": _sha256_file(fp), "dhash": compute_dhash_pil(im)})
    return out


def check_leakage(
    eval_dirs: Optional[Dict[str, str]] = None,
    inbox_dir: str = INBOX_DIR,
    weights_dir: Optional[str] = None,
    out_json: Optional[str] = LEAK_REPORT,
    dhash_threshold: int = 4,
) -> Dict[str, Any]:
    """Automated zero-leakage audit. `passed` is True only when every rule holds."""
    eval_dirs = eval_dirs or dict(DEFAULT_EVAL_DIRS)
    weights_dir = weights_dir or os.path.join(ROOT_DIR, "weights")

    eval_fps: Dict[str, List[Dict[str, str]]] = {k: _fingerprint_dir(v) for k, v in eval_dirs.items()}
    all_eval = [dict(x, set=k) for k, lst in eval_fps.items() for x in lst]

    # Rule 1: no duplicated SHA-256 inside or across eval sets
    sha_seen: Dict[str, str] = {}
    sha_dups: List[Dict[str, str]] = []
    for e in all_eval:
        if e["sha256"] in sha_seen:
            sha_dups.append({"a": sha_seen[e["sha256"]], "b": e["path"]})
        else:
            sha_seen[e["sha256"]] = e["path"]

    # Rule 2: every eval vs reference-inbox pair has dHash > threshold
    ref = _fingerprint_dir(inbox_dir)
    violations: List[Dict[str, Any]] = []
    pairs = 0
    for e in all_eval:
        for r in ref:
            pairs += 1
            hd = hamming_hex(e["dhash"], r["dhash"])
            if hd <= dhash_threshold or e["sha256"] == r["sha256"]:
                violations.append({"eval": e["path"], "ref": r["path"], "hamming": hd})

    # Rule 3: weights/ must hold only vectors/models (no raw images)
    raw_imgs_in_weights = [os.path.relpath(p, ROOT_DIR) for p in iter_image_files(weights_dir)]

    passes = {
        "sha256_unique": len(sha_dups) == 0,
        "dhash_gt_threshold_all_pairs": len(violations) == 0,
        "weights_have_no_raw_images": len(raw_imgs_in_weights) == 0,
    }
    report = {
        "dhash_threshold": dhash_threshold,
        "eval_sets": {k: len(v) for k, v in eval_fps.items()},
        "eval_images_total": len(all_eval),
        "reference_inbox_images": len(ref),
        "eval_vs_reference_pairs_checked": pairs,
        "pct_pairs_dhash_gt_threshold": round(100.0 * (pairs - len(violations)) / pairs, 2) if pairs else 100.0,
        "sha256_duplicates": sha_dups,
        "dhash_violations": violations,
        "raw_images_in_weights": raw_imgs_in_weights,
        "rules": passes,
        "passed": all(passes.values()),
    }
    if out_json:
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    return report


EMBED_LEAK_REPORT = os.path.join(DOCS_DIR, "lamdong_embedding_leakage_report.json")


def _default_clip_fn() -> Any:
    """Real CLIP ViT-L/14 projector (same space as lamdong_visual_anchors.npy)."""
    import torch
    import torch.nn.functional as F

    from src.retrieval.poi_v2_service import VietnamPOIRetrievalService

    svc = VietnamPOIRetrievalService(root_dir=ROOT_DIR, offline=True, verify_checksums=False, enable_ood_guard_2a=False)

    def _fn(img: Any):
        with torch.inference_mode():
            px = svc.image_encoder.preprocess_image(img)
            z = F.normalize(svc.image_encoder._extract_clip_projected(px).float(), p=2, dim=-1)
        return z.squeeze(0).cpu().numpy()

    return _fn


def check_embedding_leakage(
    eval_dirs: Optional[Dict[str, str]] = None,
    anchors_npy: Optional[str] = None,
    anchors_meta: Optional[str] = None,
    clip_fn: Optional[Any] = None,
    near_dup_cos: float = 0.97,
    out_json: Optional[str] = EMBED_LEAK_REPORT,
) -> Dict[str, Any]:
    """
    Vector-level leakage audit. The runtime bank keeps NO images (only fp16 vectors),
    so a dHash comparison against the bank itself is impossible. Instead every eval
    image is CLIP-encoded and compared with every anchor vector: a cosine >= near_dup_cos
    means the reference set almost certainly contains the same photo (or a re-crop of it).
    """
    import numpy as np

    eval_dirs = eval_dirs or dict(DEFAULT_EVAL_DIRS)
    gc_dir = os.path.join(ROOT_DIR, "weights", "geoclip_lamdong")
    anchors_npy = anchors_npy or os.path.join(gc_dir, "lamdong_visual_anchors.npy")
    anchors_meta = anchors_meta or os.path.join(gc_dir, "lamdong_visual_anchors_meta.json")

    vecs = np.load(anchors_npy).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-8)
    with open(anchors_meta, "r", encoding="utf-8") as f:
        rows = json.load(f).get("anchors") or []
    owner = np.empty(len(vecs), dtype=object)
    for r in rows:
        owner[int(r["vec_start"]):int(r["vec_end"])] = r["name"]

    fn = clip_fn or _default_clip_fn()
    per_image: List[Dict[str, Any]] = []
    for set_name, d in eval_dirs.items():
        for fp in iter_image_files(d):
            im = _load_rgb(fp)
            if im is None:
                continue
            q = np.asarray(fn(im), dtype=np.float32).reshape(-1)
            q = q / max(float(np.linalg.norm(q)), 1e-8)
            sims = vecs @ q
            j = int(np.argmax(sims)) if len(sims) else -1
            per_image.append({
                "set": set_name,
                "file": os.path.basename(fp),
                "max_cos": round(float(sims[j]), 4) if j >= 0 else None,
                "nearest_anchor": str(owner[j]) if j >= 0 else None,
            })
    suspects = [p for p in per_image if p["max_cos"] is not None and p["max_cos"] >= near_dup_cos]
    cos_vals = [p["max_cos"] for p in per_image if p["max_cos"] is not None]
    report = {
        "near_dup_cos_threshold": near_dup_cos,
        "anchor_vectors": int(len(vecs)),
        "eval_images_checked": len(per_image),
        "max_cos_overall": max(cos_vals) if cos_vals else None,
        "median_max_cos": round(float(np.median(cos_vals)), 4) if cos_vals else None,
        "suspected_near_duplicates": suspects,
        "passed": len(suspects) == 0,
        "per_image": sorted(per_image, key=lambda p: -(p["max_cos"] or 0.0)),
    }
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Eval manifest builder & zero-leakage auditor (Lam Dong)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="Build an eval manifest from an image folder outside the repo")
    b.add_argument("--root", required=True)
    b.add_argument("--labels", default=None, help="Optional labels.csv (default: <root>/labels.csv if present)")
    b.add_argument("--out", required=True)
    b.add_argument("--id-prefix", default="LDEV")
    bb = sub.add_parser("build-blind", help="Build manifest for source/imagelamdong blind set")
    bb.add_argument("--labels", default=BLIND_LABELS)
    bb.add_argument("--out", default=BLIND_MANIFEST)
    sub.add_parser("check", help="Run the zero-leakage audit")
    eb = sub.add_parser("check-embed", help="Vector-level audit: eval images vs runtime anchor vectors (CLIP cosine)")
    eb.add_argument("--near-dup-cos", type=float, default=0.97)
    args = ap.parse_args(argv)

    if args.cmd == "check-embed":
        rep = check_embedding_leakage(near_dup_cos=args.near_dup_cos)
        print(json.dumps({k: v for k, v in rep.items() if k != "per_image"} | {"top5": rep["per_image"][:5]},
                         ensure_ascii=False, indent=2))
        return 0 if rep["passed"] else 1

    if args.cmd == "build":
        if not os.path.isdir(args.root):
            print(f"[Eval manifest] Folder not found: {args.root}\n"
                  f"Create it outside the repo with layout <group>/<venue_slug>/<image> "
                  f"(group = landmark|cafe|lodging) or add a labels.csv (file,venue_slug,group).")
            return 2
        labels = args.labels or os.path.join(args.root, "labels.csv")
        summary = build_manifest(args.root, args.out, args.id_prefix, labels_csv=labels)
    elif args.cmd == "build-blind":
        summary = build_manifest(BLIND_DIR, args.out, "LDBL", labels_csv=args.labels)
    else:
        summary = check_leakage()
        summary = {k: v for k, v in summary.items() if k not in ("dhash_violations",)} | {
            "num_dhash_violations": len(summary["dhash_violations"])}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
