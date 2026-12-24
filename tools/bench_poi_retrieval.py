# ==============================================================================
# TOOL: Lam Dong V5 — POI retrieval backbone benchmark (Stage V5-2)
# RESPONSIBILITY:
#   For one backbone (src/core/place_encoder.py) embed every gallery / VAL / T1 /
#   T4 photo (cached per backbone), build the PoiGalleryIndex of SUPPORTED POIs
#   and report, for each aggregation (max / mean3 / knn_vote):
#     - POI Recall@1 / @5 / @20 on T1 (team-confirmed internet photos) and VAL,
#       overall, by fame_tier (famous / long_tail) and by group
#     - open-set separability: AUROC of the top-1 score, T1 (place in the list)
#       vs T4 (photos of POIs NOT supported) + T4 rejection at 95 % T1 acceptance
#     - embedding latency (ms / image) on the current device
#   Results are merged into docs/places365/lamdong_v5_backbone_bench.json.
#
#   bundle: write a self-contained zip for Google Colab (images + manifests +
#           this tool + the encoder/index modules) to run the big backbones.
#
# Usage:
#   python tools/bench_poi_retrieval.py run --backbone clip_vitl14
#   python tools/bench_poi_retrieval.py run --backbone megaloc
#   python tools/bench_poi_retrieval.py bundle --out ..\colab_bundles\lamdong_v5_bench.zip
#   (Colab) python tools/bench_poi_retrieval.py run --backbone dinov2_vitl14 --images-root /content/bundle/images
# ==============================================================================

import argparse
import csv
import json
import os
import sys
import time
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.retrieval.poi_gallery_index import AGGREGATIONS, PoiGalleryIndex  # noqa: E402

PARENT_DIR = os.path.dirname(ROOT_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "data", "lamdong_v1")
DOCS_DIR = os.path.join(ROOT_DIR, "docs", "places365")
MANIFEST_JSONL = os.path.join(DATA_DIR, "poi_gallery_manifest.jsonl")
SUPPORTED_CSV = os.path.join(DATA_DIR, "lamdong_v5_supported_pois.csv")
MASTER_CSV = os.path.join(DATA_DIR, "lamdong_poi_master.csv")
T1_MANIFEST = os.path.join(DOCS_DIR, "eval_manifest_lamdong_v5_t1.csv")
BENCH_JSON = os.path.join(DOCS_DIR, "lamdong_v5_backbone_bench.json")
BASELINE_JSON = os.path.join(DOCS_DIR, "lamdong_v5_baseline_v44_t1.json")
CACHE_DIR = os.path.join(PARENT_DIR, "poi_gallery_cache")
T4_MAX = 300


# ------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------
def load_sets(manifest_path: str = MANIFEST_JSONL, supported_csv: str = SUPPORTED_CSV,
              master_csv: str = MASTER_CSV, t1_csv: str = T1_MANIFEST, t4_max: int = T4_MAX) -> Dict[str, Any]:
    with open(supported_csv, "r", encoding="utf-8-sig", newline="") as f:
        support = {r["poi_id"]: r["support_status"] for r in csv.DictReader(f)}
    with open(master_csv, "r", encoding="utf-8-sig", newline="") as f:
        master = {r["poi_id"]: r for r in csv.DictReader(f)}
    rows = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "kept" and r.get("file"):
                    rows.append(r)
    supported = {p for p, s in support.items() if s.startswith("supported")}
    t1_ids: Dict[str, str] = {}
    with open(t1_csv, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("label_confidence") == "confirmed":
                t1_ids[os.path.splitext(os.path.basename(r["file_reference"]))[0]] = r["poi_id"]
    gallery = [r for r in rows if r["poi_id"] in supported and r.get("split") == "gallery"]
    val = [r for r in rows if r["poi_id"] in supported and r.get("split") == "val"]
    t1 = [r for r in rows if r["cand_id"] in t1_ids and t1_ids[r["cand_id"]] == r["poi_id"]]
    t4_all = sorted((r for r in rows if r["poi_id"] not in supported), key=lambda r: r["cand_id"])
    rng = np.random.default_rng(0)
    t4 = [t4_all[i] for i in sorted(rng.permutation(len(t4_all))[:t4_max])] if t4_all else []

    def _attach(rs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        for r in rs:
            m = master.get(r["poi_id"], {})
            r["fame_tier"], r["group"] = m.get("fame_tier", ""), m.get("group", "")
        return rs

    return {"gallery": _attach(gallery), "val": _attach(val), "t1": _attach(t1), "t4": _attach(t4),
            "supported_pois": sorted(supported)}


# ------------------------------------------------------------------------------
# Embedding cache
# ------------------------------------------------------------------------------
def _cache_path(cache_dir: str, backbone: str, tta: bool) -> str:
    return os.path.join(cache_dir, "emb", f"{backbone}{'_tta' if tta else ''}.npz")


def import_clean_clip_cache(cache_dir: str) -> Dict[str, np.ndarray]:
    """The `clean` step already stored CLIP ViT-L/14 vectors per POI (same preprocessing)."""
    out: Dict[str, np.ndarray] = {}
    d = os.path.join(cache_dir, "clip_vitl14")
    if os.path.isdir(d):
        for fn in os.listdir(d):
            if fn.endswith(".npz"):
                for k, v in np.load(os.path.join(d, fn)).items():
                    out[k] = v.astype(np.float32)
    return out


def embed_rows(rows: Sequence[Dict[str, Any]], backbone: str, images_root: str, cache_dir: str,
               tta: bool = False, encoder: Any = None, batch: int = 16) -> Tuple[Dict[str, np.ndarray], float]:
    """Return cand_id -> vector for all rows (cached), and ms/image for the newly embedded ones."""
    from PIL import Image

    path = _cache_path(cache_dir, backbone, tta)
    cache: Dict[str, np.ndarray] = {}
    if os.path.exists(path):
        cache = {k: v.astype(np.float32) for k, v in np.load(path).items()}
    elif backbone == "clip_vitl14" and not tta:
        cache = import_clean_clip_cache(cache_dir)
    need = [r for r in rows if r["cand_id"] not in cache]
    ms = float("nan")
    if need:
        if encoder is None:
            from src.core.place_encoder import PlaceEncoder
            encoder = PlaceEncoder(backbone, tta_flip=tta)
        t0 = time.perf_counter()
        for i in range(0, len(need), batch):
            chunk = need[i:i + batch]
            imgs = [Image.open(os.path.join(images_root, r["file"])).convert("RGB") for r in chunk]
            for r, v in zip(chunk, encoder.embed(imgs, batch_size=batch)):
                cache[r["cand_id"]] = v
            if (i // batch) % 20 == 0:
                print(f"[embed {backbone}] {min(i + batch, len(need))}/{len(need)}", flush=True)
        ms = 1000.0 * (time.perf_counter() - t0) / len(need)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **{k: v.astype(np.float16) for k, v in cache.items()})
    return cache, ms


# ------------------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------------------
def auroc(pos: Sequence[float], neg: Sequence[float]) -> Optional[float]:
    if not pos or not neg:
        return None
    p, n = np.asarray(pos), np.asarray(neg)
    # probability a random in-list query scores higher than a random out-of-list one
    gt = (p[:, None] > n[None, :]).mean()
    eq = (p[:, None] == n[None, :]).mean()
    return round(float(gt + 0.5 * eq), 4)


def evaluate(index: PoiGalleryIndex, queries: Sequence[Dict[str, Any]], vecs: Dict[str, np.ndarray],
             aggregation: str) -> Dict[str, Any]:
    hits = {1: [], 5: [], 20: []}
    per: List[Dict[str, Any]] = []
    for r in queries:
        ranked = index.rank(vecs[r["cand_id"]], top_k=20, aggregation=aggregation)
        ids = [x["poi_id"] for x in ranked]
        rank = ids.index(r["poi_id"]) + 1 if r["poi_id"] in ids else None
        per.append({"cand_id": r["cand_id"], "poi_id": r["poi_id"], "fame_tier": r.get("fame_tier"),
                    "group": r.get("group"), "rank": rank, "top1_score": ranked[0]["score"] if ranked else None,
                    "top1_poi": ids[0] if ids else None})
        for k in hits:
            hits[k].append(rank is not None and rank <= k)

    def _m(sel: List[int]) -> Dict[str, Any]:
        if not sel:
            return {"count": 0}
        return {"count": len(sel), **{f"recall@{k}": round(100.0 * float(np.mean([hits[k][i] for i in sel])), 2) for k in hits}}

    idx_all = list(range(len(per)))
    return {
        "all": _m(idx_all),
        "by_fame_tier": {t: _m([i for i in idx_all if per[i]["fame_tier"] == t]) for t in ("famous", "long_tail")},
        "by_group": {g: _m([i for i in idx_all if per[i]["group"] == g]) for g in ("landmark", "cafe", "lodging")},
        "_per_query": per,
    }


def open_set(index: PoiGalleryIndex, t1_res: Dict[str, Any], t4: Sequence[Dict[str, Any]],
             vecs: Dict[str, np.ndarray], aggregation: str) -> Dict[str, Any]:
    pos = [q["top1_score"] for q in t1_res["_per_query"] if q["top1_score"] is not None]
    neg = []
    for r in t4:
        ranked = index.rank(vecs[r["cand_id"]], top_k=1, aggregation=aggregation)
        if ranked:
            neg.append(ranked[0]["score"])
    out: Dict[str, Any] = {"t4_count": len(neg), "auroc_top1_score": auroc(pos, neg)}
    if pos and neg:
        thr = float(np.percentile(pos, 5))  # accept 95 % of in-list queries
        out["t4_rejected_at_95pct_t1_accept"] = round(100.0 * float(np.mean(np.asarray(neg) < thr)), 2)
    return out


def run_bench(backbone: str, tta: bool = False, images_root: Optional[str] = None, cache_dir: str = CACHE_DIR,
              out_json: str = BENCH_JSON, sets: Optional[Dict[str, Any]] = None, encoder: Any = None) -> Dict[str, Any]:
    sets = sets or load_sets()
    images_root = images_root or os.path.join(cache_dir, "images")
    all_rows = sets["gallery"] + sets["val"] + sets["t1"] + sets["t4"]
    vecs, ms = embed_rows(all_rows, backbone, images_root, cache_dir, tta=tta, encoder=encoder)
    g = sets["gallery"]
    index = PoiGalleryIndex(np.stack([vecs[r["cand_id"]] for r in g]), [r["poi_id"] for r in g],
                            [r["cand_id"] for r in g], backbone=backbone)
    res: Dict[str, Any] = {
        "backbone": backbone, "tta_flip": tta,
        "sizes": {"gallery_photos": len(g), "gallery_pois": len(index.pois), "val": len(sets["val"]),
                  "t1": len(sets["t1"]), "t4": len(sets["t4"])},
        "embed_ms_per_image": None if ms != ms else round(ms, 1),
        "aggregations": {},
    }
    for agg in AGGREGATIONS:
        t1 = evaluate(index, sets["t1"], vecs, agg)
        val = evaluate(index, sets["val"], vecs, agg)
        res["aggregations"][agg] = {
            "t1": {k: v for k, v in t1.items() if not k.startswith("_")},
            "val": {k: v for k, v in val.items() if not k.startswith("_")},
            "open_set": open_set(index, t1, sets["t4"], vecs, agg),
        }
    best = max(AGGREGATIONS, key=lambda a: (res["aggregations"][a]["val"]["all"].get("recall@5", 0),
                                            res["aggregations"][a]["val"]["all"].get("recall@1", 0)))
    res["best_aggregation_by_val"] = best
    res["headline_t1"] = res["aggregations"][best]["t1"]["all"]

    report: Dict[str, Any] = {}
    if os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            report = json.load(f)
    report.setdefault("results", {})[f"{backbone}{'_tta' if tta else ''}"] = res
    if os.path.exists(BASELINE_JSON):
        with open(BASELINE_JSON, "r", encoding="utf-8") as f:
            report["baseline_v44_t1"] = json.load(f).get("summary")
    report["note"] = ("Recall@k = the correct POI is among the top-k POIs; aggregation chosen on VAL, "
                      "T1 = team-confirmed internet photos never in the gallery.")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return res


# ------------------------------------------------------------------------------
# Colab bundle
# ------------------------------------------------------------------------------
BUNDLE_CODE = ("src/__init__.py", "src/core/__init__.py", "src/retrieval/__init__.py", "src/core/place_encoder.py",
               "src/retrieval/poi_gallery_index.py", "tools/__init__.py", "tools/bench_poi_retrieval.py",
               "data/lamdong_v1/poi_gallery_manifest.jsonl", "data/lamdong_v1/lamdong_v5_supported_pois.csv",
               "data/lamdong_v1/lamdong_poi_master.csv", "docs/places365/eval_manifest_lamdong_v5_t1.csv",
               "docs/places365/lamdong_v5_baseline_v44_t1.json", "docs/places365/lamdong_v5_backbone_bench.json")


TRAIN_CODE = BUNDLE_CODE + ("training/__init__.py", "src/core/megaloc_arch.py", "src/core/megaloc_encoder.py",
                             "src/core/megaloc_lora.py", "training/train_poi_retrieval.py")


def make_bundle(out_zip: str, cache_dir: str = CACHE_DIR, code_only: bool = False,
                code: Sequence[str] = BUNDLE_CODE) -> Dict[str, Any]:
    """code_only=True: code + manifests only; the images come from lamdong_v5_bench.zip already on Drive."""
    sets = load_sets()
    rows = [] if code_only else sets["gallery"] + sets["val"] + sets["t1"] + sets["t4"]
    os.makedirs(os.path.dirname(out_zip), exist_ok=True)
    n_img = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as z:  # JPEGs do not compress
        for rel in code:
            p = os.path.join(ROOT_DIR, rel)
            if rel.endswith("__init__.py"):  # empty: the repo's package inits import the whole V3 stack
                z.writestr(f"bundle/{rel}", "")
            elif os.path.exists(p):
                z.write(p, f"bundle/{rel}")
        for r in rows:
            z.write(os.path.join(cache_dir, "images", r["file"]), f"bundle/images/{r['file']}")
            n_img += 1
    return {"zip": out_zip, "images": n_img, "size_mb": round(os.path.getsize(out_zip) / 1e6, 1)}


def merge_results(results_zip: str, out_json: str = BENCH_JSON, cache_dir: str = CACHE_DIR) -> Dict[str, Any]:
    """Fold a Colab `lamdong_v5_bench_results.zip` back in: add every backbone result that the
    local report does not have yet (local runs win on conflict) and copy new embedding caches."""
    report: Dict[str, Any] = {}
    if os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            report = json.load(f)
    report.setdefault("results", {})
    added, kept_local, emb = [], [], []
    with zipfile.ZipFile(results_zip) as z:
        js = [n for n in z.namelist() if n.endswith("lamdong_v5_backbone_bench.json")]
        if not js:
            raise SystemExit("no lamdong_v5_backbone_bench.json inside the zip")
        remote = json.loads(z.read(js[0]).decode("utf-8"))
        for k, v in (remote.get("results") or {}).items():
            if k in report["results"]:
                kept_local.append(k)
            else:
                report["results"][k] = dict(v, ran_on="colab")
                added.append(k)
        for n in z.namelist():
            nn_ = n.replace("\\", "/")
            if "weights/lamdong_v5/" in nn_ and not nn_.endswith("/"):  # fine-tuned checkpoint + history
                dst = os.path.join(ROOT_DIR, "weights", "lamdong_v5", os.path.basename(nn_))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as f:
                    f.write(z.read(n))
                emb.append(f"weights/lamdong_v5/{os.path.basename(nn_)}")
                continue
            if "/emb/" in nn_ and n.endswith(".npz"):
                dst = os.path.join(cache_dir, "emb", os.path.basename(n))
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with open(dst, "wb") as f:
                        f.write(z.read(n))
                    emb.append(os.path.basename(n))
    for k in ("baseline_v44_t1", "note"):
        report.setdefault(k, remote.get(k))
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return {"added": added, "kept_local": kept_local, "embeddings_copied": emb}


def leaderboard(report_json: str = BENCH_JSON) -> List[Dict[str, Any]]:
    with open(report_json, "r", encoding="utf-8") as f:
        rep = json.load(f)
    rows = []
    for k, v in rep.get("results", {}).items():
        a = v["best_aggregation_by_val"]
        t = v["aggregations"][a]["t1"]
        rows.append({"backbone": k, "agg": a, "r1": t["all"]["recall@1"], "r5": t["all"]["recall@5"],
                     "r20": t["all"]["recall@20"], "val_r5": v["aggregations"][a]["val"]["all"].get("recall@5"),
                     "long_tail_r5": t["by_fame_tier"]["long_tail"].get("recall@5"),
                     "auroc": v["aggregations"][a]["open_set"]["auroc_top1_score"], "ms": v.get("embed_ms_per_image")})
    return sorted(rows, key=lambda r: (-(r["val_r5"] or 0), -r["r1"]))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Lam Dong V5 POI retrieval backbone benchmark")
    ap.add_argument("cmd", choices=["run", "bundle", "bundle-train", "merge", "leaderboard"])
    ap.add_argument("--results-zip", default=os.path.join(PARENT_DIR, "colab_bundles", "lamdong_v5_bench_results.zip"))
    ap.add_argument("--backbone", default="clip_vitl14")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--images-root", default=None)
    ap.add_argument("--cache-dir", default=CACHE_DIR)
    ap.add_argument("--out", default=os.path.join(PARENT_DIR, "colab_bundles", "lamdong_v5_bench.zip"))
    args = ap.parse_args(argv)
    if args.cmd == "merge":
        print(json.dumps(merge_results(args.results_zip, cache_dir=args.cache_dir), ensure_ascii=False, indent=2))
        args.cmd = "leaderboard"
    if args.cmd == "leaderboard":
        for r in leaderboard():
            print(f"{r['backbone']:22} {r['agg']:9} R@1 {r['r1']:6} R@5 {r['r5']:6} R@20 {r['r20']:6} "
                  f"VAL R@5 {r['val_r5']} long_tail R@5 {r['long_tail_r5']} AUROC {r['auroc']} ms {r['ms']}")
        return 0
    if args.cmd == "bundle-train":
        out = os.path.join(PARENT_DIR, "colab_bundles", "lamdong_v5_train_code.zip")
        print(json.dumps(make_bundle(out, args.cache_dir, code_only=True, code=TRAIN_CODE), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "bundle":
        print(json.dumps(make_bundle(args.out, args.cache_dir), ensure_ascii=False, indent=2))
        return 0
    res = run_bench(args.backbone, tta=args.tta, images_root=args.images_root, cache_dir=args.cache_dir)
    brief = {"backbone": res["backbone"], "tta": res["tta_flip"], "sizes": res["sizes"],
             "embed_ms_per_image": res["embed_ms_per_image"], "best_aggregation_by_val": res["best_aggregation_by_val"],
             "t1_by_aggregation": {a: v["t1"]["all"] for a, v in res["aggregations"].items()},
             "t1_by_fame_tier": res["aggregations"][res["best_aggregation_by_val"]]["t1"]["by_fame_tier"],
             "t1_by_group": res["aggregations"][res["best_aggregation_by_val"]]["t1"]["by_group"],
             "open_set": res["aggregations"][res["best_aggregation_by_val"]]["open_set"]}
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
