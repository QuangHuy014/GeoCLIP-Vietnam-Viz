# ==============================================================================
# MODULE: Lam Dong V5-3 — Fine-tune MegaLoc (LoRA) for closed-set POI retrieval
# RESPONSIBILITY:
#   - Train on the GALLERY photos of supported POIs only (class = poi_id);
#     select the checkpoint on VAL (different photographers / sources);
#     T1 is touched once, at the end, by tools/bench_poi_retrieval.py.
#   - LoRA on the last DINOv2 blocks + SALAD aggregation head (src/core/megaloc_lora.py),
#     Multi-Similarity loss on P x K class-balanced batches, AMP on GPU.
#   - "Internet photo" augmentations: random resized crop, flip, colour, blur,
#     JPEG re-compression, small rotation / perspective, text & watermark overlay,
#     letterbox borders, grayscale.
#   - Output: weights/lamdong_v5/megaloc_lora_poi.pt (+ .json history / sha256).
#
# Usage (Colab T4):
#   python training/train_poi_retrieval.py --images-root /content/bundle/images --epochs 15
# Smoke test (CPU, minutes):
#   python training/train_poi_retrieval.py --smoke
# ==============================================================================

import argparse
import hashlib
import io
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.megaloc_encoder import MegaLocEncoder, preprocess_megaloc_pil  # noqa: E402
from src.core.megaloc_lora import apply_megaloc_lora, save_megaloc_lora  # noqa: E402
from src.retrieval.poi_gallery_index import PoiGalleryIndex  # noqa: E402
from tools.bench_poi_retrieval import CACHE_DIR, evaluate, load_sets  # noqa: E402

OUT_DIR = os.path.join(ROOT_DIR, "weights", "lamdong_v5")
OUT_CKPT = os.path.join(OUT_DIR, "megaloc_lora_poi.pt")


# ------------------------------------------------------------------------------
# Augmentations that mimic photos found on Google / social sites
# ------------------------------------------------------------------------------
_WORDS = ("Đà Lạt", "DALAT", "review", "check-in", "travel", "© photo", "#dalat", "2025", "booking", "tour")


def augment_internet_pil(img: Image.Image, rng: random.Random) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    # random resized crop (keep >= 45 % of the area, aspect 3:4 .. 4:3)
    for _ in range(6):
        area = rng.uniform(0.45, 1.0) * w * h
        ar = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
        cw, ch = int(round(math.sqrt(area * ar))), int(round(math.sqrt(area / ar)))
        if 0 < cw <= w and 0 < ch <= h:
            x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
            img = img.crop((x, y, x + cw, y + ch))
            break
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    if rng.random() < 0.8:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.7, 1.3))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.7, 1.3))
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.6, 1.4))
    if rng.random() < 0.1:
        img = ImageOps.grayscale(img).convert("RGB")
    if rng.random() < 0.25:
        img = img.rotate(rng.uniform(-8, 8), resample=Image.Resampling.BILINEAR, expand=False)
    if rng.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.4)))
    if rng.random() < 0.3:  # caption / watermark
        d = ImageDraw.Draw(img)
        iw, ih = img.size
        for _ in range(rng.randint(1, 3)):
            txt = rng.choice(_WORDS)
            x, y = rng.randint(0, max(1, iw - 80)), rng.randint(0, max(1, ih - 20))
            col = tuple(rng.randint(0, 255) for _ in range(3))
            d.text((x, y), txt, fill=col)
    if rng.random() < 0.2:  # letterbox / UI border
        iw, ih = img.size
        pad = int(rng.uniform(0.04, 0.15) * max(iw, ih))
        col = (255, 255, 255) if rng.random() < 0.5 else (0, 0, 0)
        canvas = Image.new("RGB", (iw, ih + 2 * pad) if rng.random() < 0.5 else (iw + 2 * pad, ih), col)
        canvas.paste(img, ((canvas.width - iw) // 2, (canvas.height - ih) // 2))
        img = canvas
    if rng.random() < 0.5:  # re-compression artefacts
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(35, 90))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img


# ------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------
class PoiImageDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, Any]], images_root: str, label_of: Dict[str, int],
                 train: bool, seed: int = 0):
        self.rows, self.root, self.label_of, self.train = list(rows), images_root, label_of, train
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int]:
        r = self.rows[i]
        img = Image.open(os.path.join(self.root, r["file"])).convert("RGB")
        if self.train:
            img = augment_internet_pil(img, random.Random(hash((self.seed, i, time.time_ns())) & 0xFFFFFFFF))
        return preprocess_megaloc_pil(img), self.label_of[r["poi_id"]]


class PKSampler(Sampler[List[int]]):
    """P classes x K photos per batch (photos repeated when a POI has fewer than K)."""

    def __init__(self, labels: Sequence[int], p: int, k: int, batches_per_epoch: int, seed: int = 0):
        self.by_class: Dict[int, List[int]] = {}
        for i, y in enumerate(labels):
            self.by_class.setdefault(int(y), []).append(i)
        self.classes = [c for c, idx in self.by_class.items() if len(idx) >= 2]
        self.p, self.k, self.n, self.seed = min(p, len(self.classes)), k, batches_per_epoch, seed
        self.epoch = 0

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(self.n):
            batch: List[int] = []
            for c in rng.sample(self.classes, self.p):
                idx = self.by_class[c]
                batch.extend(rng.sample(idx, self.k) if len(idx) >= self.k else [rng.choice(idx) for _ in range(self.k)])
            yield batch


class MultiSimilarityLoss(nn.Module):
    """Wang et al., CVPR 2019 — mines hard pairs inside each batch."""

    def __init__(self, alpha: float = 2.0, beta: float = 50.0, base: float = 0.5, margin: float = 0.1):
        super().__init__()
        self.alpha, self.beta, self.base, self.margin = alpha, beta, base, margin

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        sim = emb @ emb.t()
        losses = []
        for i in range(emb.size(0)):
            pos_mask = labels == labels[i]
            pos_mask[i] = False
            neg_mask = labels != labels[i]
            pos, neg = sim[i][pos_mask], sim[i][neg_mask]
            if pos.numel() == 0 or neg.numel() == 0:
                continue
            hard_neg = neg[neg + self.margin > pos.min()]
            hard_pos = pos[pos - self.margin < neg.max()]
            if hard_neg.numel() == 0 or hard_pos.numel() == 0:
                continue
            pl = torch.log1p(torch.exp(-self.alpha * (hard_pos - self.base)).sum()) / self.alpha
            nl = torch.log1p(torch.exp(self.beta * (hard_neg - self.base)).sum()) / self.beta
            losses.append(pl + nl)
        if not losses:
            return emb.sum() * 0.0
        return torch.stack(losses).mean()


# ------------------------------------------------------------------------------
# Model helpers
# ------------------------------------------------------------------------------
def build_model(device: str, r: int, alpha: int, blocks: int, offline: bool) -> Tuple[nn.Module, Dict[str, Any]]:
    base = MegaLocEncoder(offline=offline, device="cpu")  # resolves + loads the pretrained weights
    model = base.model
    cfg = apply_megaloc_lora(model, r=r, lora_alpha=alpha, dropout=0.1, num_last_blocks=blocks, unfreeze_agg_head=True)
    return model.to(device), cfg


@torch.no_grad()
def encode_rows(model: nn.Module, rows: Sequence[Dict[str, Any]], images_root: str, device: str,
                batch: int = 32) -> Dict[str, np.ndarray]:
    model.eval()
    out: Dict[str, np.ndarray] = {}
    amp = device.startswith("cuda")
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        x = torch.stack([preprocess_megaloc_pil(Image.open(os.path.join(images_root, r["file"])).convert("RGB"))
                         for r in chunk]).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            z = model(x)
        z = F.normalize(z.float(), dim=-1).cpu().numpy()
        for r, v in zip(chunk, z):
            out[r["cand_id"]] = v
    return out


def val_score(model: nn.Module, sets: Dict[str, Any], images_root: str, device: str) -> Dict[str, Any]:
    vecs = encode_rows(model, sets["gallery"] + sets["val"], images_root, device)
    g = sets["gallery"]
    idx = PoiGalleryIndex(np.stack([vecs[r["cand_id"]] for r in g]), [r["poi_id"] for r in g], [r["cand_id"] for r in g])
    res = {agg: evaluate(idx, sets["val"], vecs, agg)["all"] for agg in ("max", "mean3")}
    best = max(res, key=lambda a: (res[a]["recall@5"], res[a]["recall@1"]))
    return {"by_aggregation": res, "best": best, **res[best]}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------
# Training
# ------------------------------------------------------------------------------
def train(args: argparse.Namespace) -> Dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sets = load_sets()
    images_root = args.images_root or os.path.join(CACHE_DIR, "images")
    if args.smoke:  # tiny CPU run that exercises every code path
        keep = sorted({r["poi_id"] for r in sets["val"]})[:4]

        def _cap(rows: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
            seen: Dict[str, int] = {}
            out = []
            for r in rows:
                if r["poi_id"] in keep and seen.get(r["poi_id"], 0) < n:
                    seen[r["poi_id"]] = seen.get(r["poi_id"], 0) + 1
                    out.append(r)
            return out
        sets = dict(sets, gallery=_cap(sets["gallery"], 6), val=_cap(sets["val"], 2))
        args.epochs, args.p, args.k, args.batches_per_epoch = 1, 4, 2, 2
    gallery = sets["gallery"]
    classes = sorted({r["poi_id"] for r in gallery})
    label_of = {p: i for i, p in enumerate(classes)}
    ds = PoiImageDataset(gallery, images_root, label_of, train=True, seed=args.seed)
    sampler = PKSampler([label_of[r["poi_id"]] for r in gallery], args.p, args.k, args.batches_per_epoch, seed=args.seed)
    dl = DataLoader(ds, batch_sampler=sampler, num_workers=args.workers, pin_memory=device == "cuda",
                    persistent_workers=args.workers > 0)

    model, lora_cfg = build_model(device, args.rank, args.alpha, args.blocks, offline=args.offline)
    print(f"[V5-3] device={device} classes={len(classes)} gallery={len(gallery)} val={len(sets['val'])} "
          f"trainable={lora_cfg['trainable_params']:,} ({lora_cfg['trainable_pct']}%)", flush=True)
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr}, {"params": head_params, "lr": args.lr_head}],
                            weight_decay=args.weight_decay)
    total = args.epochs * len(sampler)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    crit = MultiSimilarityLoss()

    history: List[Dict[str, Any]] = []
    t0 = time.time()
    v0 = val_score(model, sets, images_root, device)
    history.append({"epoch": 0, "val": v0})
    print(f"[V5-3] epoch 0 (pretrained) VAL R@1={v0['recall@1']} R@5={v0['recall@5']} ({v0['best']})", flush=True)
    best = (v0["recall@5"], v0["recall@1"])
    best_epoch, bad = 0, 0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save_megaloc_lora(model, args.out, lora_cfg, extra_meta={"epoch": 0, "val": v0})

    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for step, (x, y) in enumerate(dl, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                z = model(x)
            loss = crit(F.normalize(z.float(), dim=-1), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.detach().cpu()))
            if step % 25 == 0:
                print(f"  ep {ep} step {step}/{len(sampler)} loss={np.mean(losses[-25:]):.4f}", flush=True)
        v = val_score(model, sets, images_root, device)
        history.append({"epoch": ep, "train_loss": round(float(np.mean(losses)) if losses else 0.0, 5), "val": v,
                        "elapsed_min": round((time.time() - t0) / 60, 1)})
        print(f"[V5-3] epoch {ep} loss={history[-1]['train_loss']} VAL R@1={v['recall@1']} R@5={v['recall@5']} ({v['best']})", flush=True)
        if (v["recall@5"], v["recall@1"]) > best:
            best, best_epoch, bad = (v["recall@5"], v["recall@1"]), ep, 0
            save_megaloc_lora(model, args.out, lora_cfg, extra_meta={"epoch": ep, "val": v})
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[V5-3] early stop (no VAL gain for {args.patience} epochs)", flush=True)
                break

    summary = {
        "schema_version": "lamdong_v5_megaloc_lora_poi_v1.0",
        "checkpoint": os.path.basename(args.out), "checkpoint_sha256": _sha256(args.out),
        "best_epoch": best_epoch, "best_val": {"recall@5": best[0], "recall@1": best[1]},
        "pretrained_val": {"recall@5": v0["recall@5"], "recall@1": v0["recall@1"]},
        "lora_config": {k: lora_cfg[k] for k in ("r", "lora_alpha", "num_last_blocks", "trainable_params", "trainable_pct")},
        "hparams": {k: getattr(args, k) for k in ("epochs", "p", "k", "batches_per_epoch", "lr", "lr_head",
                                                    "weight_decay", "warmup", "patience", "seed")},
        "data": {"classes": len(classes), "gallery_photos": len(gallery), "val_photos": len(sets["val"]),
                 "note": "trained on gallery only; VAL for selection; T1 untouched"},
        "device": device, "history": history, "smoke": bool(args.smoke),
    }
    with open(os.path.splitext(args.out)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, ensure_ascii=False, indent=2))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Fine-tune MegaLoc (LoRA) for Lam Dong POI retrieval")
    ap.add_argument("--images-root", default=None)
    ap.add_argument("--out", default=OUT_CKPT)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--p", type=int, default=16, help="POIs per batch")
    ap.add_argument("--k", type=int, default=4, help="photos per POI per batch")
    ap.add_argument("--batches-per-epoch", type=int, default=60)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-head", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
