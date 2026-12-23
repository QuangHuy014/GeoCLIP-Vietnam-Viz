# ==============================================================================
# MODULE: Fine-Tuning MegaLoc Vision Backbone with LoRA (Stage V3-4)
# RESPONSIBILITY: CosPlace spatial-directional grouping (250m x 4 headings),
#                 handheld camera augmentations, GeoMultiSimilarityLoss
#                 (pos<=100m & <=60deg, neg>300m), T4 GPU training & Gate V3-4
# ==============================================================================

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import io
import json
import math
import os
import random
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.megaloc_arch import MegaLoc
from src.core.megaloc_encoder import (
    MegaLocEncoder,
    _load_megaloc_state_dict,
    fit_pca_whitening,
    preprocess_megaloc_pil,
    project_pca_whitening,
    save_pca_artifacts,
)
from src.core.megaloc_lora import (
    apply_megaloc_lora,
    extract_megaloc_lora_checkpoint,
    load_megaloc_lora,
    save_megaloc_lora,
)
from training.extract_hcmc_megaloc import _http_get_bytes, _refresh_mapillary_url, evaluate_vpr_retrieval


def _parse_compass(val: Any) -> float:
    try:
        if val is None or str(val).strip() == "":
            return -1.0
        return float(val) % 360.0
    except (TypeError, ValueError):
        return -1.0


def build_cosplace_classes(
    rows: List[Dict[str, Any]],
    cell_deg: float = 0.00225,
    num_angle_bins: int = 4,
    min_per_class: int = 4,
    max_per_class: int = 40,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Chia dữ liệu theo ô lưới ~250m x 250m (0.00225 deg) x 4 góc hướng la bàn (90 deg/bin).
    Chỉ giữ các lớp có >= min_per_class ảnh để mỗi batch PK có đủ cặp positive.
    """
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        try:
            la = float(r["lat"])
            lo = float(r["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        ang = _parse_compass(r.get("compass_angle"))
        abin = int(ang // (360.0 / max(1, num_angle_bins))) % max(1, num_angle_bins) if ang >= 0.0 else 0
        iy = int(math.floor(la / cell_deg))
        ix = int(math.floor(lo / cell_deg))
        ckey = f"cp_{iy}_{ix}_a{abin}"
        item = dict(r)
        item["_lat"] = la
        item["_lon"] = lo
        item["_compass"] = ang
        item["_class_key"] = ckey
        buckets.setdefault(ckey, []).append(item)

    rng = random.Random(seed)
    valid_keys = sorted(k for k, v in buckets.items() if len(v) >= min_per_class)
    kept_rows: List[Dict[str, Any]] = []
    class_sizes: List[int] = []
    for cid, ckey in enumerate(valid_keys):
        items = list(buckets[ckey])
        if max_per_class > 0 and len(items) > max_per_class:
            rng.shuffle(items)
            items = items[:max_per_class]
        for it in items:
            it["_class_id"] = cid
            kept_rows.append(it)
        class_sizes.append(len(items))

    stats = {
        "total_input_rows": len(rows),
        "kept_rows": len(kept_rows),
        "num_classes": len(valid_keys),
        "median_class_size": int(np.median(class_sizes)) if class_sizes else 0,
        "min_class_size": int(min(class_sizes)) if class_sizes else 0,
    }
    return kept_rows, stats


class GeoPKBatchSampler(Sampler[List[int]]):
    """Lấy mẫu P lớp x K ảnh/lớp trong mỗi batch để tối ưu hóa GeoMultiSimilarityLoss."""

    def __init__(
        self,
        class_ids: Sequence[int],
        p_classes: int = 8,
        k_per_class: int = 4,
        steps_per_epoch: Optional[int] = None,
        seed: int = 42,
    ):
        self.by_class: Dict[int, List[int]] = {}
        for idx, cid in enumerate(class_ids):
            self.by_class.setdefault(int(cid), []).append(idx)
        self.classes = sorted(self.by_class.keys())
        self.p_classes = min(int(p_classes), max(1, len(self.classes)))
        self.k_per_class = max(2, int(k_per_class))
        self.seed = int(seed)
        self.epoch = 0
        default_steps = max(1, len(class_ids) // max(1, self.p_classes * self.k_per_class))
        self.steps_per_epoch = int(steps_per_epoch or default_steps)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        cls_pool = list(self.classes)
        for _ in range(self.steps_per_epoch):
            rng.shuffle(cls_pool)
            chosen_classes = cls_pool[: self.p_classes]
            batch: List[int] = []
            for c in chosen_classes:
                pool_idx = self.by_class[c]
                if len(pool_idx) >= self.k_per_class:
                    batch.extend(rng.sample(pool_idx, self.k_per_class))
                else:
                    batch.extend(rng.choices(pool_idx, k=self.k_per_class))
            yield batch


def _find_perspective_coeffs(dst_pts: List[Tuple[float, float]], src_pts: List[Tuple[float, float]]) -> List[float]:
    matrix = []
    for (p1x, p1y), (p2x, p2y) in zip(dst_pts, src_pts):
        matrix.append([p1x, p1y, 1, 0, 0, 0, -p2x * p1x, -p2x * p1y])
        matrix.append([0, 0, 0, p1x, p1y, 1, -p2y * p1x, -p2y * p1y])
    A = np.asarray(matrix, dtype=np.float64)
    B = np.asarray([c for pt in src_pts for c in pt], dtype=np.float64)
    coeffs = np.linalg.lstsq(A, B, rcond=None)[0]
    return coeffs.tolist()


def augment_street_pil(image: Image.Image, rng: Optional[random.Random] = None) -> Image.Image:
    """
    Augmentation thuần PIL/NumPy (0 phụ thuộc torchvision):
    mô phỏng góc chụp cầm tay, thay đổi ánh sáng Sài Gòn & phối cảnh nghiêng nhẹ.
    """
    r = rng or random
    im = ImageOps.exif_transpose(image)
    if im.mode != "RGB":
        im = im.convert("RGB")
    w, h = im.size
    if w < 32 or h < 32:
        return im

    # 1) RandomResizedCrop (scale 0.65..1.0)
    scale = r.uniform(0.65, 1.0)
    aspect = r.uniform(0.85, 1.18)
    target_area = w * h * scale
    cw = min(w, max(32, int(round(math.sqrt(target_area * aspect)))))
    ch = min(h, max(32, int(round(math.sqrt(target_area / aspect)))))
    left = r.randint(0, max(0, w - cw))
    top = r.randint(0, max(0, h - ch))
    im = im.crop((left, top, left + cw, top + ch))

    # 2) ColorJitter nhẹ
    if r.random() < 0.8:
        im = ImageEnhance.Brightness(im).enhance(r.uniform(0.78, 1.22))
        im = ImageEnhance.Contrast(im).enhance(r.uniform(0.80, 1.20))
        im = ImageEnhance.Color(im).enhance(r.uniform(0.82, 1.18))

    # 3) RandomPerspective nhẹ (distortion <= 0.12)
    if r.random() < 0.4:
        nw, nh = im.size
        dx = nw * 0.12
        dy = nh * 0.12
        src = [(0.0, 0.0), (float(nw), 0.0), (float(nw), float(nh)), (0.0, float(nh))]
        dst = [
            (r.uniform(0, dx), r.uniform(0, dy)),
            (nw - r.uniform(0, dx), r.uniform(0, dy)),
            (nw - r.uniform(0, dx), nh - r.uniform(0, dy)),
            (r.uniform(0, dx), nh - r.uniform(0, dy)),
        ]
        try:
            coeffs = _find_perspective_coeffs(src, dst)
            im = im.transform((nw, nh), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BILINEAR)
        except Exception:
            pass
    return im


class GeoMultiSimilarityLoss(nn.Module):
    """
    Multi-Similarity Loss có nhận thức khoảng cách địa lý & góc la bàn thực tế:
    - Positive: dist <= pos_max_m (100m) AND (thiếu góc HOẶC lệch góc <= 60 độ)
    - Negative: dist > neg_min_m (300m) -> vùng đệm [100m, 300m] giữ trung lập!
    """

    def __init__(
        self,
        alpha: float = 2.0,
        beta: float = 50.0,
        base: float = 0.5,
        eps: float = 0.1,
        pos_max_m: float = 100.0,
        neg_min_m: float = 300.0,
        max_angle_diff: float = 60.0,
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.base = float(base)
        self.eps = float(eps)
        self.pos_max_m = float(pos_max_m)
        self.neg_min_m = float(neg_min_m)
        self.max_angle_diff = float(max_angle_diff)

    @torch.no_grad()
    def build_pair_masks(
        self,
        coords_deg: torch.Tensor,
        angles_deg: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rad = torch.deg2rad(coords_deg.float())
        lat = rad[:, 0:1]
        lon = rad[:, 1:2]
        dlat = lat - lat.T
        dlon = lon - lon.T
        a = torch.sin(dlat * 0.5) ** 2 + torch.cos(lat) * torch.cos(lat.T) * (torch.sin(dlon * 0.5) ** 2)
        dist_m = 6371008.8 * 2.0 * torch.arcsin(torch.clamp(torch.sqrt(torch.clamp(a, min=0.0)), max=1.0))

        eye = torch.eye(len(coords_deg), dtype=torch.bool, device=coords_deg.device)
        valid_a = angles_deg >= 0.0
        both_angles = valid_a[:, None] & valid_a[None, :]
        raw_diff = torch.abs(angles_deg[:, None] - angles_deg[None, :])
        circ_diff = torch.minimum(raw_diff, 360.0 - raw_diff)
        angle_ok = (~both_angles) | (circ_diff <= self.max_angle_diff)

        pos_mask = (dist_m <= self.pos_max_m) & angle_ok & (~eye)
        neg_mask = (dist_m > self.neg_min_m) & (~eye)
        return pos_mask, neg_mask

    def forward(
        self,
        embeddings: torch.Tensor,
        coords_deg: torch.Tensor,
        angles_deg: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        emb = F.normalize(embeddings.float(), p=2, dim=-1)
        sim_mat = emb @ emb.T
        pos_mask, neg_mask = self.build_pair_masks(coords_deg, angles_deg)

        losses: List[torch.Tensor] = []
        valid_anchors = 0
        pos_pairs_total = int(pos_mask.sum().item())
        neg_pairs_total = int(neg_mask.sum().item())

        for i in range(emb.size(0)):
            pos_idx = torch.where(pos_mask[i])[0]
            neg_idx = torch.where(neg_mask[i])[0]
            if len(pos_idx) == 0 or len(neg_idx) == 0:
                continue

            pos_s = sim_mat[i, pos_idx]
            neg_s = sim_mat[i, neg_idx]

            # Multi-Similarity hard pair mining
            min_pos = pos_s.min()
            max_neg = neg_s.max()
            hard_pos = pos_s[pos_s < max_neg + self.eps]
            hard_neg = neg_s[neg_s > min_pos - self.eps]
            if len(hard_pos) == 0:
                hard_pos = pos_s
            if len(hard_neg) == 0:
                hard_neg = neg_s

            pos_loss = (1.0 / self.alpha) * torch.log1p(torch.sum(torch.exp(-self.alpha * (hard_pos - self.base))))
            neg_loss = (1.0 / self.beta) * torch.log1p(torch.sum(torch.exp(self.beta * (hard_neg - self.base))))
            losses.append(pos_loss + neg_loss)
            valid_anchors += 1

        if not losses:
            zero = (emb * 0.0).sum()
            return zero, {"valid_anchors": 0, "pos_pairs": pos_pairs_total, "neg_pairs": neg_pairs_total}

        return torch.stack(losses).mean(), {
            "valid_anchors": valid_anchors,
            "pos_pairs": pos_pairs_total,
            "neg_pairs": neg_pairs_total,
        }


class CachedImageClassDataset(Dataset):
    """Dataset đọc ảnh JPEG đã cache trên ổ SSD tạm (/content/scratch -> 0 ảnh trong source/)."""

    def __init__(self, items: List[Dict[str, Any]], augment: bool = True, seed: int = 42):
        self.items = items
        self.augment = augment
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, float, float, float]:
        it = self.items[idx]
        with Image.open(it["_local_path"]) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        if self.augment:
            rgb = augment_street_pil(rgb)
        pix = preprocess_megaloc_pil(rgb)
        return pix, float(it["_lat"]), float(it["_lon"]), float(it["_compass"])


def cache_training_images_to_scratch(
    rows: List[Dict[str, Any]],
    scratch_dir: str,
    max_side: int = 384,
    workers: int = 32,
    timeout: int = 8,
) -> List[Dict[str, Any]]:
    """
    Tải ảnh vào thư mục tạm ngoài source/ (ví dụ /content/lora_scratch trên Colab SSD)
    và thu gọn về max_side=384px để 5 epochs chạy cực nhanh không phụ thuộc mạng lặp lại.
    """
    os.makedirs(scratch_dir, exist_ok=True)
    mly_token = os.environ.get("MAPILLARY_TOKEN", "").strip() or None

    def _fetch_one(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        uid = str(row["record_uid"])
        out_p = os.path.join(scratch_dir, f"{uid}.jpg")
        if os.path.exists(out_p) and os.path.getsize(out_p) > 1024:
            it = dict(row)
            it["_local_path"] = out_p
            return it

        url = str(row.get("image_url") or "").strip()
        if not url:
            return None
        refreshed = False
        for attempt in range(2):
            try:
                sc, raw = _http_get_bytes(url, timeout=timeout)
                if sc in (403, 410) and not refreshed and row.get("source") == "mapillary_v4" and mly_token:
                    nu = _refresh_mapillary_url(str(row.get("source_image_id") or ""), mly_token)
                    refreshed = True
                    if nu:
                        url = nu
                        continue
                if sc >= 400:
                    continue
                im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
                if max(im.size) > max_side:
                    im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
                im.save(out_p, format="JPEG", quality=90)
                it = dict(row)
                it["_local_path"] = out_p
                return it
            except Exception:
                time.sleep(0.2 * (attempt + 1))
        return None

    ready: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        it = iter(rows)
        in_flight = set()
        for _ in range(min(len(rows), workers * 4)):
            try:
                in_flight.add(pool.submit(_fetch_one, next(it)))
            except StopIteration:
                break
        done_cnt = 0
        while in_flight:
            done_f, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for f in done_f:
                in_flight.remove(f)
                done_cnt += 1
                res = f.result()
                if res is not None:
                    ready.append(res)
                try:
                    in_flight.add(pool.submit(_fetch_one, next(it)))
                except StopIteration:
                    pass
            if done_cnt % 2000 == 0 or not in_flight:
                rate = done_cnt / max(0.1, time.perf_counter() - t0)
                print(f"[LoRA Cache] {done_cnt}/{len(rows)} | cached={len(ready)} | {rate:.1f} img/s", flush=True)
    return ready


def _enable_block_grad_checkpointing(model: nn.Module, start_block: int) -> None:
    """Bọc gradient checkpointing cho các block cuối DINOv2 để tiết kiệm VRAM T4 GPU."""
    blocks = model.backbone.blocks
    for i in range(start_block, len(blocks)):
        orig_block = blocks[i]

        class _CheckpointedBlock(nn.Module):
            def __init__(self, inner: nn.Module):
                super().__init__()
                self.inner = inner

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if self.training and torch.is_grad_enabled():
                    return torch.utils.checkpoint.checkpoint(self.inner, x, use_reentrant=False)
                return self.inner(x)

        if not isinstance(orig_block, _CheckpointedBlock):
            # Giữ nguyên cấu trúc attribute nếu LoRA đã gắn xong bên trong orig_block
            blocks[i] = _CheckpointedBlock(orig_block)


def _encode_dataset_with_model(
    model: nn.Module,
    items: List[Dict[str, Any]],
    device: str,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ds = CachedImageClassDataset(items, augment=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    feats_list = []
    coords_list = []
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        for pix, lat, lon, _ in dl:
            pix = pix.to(device)
            if device.startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = F.normalize(model(pix).float(), p=2, dim=-1)
            else:
                out = F.normalize(model(pix).float(), p=2, dim=-1)
            feats_list.append(out.detach().cpu().numpy().astype(np.float16))
            coords_list.append(torch.stack([lat, lon], dim=1).numpy().astype(np.float32))
    if was_training:
        model.train()
    feats = np.concatenate(feats_list, axis=0) if feats_list else np.zeros((0, 8448), dtype=np.float16)
    coords = np.concatenate(coords_list, axis=0) if coords_list else np.zeros((0, 2), dtype=np.float32)
    seq_ids = np.arange(len(items), dtype=np.int32)
    return feats, coords, seq_ids


def train_v3_lora_vpr(
    meta_dir: str,
    scratch_dir: str,
    out_dir: str,
    base_weights_path: Optional[str] = None,
    epochs: int = 5,
    p_classes: int = 8,
    k_per_class: int = 4,
    lr: float = 1e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.1,
    num_last_blocks: int = 4,
    max_train_images: int = 18000,
    max_val_images: int = 1500,
    seed: int = 42,
    device: Optional[str] = None,
    use_grad_checkpoint: bool = True,
    custom_model_factory: Optional[Callable[[], nn.Module]] = None,
    pre_cached_train: Optional[List[Dict[str, Any]]] = None,
    pre_cached_val: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Huấn luyện LoRA cho MegaLoc (4 block cuối DINOv2 + SALAD head) trên dữ liệu TP.HCM.
    """
    os.makedirs(out_dir, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # 1. Nạp dữ liệu CosPlace >= 4 ảnh/ô từ hcmc_v3_train_meta.csv
    if pre_cached_train is None:
        train_csv = os.path.join(meta_dir, "hcmc_v3_train_meta.csv")
        with open(train_csv, "r", encoding="utf-8", newline="") as f:
            raw_train = list(csv.DictReader(f))
        cos_rows, cos_stats = build_cosplace_classes(raw_train, cell_deg=0.00225, num_angle_bins=4, min_per_class=4, max_per_class=32, seed=seed)
        if max_train_images > 0 and len(cos_rows) > max_train_images:
            # Ưu tiên giữ nguyên cả lớp dày thay vì cắt lẻ từng ảnh
            rng = random.Random(seed)
            by_cid: Dict[int, List[Dict[str, Any]]] = {}
            for r in cos_rows:
                by_cid.setdefault(int(r["_class_id"]), []).append(r)
            cids = sorted(by_cid.keys(), key=lambda c: -len(by_cid[c]))
            selected: List[Dict[str, Any]] = []
            for c in cids:
                if len(selected) + len(by_cid[c]) > max_train_images and selected:
                    continue
                selected.extend(by_cid[c])
            cos_rows = selected
        train_ready = cache_training_images_to_scratch(cos_rows, os.path.join(scratch_dir, "train"))
        # Re-filter after download in case any cell lost too many images
        kept_ids = {r["record_uid"] for r in train_ready}
        train_items, cos_stats = build_cosplace_classes([r for r in cos_rows if r["record_uid"] in kept_ids], cell_deg=0.00225, min_per_class=2, seed=seed)
        path_map = {r["record_uid"]: r["_local_path"] for r in train_ready}
        for r in train_items:
            r["_local_path"] = path_map[r["record_uid"]]
    else:
        train_items = list(pre_cached_train)
        cos_stats = {"kept_rows": len(train_items), "num_classes": len({r["_class_id"] for r in train_items})}

    if pre_cached_val is None:
        val_csv = os.path.join(meta_dir, "hcmc_v3_val_meta.csv")
        with open(val_csv, "r", encoding="utf-8", newline="") as f:
            raw_val = list(csv.DictReader(f))[:max_val_images]
        val_items = cache_training_images_to_scratch(
            [dict(r, _lat=float(r["lat"]), _lon=float(r["lon"]), _compass=_parse_compass(r.get("compass_angle"))) for r in raw_val],
            os.path.join(scratch_dir, "val"),
        )
    else:
        val_items = list(pre_cached_val)

    # 2. Khởi tạo MegaLoc & gắn LoRA
    if custom_model_factory is not None:
        model = custom_model_factory()
    else:
        enc = MegaLocEncoder(weights_path=base_weights_path, offline=False, device="cpu")
        model = enc.model
    lora_info = apply_megaloc_lora(
        model,
        r=lora_r,
        lora_alpha=lora_alpha,
        dropout=lora_dropout,
        num_last_blocks=num_last_blocks,
        unfreeze_agg_head=True,
    )
    if use_grad_checkpoint and hasattr(getattr(model, "backbone", None), "blocks"):
        start_b = max(0, len(model.backbone.blocks) - num_last_blocks)
        _enable_block_grad_checkpointing(model, start_block=start_b)

    model = model.to(dev)
    criterion = GeoMultiSimilarityLoss(alpha=2.0, beta=50.0, base=0.5, pos_max_m=100.0, neg_min_m=300.0, max_angle_diff=60.0)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.startswith("cuda"))

    # Tập val-reference nhỏ (trích một phần train_items làm mốc đo sự tiến bộ Val Acc@200m theo từng epoch)
    ref_probe_items = train_items[: min(2500, len(train_items))]
    class_ids = [int(it["_class_id"]) for it in train_items]
    sampler = GeoPKBatchSampler(class_ids=class_ids, p_classes=p_classes, k_per_class=k_per_class, seed=seed)
    train_ds = CachedImageClassDataset(train_items, augment=True, seed=seed)

    # Zero-shot Val baseline trước epoch 1 (vì LoRA B=0 lúc init)
    model.eval()
    ref_f0, ref_c0, ref_s0 = _encode_dataset_with_model(model, ref_probe_items, device=dev)
    val_f0, val_c0, _ = _encode_dataset_with_model(model, val_items, device=dev)
    val0 = evaluate_vpr_retrieval(val_f0, val_c0, ref_f0, ref_c0, ref_seq_ids=ref_s0, device=dev)["top1"] if len(val_f0) else {"acc_200m": 0.0}
    print(f"[Epoch 00 Baseline] Val Acc@200m={val0.get('acc_200m', 0.0)}% | Median={val0.get('median_error_m', 0)}m", flush=True)

    best_val_acc200 = float(val0.get("acc_200m", 0.0))
    best_ckpt_path = os.path.join(out_dir, "megaloc_hcmc_lora.pt")
    # Save baseline state cleanly so output file always exists even if epochs=1 doesn't improve
    # NOTE: Keep un-checkpointed raw blocks for clean parameter names!
    history: List[Dict[str, Any]] = []

    def _save_clean_ckpt(meta: Dict[str, Any]) -> None:
        # Strip _CheckpointedBlock wrapper prefix ".inner." so saved keys match clean MegaLoc names
        payload = extract_megaloc_lora_checkpoint(model, lora_config=lora_info, extra_meta=meta)
        clean_sd = {k.replace(".inner.", "."): v for k, v in payload["delta_state_dict"].items()}
        payload["delta_state_dict"] = clean_sd
        torch.save(payload, best_ckpt_path)

    _save_clean_ckpt({"epoch": 0, "val_metrics": val0})

    for ep in range(1, epochs + 1):
        model.train()
        dl = DataLoader(train_ds, batch_sampler=sampler, num_workers=0)
        ep_losses: List[float] = []
        valid_steps = 0
        t_ep = time.perf_counter()

        for step, (pix, lats, lons, angs) in enumerate(dl, start=1):
            pix = pix.to(dev, non_blocking=True)
            coords_t = torch.stack([lats, lons], dim=1).to(dev)
            angs_t = angs.to(dev)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev.startswith("cuda")):
                emb = model(pix)
                loss, st = criterion(emb, coords_t, angs_t)

            if st["valid_anchors"] > 0 and torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                ep_losses.append(float(loss.detach().cpu().item()))
                valid_steps += 1

            if step % 50 == 0 or step == len(dl):
                avg_l = float(np.mean(ep_losses)) if ep_losses else 0.0
                print(f"[Epoch {ep:02d}/{epochs:02d}] step {step}/{len(dl)} | loss={avg_l:.4f} | valid_steps={valid_steps}", flush=True)

        scheduler.step()

        model.eval()
        ref_fe, ref_ce, ref_se = _encode_dataset_with_model(model, ref_probe_items, device=dev)
        val_fe, val_ce, _ = _encode_dataset_with_model(model, val_items, device=dev)
        val_ep = evaluate_vpr_retrieval(val_fe, val_ce, ref_fe, ref_ce, ref_seq_ids=ref_se, device=dev)["top1"] if len(val_fe) else {"acc_200m": 0.0}
        acc200 = float(val_ep.get("acc_200m", 0.0))
        avg_loss = round(float(np.mean(ep_losses)) if ep_losses else 0.0, 5)
        rec_ep = {
            "epoch": ep,
            "train_loss": avg_loss,
            "val_metrics": val_ep,
            "elapsed_s": round(time.perf_counter() - t_ep, 1),
        }
        history.append(rec_ep)
        print(f"[Epoch {ep:02d} Done] loss={avg_loss:.4f} | Val Acc@200m={acc200:.2f}% | Median={val_ep.get('median_error_m')}m", flush=True)

        if acc200 >= best_val_acc200:
            best_val_acc200 = acc200
            _save_clean_ckpt({"epoch": ep, "val_metrics": val_ep})

    manifest = {
        "schema_version": "hcmc_v3_lora_v1.0",
        "cosplace_stats": cos_stats,
        "lora_config": lora_info,
        "epochs": epochs,
        "lr": lr,
        "baseline_val_metrics": val0,
        "best_val_acc200m": best_val_acc200,
        "history": history,
        "lora_checkpoint": best_ckpt_path,
        "checkpoint_size_mb": round(os.path.getsize(best_ckpt_path) / (1024 * 1024), 2),
    }
    with open(os.path.join(out_dir, "lora_v3_4_train_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def evaluate_lora_gate(
    baseline_e3_manifest_path: str,
    lora_e3_manifest_path: str,
    hard20_gain_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Cổng tuyển chọn Gate V3-4 minh bạch:
    CHỈ kích hoạt E3-LoRA nếu thắng >= +2.0% Acc@200m hoặc Acc@500m trên Locked Test
    (và không làm tụt Hard-20 không chữ).
    """
    with open(baseline_e3_manifest_path, "r", encoding="utf-8") as f:
        b = json.load(f)
    with open(lora_e3_manifest_path, "r", encoding="utf-8") as f:
        l = json.load(f)

    b_top1 = b.get("pca1024_no_whiten_test_top1") or (b.get("e3_test_pca512") or {}).get("top1", {})
    l_top1 = l.get("pca1024_no_whiten_test_top1") or (l.get("e3_test_pca512") or {}).get("top1", {})

    d_acc200 = round(float(l_top1.get("acc_200m", 0.0)) - float(b_top1.get("acc_200m", 0.0)), 2)
    d_acc500 = round(float(l_top1.get("acc_500m", 0.0)) - float(b_top1.get("acc_500m", 0.0)), 2)
    passed_test = (d_acc200 >= 2.0) or (d_acc500 >= 2.0)
    passed_hard20 = True if hard20_gain_pct is None else (float(hard20_gain_pct) >= 0.0)
    keep_lora = bool(passed_test and passed_hard20)
    return {
        "baseline_acc200m": b_top1.get("acc_200m"),
        "lora_acc200m": l_top1.get("acc_200m"),
        "delta_acc200m": d_acc200,
        "baseline_acc500m": b_top1.get("acc_500m"),
        "lora_acc500m": l_top1.get("acc_500m"),
        "delta_acc500m": d_acc500,
        "hard20_gain_pct": hard20_gain_pct,
        "decision": "KEEP_LORA" if keep_lora else "REJECT_LORA_KEEP_ZEROSHOT",
        "keep_lora": keep_lora,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage V3-4: Train MegaLoc LoRA (blocks 8..11) on HCMC V3")
    parser.add_argument("--meta-dir", default=os.path.join(ROOT_DIR, "training", "data_meta"))
    parser.add_argument("--scratch-dir", default="/content/v3_lora_scratch")
    parser.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "weights", "hcmc_v3_lora"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--p-classes", type=int, default=8)
    parser.add_argument("--k-per-class", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-train-images", type=int, default=18000)
    parser.add_argument("--max-val-images", type=int, default=1500)
    args = parser.parse_args()

    res = train_v3_lora_vpr(
        meta_dir=args.meta_dir,
        scratch_dir=args.scratch_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        p_classes=args.p_classes,
        k_per_class=args.k_per_class,
        lr=args.lr,
        max_train_images=args.max_train_images,
        max_val_images=args.max_val_images,
    )
    print("[V3-4 LoRA Training Complete]", json.dumps({
        "lora_config": res["lora_config"],
        "best_val_acc200m": res["best_val_acc200m"],
        "checkpoint_size_mb": res["checkpoint_size_mb"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
