# ==============================================================================
# MODULE: GeoCLIP-HCMC Contrastive Trainer & Gallery Builder (Stage 3 / Colab GPU)
# RESPONSIBILITY: Warm-start from global GeoCLIP -> fine-tune high-frequency RFF
#                 capsules + ImageMLP with InfoNCE + masked HCMC hard negatives
# ==============================================================================

import argparse
import hashlib
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.hcmc_location_encoder import HCMCGeoLocationEncoder, TrainableImageEncoderMLP
from src.gis.distance_metrics import calculate_batch_haversine_distance, compute_distance_accuracy_metrics


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_hcmc_gps_gallery(
    bounds: Dict[str, float],
    grid_step_deg: float = 0.00135,
    osm_pois_jsonl: Optional[str] = None,
    catalog_jsonl: Optional[str] = None,
) -> np.ndarray:
    """
    Build reference coordinate gallery (G, 2) combining uniform ~150m HCMC grid
    and all known HCMC POI coordinates.
    """
    lat_min = float(bounds["lat_min"])
    lat_max = float(bounds["lat_max"])
    lon_min = float(bounds["lon_min"])
    lon_max = float(bounds["lon_max"])

    lats = np.arange(lat_min, lat_max + 1e-9, grid_step_deg, dtype=np.float32)
    lons = np.arange(lon_min, lon_max + 1e-9, grid_step_deg, dtype=np.float32)
    glat, glon = np.meshgrid(lats, lons, indexing="ij")
    grid_pts = np.stack([glat.ravel(), glon.ravel()], axis=1)

    extra_pts: List[List[float]] = []
    for path in (osm_pois_jsonl, catalog_jsonl):
        if not path or not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                la = float(rec["lat"])
                lo = float(rec["lon"])
                if lat_min <= la <= lat_max and lon_min <= lo <= lon_max:
                    extra_pts.append([la, lo])

    if extra_pts:
        all_pts = np.concatenate([grid_pts, np.asarray(extra_pts, dtype=np.float32)], axis=0)
    else:
        all_pts = grid_pts

    # Deduplicate rounded to 5 decimals (~1.1m precision) deterministically
    rounded = np.round(all_pts, 5)
    _, unique_idx = np.unique(rounded, axis=0, return_index=True)
    unique_idx.sort()
    return all_pts[unique_idx].astype(np.float32)


def add_gps_jitter_meters(
    coords: torch.Tensor,
    jitter_std_m: float = 20.0,
    bounds: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    if jitter_std_m <= 0.0:
        return coords
    # ~111,320 m per deg latitude; near HCMC lat ~10.8 deg cos(lat)~0.982 -> ~109,300 m/deg lon
    dlat = (torch.randn(coords.shape[0], device=coords.device) * jitter_std_m) / 111320.0
    dlon = (torch.randn(coords.shape[0], device=coords.device) * jitter_std_m) / 109300.0
    out = coords + torch.stack([dlat, dlon], dim=-1)
    if bounds:
        out[:, 0] = out[:, 0].clamp(float(bounds["lat_min"]), float(bounds["lat_max"]))
        out[:, 1] = out[:, 1].clamp(float(bounds["lon_min"]), float(bounds["lon_max"]))
    return out


def approx_distance_matrix_meters(c1: torch.Tensor, c2: torch.Tensor) -> torch.Tensor:
    """Fast local planar approximation accurate to <1% across HCMC 22km x 25km box."""
    lat_scale = 111320.0
    lon_scale = 109300.0
    dy = (c1[:, 0:1] - c2[:, 0:1].T) * lat_scale
    dx = (c1[:, 1:2] - c2[:, 1:2].T) * lon_scale
    return torch.sqrt(dx * dx + dy * dy + 1e-8)


@torch.inference_mode()
def encode_gallery_coords(
    loc_encoder: nn.Module,
    coords_np: np.ndarray,
    batch_size: int = 2048,
    device: str = "cpu",
) -> torch.Tensor:
    loc_encoder.eval()
    parts: List[torch.Tensor] = []
    coords_t = torch.from_numpy(coords_np).float()
    for start in range(0, len(coords_t), batch_size):
        batch = coords_t[start : start + batch_size].to(device)
        emb = F.normalize(loc_encoder(batch).float(), p=2, dim=-1)
        parts.append(emb)
    return torch.cat(parts, dim=0)


@torch.inference_mode()
def evaluate_localization(
    clip_feats_np: np.ndarray,
    gt_coords_np: np.ndarray,
    img_mlp: nn.Module,
    loc_encoder: nn.Module,
    gallery_coords_np: np.ndarray,
    device: str = "cpu",
    batch_size: int = 512,
) -> Dict[str, Any]:
    if len(clip_feats_np) == 0:
        return {"count": 0}
    img_mlp.eval()
    loc_encoder.eval()

    gal_emb = encode_gallery_coords(loc_encoder, gallery_coords_np, device=device)  # (G, 512)
    pred_coords_list: List[np.ndarray] = []

    feats_t = torch.from_numpy(clip_feats_np).float()
    for start in range(0, len(feats_t), batch_size):
        xb = feats_t[start : start + batch_size].to(device)
        z_img = F.normalize(img_mlp(xb).float(), p=2, dim=-1)
        sim = z_img @ gal_emb.T
        top1_idx = sim.argmax(dim=1).detach().cpu().numpy()
        pred_coords_list.append(gallery_coords_np[top1_idx])

    pred_coords = np.concatenate(pred_coords_list, axis=0)
    gt_list = [(float(r[0]), float(r[1])) for r in gt_coords_np]
    pred_list = [(float(r[0]), float(r[1])) for r in pred_coords]
    base_metrics = compute_distance_accuracy_metrics(gt_list, pred_list, thresholds_km=[1, 5, 25])
    dists_km = np.asarray(calculate_batch_haversine_distance(gt_list, pred_list), dtype=np.float64)
    return {
        "count": int(len(gt_coords_np)),
        "mean_error_km": float(base_metrics["mean_error_km"]),
        "median_error_km": float(base_metrics["median_error_km"]),
        "acc_500m": round(float(np.mean(dists_km <= 0.5) * 100.0), 2),
        "acc_1km": round(float(np.mean(dists_km <= 1.0) * 100.0), 2),
        "acc_2_5km": round(float(np.mean(dists_km <= 2.5) * 100.0), 2),
        "acc_5km": round(float(np.mean(dists_km <= 5.0) * 100.0), 2),
    }


def train_geoclip_hcmc(
    clip_cache_dir: str,
    config_path: str,
    out_dir: str,
    base_mlp_path: Optional[str] = None,
    base_loc_path: Optional[str] = None,
    epochs: int = 35,
    batch_size: int = 512,
    hard_neg_count: int = 2048,
    min_neg_dist_m: float = 300.0,
    jitter_std_m: float = 20.0,
    eval_every: int = 2,
    seed: int = 42,
    device: Optional[str] = None,
    osm_pois_jsonl: Optional[str] = None,
    catalog_jsonl: Optional[str] = None,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    bounds = cfg["bounds"]
    model_cfg = cfg["model"]
    sigmas = tuple(float(s) for s in (list(model_cfg["base_sigmas"]) + list(model_cfg["hcmc_high_sigmas"])))

    train_feats = np.load(os.path.join(clip_cache_dir, "hcmc_train_clip_fp16.npy"), allow_pickle=False)
    train_coords = np.load(os.path.join(clip_cache_dir, "hcmc_train_coords.npy"), allow_pickle=False)
    val_feats = np.load(os.path.join(clip_cache_dir, "hcmc_val_clip_fp16.npy"), allow_pickle=False)
    val_coords = np.load(os.path.join(clip_cache_dir, "hcmc_val_coords.npy"), allow_pickle=False)
    test_feats = np.load(os.path.join(clip_cache_dir, "hcmc_test_clip_fp16.npy"), allow_pickle=False)
    test_coords = np.load(os.path.join(clip_cache_dir, "hcmc_test_coords.npy"), allow_pickle=False)

    gallery_coords = build_hcmc_gps_gallery(
        bounds=bounds,
        grid_step_deg=float(cfg["mapillary"]["balance_cell_deg"]),
        osm_pois_jsonl=osm_pois_jsonl,
        catalog_jsonl=catalog_jsonl,
    )

    # 1. Evaluate Pretrained Base GeoCLIP before fine-tuning (if base weights provided)
    base_val_metrics: Dict[str, Any] = {}
    base_test_metrics: Dict[str, Any] = {}
    if base_mlp_path and os.path.exists(base_mlp_path) and base_loc_path and os.path.exists(base_loc_path):
        base_img_mlp = TrainableImageEncoderMLP(base_mlp_weights_path=base_mlp_path, dropout_p=0.0).to(dev)
        base_loc_enc = HCMCGeoLocationEncoder(
            sigmas=tuple(float(s) for s in model_cfg["base_sigmas"]),
            base_weights_path=base_loc_path,
            seed=seed,
            device=dev,
        )
        base_val_metrics = evaluate_localization(val_feats, val_coords, base_img_mlp, base_loc_enc, gallery_coords, device=dev)
        base_test_metrics = evaluate_localization(test_feats, test_coords, base_img_mlp, base_loc_enc, gallery_coords, device=dev)
        print(f"[Baseline Pretrained] Val: {base_val_metrics} | Test: {base_test_metrics}", flush=True)

    # 2. Initialize HCMC Models
    img_mlp = TrainableImageEncoderMLP(base_mlp_weights_path=base_mlp_path, dropout_p=0.1).to(dev)
    loc_encoder = HCMCGeoLocationEncoder(
        sigmas=sigmas,
        base_weights_path=base_loc_path,
        seed=seed,
        device=dev,
    )
    logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32, device=dev))

    base_cap_count = len(model_cfg["base_sigmas"])
    new_cap_params = []
    base_cap_params = []
    for i in range(len(sigmas)):
        cap_params = [p for p in loc_encoder._modules[f"LocEnc{i}"].parameters() if p.requires_grad]
        if i >= base_cap_count:
            new_cap_params.extend(cap_params)
        else:
            base_cap_params.extend(cap_params)

    param_groups = [
        {"params": list(img_mlp.parameters()) + [logit_scale], "lr": 1e-4, "weight_decay": 1e-4},
        {"params": base_cap_params, "lr": 1e-4, "weight_decay": 1e-4},
    ]
    if new_cap_params:
        param_groups.append({"params": new_cap_params, "lr": 3e-4, "weight_decay": 1e-4})

    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    train_ds = TensorDataset(torch.from_numpy(train_feats).float(), torch.from_numpy(train_coords).float())
    eff_bs = min(batch_size, max(4, len(train_ds)))
    train_loader = DataLoader(train_ds, batch_size=eff_bs, shuffle=True, drop_last=False)

    gal_tensor = torch.from_numpy(gallery_coords).float().to(dev)

    best_score = (float("-inf"), float("inf"))  # maximize Acc@1km, tiebreak minimize median_error_km
    best_mlp_sd: Optional[Dict[str, torch.Tensor]] = None
    best_loc_sd: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        img_mlp.train()
        loc_encoder.train()
        epoch_loss = 0.0
        steps = 0

        for x_clip, x_coord in train_loader:
            x_clip = x_clip.to(dev)
            x_coord = x_coord.to(dev)
            jittered = add_gps_jitter_meters(x_coord, jitter_std_m=jitter_std_m, bounds=bounds)

            # Sample hard geographic negatives from HCMC gallery
            k_neg = min(hard_neg_count, len(gal_tensor))
            neg_idx = torch.randint(0, len(gal_tensor), (k_neg,), device=dev)
            neg_coords = gal_tensor[neg_idx]

            z_img = F.normalize(img_mlp(x_clip), p=2, dim=-1)
            z_pos = F.normalize(loc_encoder(jittered), p=2, dim=-1)
            z_neg = F.normalize(loc_encoder(neg_coords), p=2, dim=-1)

            all_loc = torch.cat([z_pos, z_neg], dim=0)  # (B + K_neg, 512)
            scale = logit_scale.exp().clamp(max=100.0)
            logits_i2l = scale * (z_img @ all_loc.T)

            # Mask negative queue entries closer than min_neg_dist_m to positive GPS
            if k_neg > 0:
                neg_dists = approx_distance_matrix_meters(x_coord, neg_coords)
                too_close = neg_dists < min_neg_dist_m
                logits_i2l[:, len(x_coord) :] = logits_i2l[:, len(x_coord) :].masked_fill(too_close, -1e4)

            logits_l2i = scale * (z_pos @ z_img.T)
            targets = torch.arange(len(x_clip), device=dev, dtype=torch.long)
            loss = 0.5 * (F.cross_entropy(logits_i2l, targets) + F.cross_entropy(logits_l2i, targets))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(img_mlp.parameters()) + list(loc_encoder.parameters()), max_norm=2.0
            )
            optimizer.step()

            epoch_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = epoch_loss / max(1, steps)

        val_metrics: Dict[str, Any] = {}
        if epoch == 1 or epoch == epochs or (epoch % eval_every == 0):
            val_metrics = evaluate_localization(val_feats, val_coords, img_mlp, loc_encoder, gallery_coords, device=dev)
            acc1 = float(val_metrics.get("acc_1km", 0.0))
            med = float(val_metrics.get("median_error_km", 999.0))
            score = (acc1, -med)
            if best_mlp_sd is None or score > best_score:
                best_score = score
                best_mlp_sd = {k: v.detach().cpu().clone() for k, v in img_mlp.mlp.state_dict().items()}
                best_loc_sd = {k: v.detach().cpu().clone() for k, v in loc_encoder.state_dict().items()}
            print(
                f"[Epoch {epoch:02d}/{epochs}] loss={avg_loss:.4f} | "
                f"val_med={med:.3f}km | val_acc1km={acc1:.2f}% | val_acc500m={val_metrics.get('acc_500m', 0.0):.2f}%",
                flush=True,
            )

        history.append({"epoch": epoch, "train_loss": round(avg_loss, 5), **({"val": val_metrics} if val_metrics else {})})

    # Restore best checkpoint & write artifacts
    os.makedirs(out_dir, exist_ok=True)
    if best_mlp_sd is not None:
        img_mlp.mlp.load_state_dict(best_mlp_sd, strict=True)
    if best_loc_sd is not None:
        loc_encoder.load_state_dict(best_loc_sd, strict=True)

    final_val_metrics = evaluate_localization(val_feats, val_coords, img_mlp, loc_encoder, gallery_coords, device=dev)
    final_test_metrics = evaluate_localization(test_feats, test_coords, img_mlp, loc_encoder, gallery_coords, device=dev)

    gal_emb_final = encode_gallery_coords(loc_encoder, gallery_coords, device=dev).detach().cpu().numpy().astype(np.float32)

    mlp_out_path = os.path.join(out_dir, "image_encoder_mlp_hcmc.pth")
    loc_out_path = os.path.join(out_dir, "location_encoder_hcmc.pth")
    gal_coords_path = os.path.join(out_dir, "hcmc_gps_coords.npy")
    gal_emb_path = os.path.join(out_dir, "hcmc_geo_embeddings.npy")

    torch.save({k: v.detach().cpu() for k, v in img_mlp.mlp.state_dict().items()}, mlp_out_path)
    torch.save({k: v.detach().cpu() for k, v in loc_encoder.state_dict().items()}, loc_out_path)
    np.save(gal_coords_path, gallery_coords.astype(np.float32))
    np.save(gal_emb_path, gal_emb_final)

    manifest = {
        "schema_version": "geoclip_hcmc_v1.0",
        "clip_model_name": model_cfg["clip_model_name"],
        "sigmas": list(sigmas),
        "bounds": bounds,
        "train_samples": int(len(train_feats)),
        "val_samples": int(len(val_feats)),
        "test_samples": int(len(test_feats)),
        "gallery_points": int(len(gallery_coords)),
        "epochs": epochs,
        "base_val_metrics": base_val_metrics,
        "hcmc_val_metrics": final_val_metrics,
        "base_test_metrics": base_test_metrics,
        "hcmc_test_metrics": final_test_metrics,
        "history": history,
        "artifacts": {
            "image_encoder_mlp_hcmc.pth": _sha256_file(mlp_out_path),
            "location_encoder_hcmc.pth": _sha256_file(loc_out_path),
            "hcmc_gps_coords.npy": _sha256_file(gal_coords_path),
            "hcmc_geo_embeddings.npy": _sha256_file(gal_emb_path),
        },
    }
    manifest_path = os.path.join(out_dir, "model_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("[Stage 3 Complete] Test Metrics Base vs HCMC:")
    print("  BASE:", json.dumps(base_test_metrics))
    print("  HCMC:", json.dumps(final_test_metrics))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Train GeoCLIP-HCMC and build GPS gallery")
    parser.add_argument("--clip-cache-dir", default=os.path.join(ROOT_DIR, "data", "hcmc_v1", "clip_cache"))
    parser.add_argument("--config", default=os.path.join(ROOT_DIR, "configs", "places365", "hcmc_training_config.json"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "weights", "geoclip_hcmc"))
    parser.add_argument("--base-mlp", default=os.path.join(ROOT_DIR, "weights", "image_encoder_mlp_weights.pth"))
    parser.add_argument("--base-loc", default=os.path.join(ROOT_DIR, "weights", "location_encoder_weights.pth"))
    parser.add_argument("--osm-pois", default=os.path.join(ROOT_DIR, "data", "hcmc_v1", "hcmc_osm_pois.jsonl"))
    parser.add_argument("--catalog-jsonl", default=os.path.join(ROOT_DIR, "data", "poi_v2", "v2_8a77f63ed007", "catalog.jsonl"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    train_geoclip_hcmc(
        clip_cache_dir=args.clip_cache_dir,
        config_path=args.config,
        out_dir=args.out_dir,
        base_mlp_path=args.base_mlp,
        base_loc_path=args.base_loc,
        epochs=args.epochs,
        batch_size=args.batch_size,
        osm_pois_jsonl=args.osm_pois,
        catalog_jsonl=args.catalog_jsonl,
    )


if __name__ == "__main__":
    main()
