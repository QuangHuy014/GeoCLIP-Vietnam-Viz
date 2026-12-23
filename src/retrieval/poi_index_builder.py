# ==============================================================================
# MODULE: POI Geo & Visual Embedding Index Builder
# RESPONSIBILITY: Pre-encode geo_index.pt (LocationEncoder) & visual_index.pt (CLIP)
# ==============================================================================

import os
import sqlite3
import sys
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from data_pipeline.embedding_auditor import audit_embeddings
from src.core.location_encoder import LocationEncoder


def build_geo_index(
    sqlite_path: str,
    weights_path: str,
    out_path: str,
    device: str = "cpu",
    batch_size: int = 1024,
) -> Dict:
    """Tiền mã hóa LocationEncoder embeddings cho toàn bộ POI trong SQLite snapshot."""
    con = sqlite3.connect(sqlite_path)
    try:
        rows = con.execute("SELECT poi_id, lat, lon FROM pois ORDER BY rowid_num ASC").fetchall()
    finally:
        con.close()

    poi_ids = [r[0] for r in rows]
    coords = torch.tensor([[float(r[1]), float(r[2])] for r in rows], dtype=torch.float32)

    encoder = LocationEncoder(weights_path=weights_path).to(device)
    encoder.eval()

    feats: List[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, len(coords), batch_size):
            batch = coords[i : i + batch_size].to(device)
            feats.append(encoder(batch).cpu())

    geo_matrix = torch.cat(feats, dim=0) if feats else torch.empty((0, 512))
    audit = audit_embeddings(geo_matrix, poi_ids, expected_dim=512, near_dup_threshold=1.01)
    if not audit["valid"]:
        raise RuntimeError(f"Geo embedding audit failed: {audit}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({"poi_ids": poi_ids, "embeddings": geo_matrix}, out_path)
    return {"out_path": out_path, "audit": audit}


def build_visual_index_from_folder(
    images_root: str,
    image_encoder,
    out_path: str,
) -> Dict:
    """
    Encode ảnh tham chiếu theo cấu trúc thư mục: images_root/<poi_id>/*.jpg|png|webp
    (Gộp trung bình chuẩn hóa L2 nếu một POI có nhiều ảnh mẫu).
    """
    if not os.path.exists(images_root):
        return {"out_path": out_path, "count": 0, "skipped": "no_images_root"}

    poi_ids: List[str] = []
    poi_vecs: List[torch.Tensor] = []
    exts = {".jpg", ".jpeg", ".png", ".webp"}

    for entry in sorted(os.listdir(images_root)):
        poi_dir = os.path.join(images_root, entry)
        if not os.path.isdir(poi_dir):
            continue
        img_files = [
            os.path.join(poi_dir, fn)
            for fn in sorted(os.listdir(poi_dir))
            if os.path.splitext(fn)[1].lower() in exts
        ]
        if not img_files:
            continue

        vecs: List[torch.Tensor] = []
        with torch.no_grad():
            for img_path in img_files:
                img = Image.open(img_path).convert("RGB")
                px = image_encoder.preprocess_image(img)
                v = image_encoder(px).cpu().squeeze(0)
                v = v / (torch.linalg.norm(v) + 1e-8)
                vecs.append(v)

        mean_vec = torch.stack(vecs, dim=0).mean(dim=0)
        mean_vec = mean_vec / (torch.linalg.norm(mean_vec) + 1e-8)
        poi_ids.append(entry)
        poi_vecs.append(mean_vec)

    if not poi_vecs:
        return {"out_path": out_path, "count": 0, "skipped": "no_valid_images"}

    vis_matrix = torch.stack(poi_vecs, dim=0)
    audit = audit_embeddings(vis_matrix, poi_ids, expected_dim=vis_matrix.shape[1])
    if not audit["valid"]:
        raise RuntimeError(f"Visual embedding audit failed: {audit}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({"poi_ids": poi_ids, "embeddings": vis_matrix}, out_path)
    return {"out_path": out_path, "count": len(poi_ids), "audit": audit}


if __name__ == "__main__":
    sqlite_p = os.path.join(root_dir, "data", "pilot_pn_gv", "poi_pn_gv.sqlite")
    weights_p = os.path.join(root_dir, "weights", "location_encoder_weights.pth")
    geo_out = os.path.join(root_dir, "data", "pilot_pn_gv", "geo_index.pt")
    res = build_geo_index(sqlite_p, weights_p, geo_out)
    print(f"[IndexBuilder] Geo index ready: {res}")
