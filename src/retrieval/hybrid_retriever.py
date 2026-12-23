# ==============================================================================
# MODULE: Hybrid POI Retriever (Visual + OCR/FTS5 + Geo R-Tree + Calibration)
# RESPONSIBILITY: Retrieve Micro-POIs (cafes, parks, hotels) with calibrated % & error radius
# ==============================================================================

import os
import re
import sqlite3
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from data_pipeline.poi_schema import detect_brand, normalize_vi_text
from src.core.calibration import CalibrationParams, ConfidenceCalibrator
from src.gis.distance_metrics import estimate_expected_error_radius_km, haversine_distance


class HybridPOIRetriever:
    """
    Bộ truy xuất lai 3 tín hiệu cho quy mô cấp Quận -> TP.HCM -> Toàn quốc:
    1) FTS5 OCR/Text matching (tên quán, thương hiệu, số nhà, tên đường, quận)
    2) Visual Embedding similarity (ảnh tham chiếu POI trong FAISS/PyTorch matrix)
    3) Geo Location similarity (GeoCLIP LocationEncoder + R-Tree)
    """

    def __init__(
        self,
        sqlite_path: str,
        calibration_params: Optional[CalibrationParams] = None,
        visual_embeddings: Optional[torch.Tensor] = None,
        visual_poi_ids: Optional[List[str]] = None,
        geo_embeddings: Optional[torch.Tensor] = None,
        geo_poi_ids: Optional[List[str]] = None,
    ):
        if not os.path.exists(sqlite_path):
            raise FileNotFoundError(f"Không tìm thấy SQLite snapshot: {sqlite_path}")
        self.sqlite_path = sqlite_path
        self.calibrator = ConfidenceCalibrator(calibration_params)

        self.visual_embeddings = (
            F.normalize(visual_embeddings.float(), dim=1)
            if visual_embeddings is not None and len(visual_embeddings) > 0
            else None
        )
        self.visual_poi_index = (
            {pid: idx for idx, pid in enumerate(visual_poi_ids)}
            if visual_poi_ids is not None
            else {}
        )

        self.geo_embeddings = (
            F.normalize(geo_embeddings.float(), dim=1)
            if geo_embeddings is not None and len(geo_embeddings) > 0
            else None
        )
        self.geo_poi_index = (
            {pid: idx for idx, pid in enumerate(geo_poi_ids)}
            if geo_poi_ids is not None
            else {}
        )

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.sqlite_path)
        con.row_factory = sqlite3.Row
        return con

    @staticmethod
    def _clean_ocr_tokens(ocr_text: str) -> List[str]:
        norm = normalize_vi_text(ocr_text)
        # Loại bỏ các token chỉ là số quá dài (SĐT) hoặc từ nhiễu phổ biến
        tokens = []
        for tok in norm.split():
            if len(tok) >= 9 and tok.isdigit():
                continue
            if tok in {"vnd", "k", "sdt", "tel", "hotline", "open", "close"}:
                continue
            tokens.append(tok)
        return tokens

    @staticmethod
    def _has_address_cue(tokens: List[str], row: Dict) -> bool:
        street_norm = normalize_vi_text(row.get("street_name") or "")
        num_norm = normalize_vi_text(row.get("street_number") or "")
        joined = " ".join(tokens)
        if street_norm and street_norm in joined:
            return True
        if num_norm and num_norm in tokens and len(tokens) >= 2:
            return True
        return False

    def _fts_candidates(
        self,
        con: sqlite3.Connection,
        tokens: List[str],
        hint_district: Optional[str] = None,
        limit: int = 40,
    ) -> Dict[str, Tuple[Dict, float]]:
        if not tokens:
            return {}

        # Xây dựng truy vấn OR cho FTS5 an toàn (tránh lỗi cú pháp)
        safe_terms = [re.sub(r"[^a-z0-9]", "", t) for t in tokens if len(t) >= 2]
        if not safe_terms:
            return {}
        fts_query = " OR ".join(f'"{t}"*' for t in safe_terms[:12])

        sql = """
            SELECT p.*, bm25(pois_fts) AS bm25_score
            FROM pois_fts
            JOIN pois p ON p.poi_id = pois_fts.poi_id
            WHERE pois_fts MATCH ?
        """
        params: List[object] = [fts_query]
        if hint_district:
            sql += " AND (p.district_code = ? OR LOWER(p.district_name) LIKE ?)"
            params.extend([hint_district.upper(), f"%{hint_district.lower()}%"])
        sql += " ORDER BY bm25_score ASC LIMIT ?"
        params.append(limit)

        rows = con.execute(sql, params).fetchall()
        results: Dict[str, Tuple[Dict, float]] = {}
        joined_query = " ".join(tokens)
        q_brand, _ = detect_brand(joined_query)

        for r in rows:
            d = dict(r)
            # Điểm khớp chữ chuẩn hóa [0, 1]
            poi_kw = d.get("ocr_keywords") or d.get("normalized_name") or ""
            poi_tokens = set(poi_kw.split())
            overlap = sum(1 for t in safe_terms if t in poi_tokens)
            token_ratio = overlap / max(1, len(set(safe_terms)))

            bonus = 0.0
            if d.get("normalized_name") and d["normalized_name"] in joined_query:
                bonus += 0.25
            if q_brand != "NONE" and d.get("brand_code") == q_brand:
                bonus += 0.20
            if self._has_address_cue(tokens, d):
                bonus += 0.25

            ocr_score = min(1.0, 0.55 * token_ratio + bonus)
            results[d["poi_id"]] = (d, ocr_score)
        return results

    def _visual_candidates(
        self,
        con: sqlite3.Connection,
        image_embedding: torch.Tensor,
        hint_district: Optional[str] = None,
        limit: int = 40,
    ) -> Dict[str, Tuple[Dict, float]]:
        if self.visual_embeddings is None or not self.visual_poi_index:
            return {}

        q = F.normalize(image_embedding.float().view(1, -1), dim=1)
        sims = (q @ self.visual_embeddings.t()).squeeze(0)
        k = min(limit * 2, sims.shape[0])
        top_vals, top_idx = torch.topk(sims, k=k)

        inv_index = {idx: pid for pid, idx in self.visual_poi_index.items()}
        cand_ids = [inv_index[int(i)] for i in top_idx if int(i) in inv_index]
        if not cand_ids:
            return {}

        placeholders = ",".join("?" for _ in cand_ids)
        sql = f"SELECT * FROM pois WHERE poi_id IN ({placeholders})"
        params: List[object] = list(cand_ids)
        if hint_district:
            sql += " AND (district_code = ? OR LOWER(district_name) LIKE ?)"
            params.extend([hint_district.upper(), f"%{hint_district.lower()}%"])

        rows_by_id = {dict(r)["poi_id"]: dict(r) for r in con.execute(sql, params).fetchall()}
        out: Dict[str, Tuple[Dict, float]] = {}
        for val, idx in zip(top_vals.tolist(), top_idx.tolist()):
            pid = inv_index.get(idx)
            if pid and pid in rows_by_id:
                # Chuyển cosine [-1, 1] -> [0, 1]
                score = max(0.0, min(1.0, (val + 1.0) * 0.5 if val < 0 else val))
                out[pid] = (rows_by_id[pid], score)
                if len(out) >= limit:
                    break
        return out

    def _geo_candidates(
        self,
        con: sqlite3.Connection,
        geo_embedding: torch.Tensor,
        hint_district: Optional[str] = None,
        limit: int = 40,
    ) -> Dict[str, Tuple[Dict, float]]:
        if self.geo_embeddings is None or not self.geo_poi_index:
            return {}

        q = F.normalize(geo_embedding.float().view(1, -1), dim=1)
        sims = (q @ self.geo_embeddings.t()).squeeze(0)
        k = min(limit * 2, sims.shape[0])
        top_vals, top_idx = torch.topk(sims, k=k)

        inv_index = {idx: pid for pid, idx in self.geo_poi_index.items()}
        cand_ids = [inv_index[int(i)] for i in top_idx if int(i) in inv_index]
        if not cand_ids:
            return {}

        placeholders = ",".join("?" for _ in cand_ids)
        sql = f"SELECT * FROM pois WHERE poi_id IN ({placeholders})"
        params: List[object] = list(cand_ids)
        if hint_district:
            sql += " AND (district_code = ? OR LOWER(district_name) LIKE ?)"
            params.extend([hint_district.upper(), f"%{hint_district.lower()}%"])

        rows_by_id = {dict(r)["poi_id"]: dict(r) for r in con.execute(sql, params).fetchall()}
        out: Dict[str, Tuple[Dict, float]] = {}
        for val, idx in zip(top_vals.tolist(), top_idx.tolist()):
            pid = inv_index.get(idx)
            if pid and pid in rows_by_id:
                score = max(0.0, min(1.0, val))
                out[pid] = (rows_by_id[pid], score)
                if len(out) >= limit:
                    break
        return out

    def retrieve(
        self,
        image_embedding: Optional[torch.Tensor] = None,
        ocr_text: Optional[str] = None,
        geo_embedding: Optional[torch.Tensor] = None,
        hint_district: Optional[str] = None,
        top_k: int = 5,
    ) -> Dict:
        """
        Truy xuất hợp nhất đa tín hiệu & trả về Top-K kèm Calibrated Confidence (%) + Sai số ước tính.
        """
        tokens = self._clean_ocr_tokens(ocr_text or "")
        con = self._connect()
        try:
            fts_map = self._fts_candidates(con, tokens, hint_district=hint_district)
            vis_map = (
                self._visual_candidates(con, image_embedding, hint_district=hint_district)
                if image_embedding is not None
                else {}
            )
            geo_map = (
                self._geo_candidates(con, geo_embedding, hint_district=hint_district)
                if geo_embedding is not None
                else {}
            )
        finally:
            con.close()

        all_ids = set(fts_map) | set(vis_map) | set(geo_map)
        if not all_ids:
            return {
                "match_mode": "LOW_CONFIDENCE_OOD",
                "calibrated_confidence_percent": 5.0,
                "expected_error": {
                    "expected_error_km": 25.0,
                    "expected_error_meters": 25000.0,
                    "formatted_error": "±25.0 km",
                    "accuracy_tier": "OUT_OF_RANGE",
                },
                "predictions": [],
            }

        # Điều chỉnh trọng số động theo tín hiệu thực tế có mặt
        has_ocr = len(fts_map) > 0
        has_vis = len(vis_map) > 0
        has_geo = len(geo_map) > 0

        w_vis = 0.55 if has_vis else 0.0
        w_ocr = 0.35 if has_ocr else 0.0
        w_geo = 0.10 if has_geo else 0.0
        if has_ocr and not has_vis:
            w_ocr = 0.85 if has_geo else 1.0
            w_geo = 0.15 if has_geo else 0.0
        elif has_vis and not has_ocr:
            w_vis = 0.85 if has_geo else 1.0
            w_geo = 0.15 if has_geo else 0.0
        else:
            total_w = w_vis + w_ocr + w_geo
            if total_w > 0:
                w_vis, w_ocr, w_geo = w_vis / total_w, w_ocr / total_w, w_geo / total_w

        merged: List[Dict] = []
        any_address_cue = False
        for pid in all_ids:
            row = (fts_map.get(pid) or vis_map.get(pid) or geo_map.get(pid))[0]
            s_vis = vis_map[pid][1] if pid in vis_map else 0.0
            s_ocr = fts_map[pid][1] if pid in fts_map else 0.0
            s_geo = geo_map[pid][1] if pid in geo_map else 0.0

            fused = w_vis * s_vis + w_ocr * s_ocr + w_geo * s_geo
            if tokens and self._has_address_cue(tokens, row):
                any_address_cue = True

            item = dict(row)
            item["visual_score"] = round(s_vis, 4)
            item["ocr_score"] = round(s_ocr, 4)
            item["geo_score"] = round(s_geo, 4)
            item["fused_score"] = round(fused, 4)
            merged.append(item)

        merged.sort(key=lambda x: x["fused_score"], reverse=True)
        top_candidates = merged[: max(1, min(10, top_k))]

        # Tính margin với ứng viên khác cụm (> 100m) để hiệu chuẩn % chính xác
        top1 = top_candidates[0]
        top1_score = top1["fused_score"]
        non_neighbor_score = 0.0
        for cand in top_candidates[1:]:
            d_km = haversine_distance((top1["lat"], top1["lon"]), (cand["lat"], cand["lon"]))
            if d_km > 0.1:
                non_neighbor_score = cand["fused_score"]
                break

        top_margin = max(0.0, top1_score - non_neighbor_score)
        match_mode = self.calibrator.classify_match_mode(top_candidates, has_address_cue=any_address_cue)

        predictions: List[Dict] = []
        for idx, cand in enumerate(top_candidates, start=1):
            local_margin = max(0.0, cand["fused_score"] - non_neighbor_score) if idx == 1 else 0.0
            cal_pct = self.calibrator.calibrate_score(cand["fused_score"], local_margin)
            lat, lon = float(cand["lat"]), float(cand["lon"])
            predictions.append({
                "rank": idx,
                "poi_id": cand["poi_id"],
                "name": cand["name"],
                "category": cand["category"],
                "province": cand["province_name"],
                "district": cand["district_name"],
                "ward": cand.get("ward_name") or "",
                "address": cand.get("full_address") or "",
                "region": cand["region_code"],
                "brand_code": cand["brand_code"],
                "brand_name": cand["brand_name"],
                "poi_granularity": cand["poi_granularity"],
                "spatial_radius_m": cand["spatial_radius_m"],
                "description": cand["description"],
                "lat": lat,
                "lon": lon,
                "prob_percent": cal_pct,
                "calibrated_confidence_percent": cal_pct,
                "fused_score": cand["fused_score"],
                "match_mode": match_mode if idx == 1 else "CANDIDATE",
                "gmaps_url": f"https://www.google.com/maps?q={lat:.6f},{lon:.6f}",
            })

        expected_err = estimate_expected_error_radius_km(predictions)
        return {
            "match_mode": match_mode,
            "calibrated_confidence_percent": predictions[0]["calibrated_confidence_percent"],
            "expected_error": expected_err,
            "predictions": predictions,
        }
