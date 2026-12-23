# ==============================================================================
# TEST SUITE: Lam Dong V4-1..V4-3 (Arbiter V2, Hospitality POIs, Dual-VA Bank,
#             Social Image Adapter & Category Filter)
# ==============================================================================

import csv
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.core.social_image_adapter import adapt_social_image
from src.retrieval.address_formatter import OfflineRegionAdminResolver, format_poi_address_fields
from src.retrieval.hcmc_localizer import (
    is_valid_landmark_poi,
    load_curated_venues_csv,
    load_hcmc_combined_pois,
    snap_pois_around_point,
)
from src.retrieval.hcmc_v3_engine import select_primary_anchor
from src.retrieval.ocr_poi_matcher import OCRPOIMatcher
from src.retrieval.region_config import load_region_config, resolve_region_paths
from src.retrieval.regional_localizer import RegionalLocalizer
from tools.build_region_osm_pois import classify_region_osm_tags
from tools.ingest_tourism_reference_bank import build_dual_reference_bank, compute_dhash_pil


class _DummySharedService:
    def __init__(self):
        self.root_dir = ROOT_DIR
        self.device = "cpu"
        self.offline = True


class _DummyProcessorObj:
    tokenizer = object()


class TestLDV4AccuracyAndHospitality(unittest.TestCase):
    def test_social_image_adapter_strips_fb_ui_bars_and_preserves_natural_photos(self):
        # 1) Facebook screenshot with solid white top/bottom bars + vibrant photo center
        fb_shot = Image.new("RGB", (320, 520), color=(252, 252, 252))
        draw = ImageDraw.Draw(fb_shot)
        for y in range(95, 415):
            for x in range(0, 320, 4):
                draw.point((x, y), fill=((x * 3) % 255, (y * 2) % 255, ((x + y) % 200) + 30))
        # Subtle caption line inside bottom white bar (keep strip flat overall)
        draw.line([(20, 470), (140, 470)], fill=(235, 235, 235), width=2)

        sv = adapt_social_image(fb_shot)
        self.assertTrue(sv["cropped_ui_borders"])
        self.assertEqual(sv["full_image"].size, (320, 520))
        self.assertLess(sv["scene_image"].size[1], 420)
        self.assertGreater(sv["scene_image"].size[1], 240)
        self.assertLess(sv["top_crop_image"].size[1], sv["scene_image"].size[1])

        # 2) Natural landscape photo with sky gradient should NOT be falsely cropped
        nat = Image.new("RGB", (320, 240))
        nd = ImageDraw.Draw(nat)
        for y in range(240):
            for x in range(320):
                nd.point((x, y), fill=(int((x + y) % 255), int((y * 2) % 255), 180))
        sv_nat = adapt_social_image(nat)
        self.assertFalse(sv_nat["cropped_ui_borders"])
        self.assertEqual(sv_nat["scene_image"].size, (320, 240))

    def test_hospitality_osm_tags_and_curated_lamdong_dataset(self):
        self.assertEqual(classify_region_osm_tags({"name": "Túi Mơ To", "amenity": "cafe"})[0], "cafe")
        self.assertEqual(classify_region_osm_tags({"name": "Dalat Palace", "tourism": "hotel"})[0], "hotel_or_resort")
        self.assertEqual(classify_region_osm_tags({"name": "Hoa Đỏ", "tourism": "guest_house"})[0], "homestay")
        self.assertEqual(classify_region_osm_tags({"name": "ZooDoo", "tourism": "zoo"})[0], "park")

        self.assertFalse(is_valid_landmark_poi({"poi_id": "x1", "name": "Ar Ti So", "category": "attraction"}))
        self.assertFalse(is_valid_landmark_poi({"poi_id": "x2", "name": "Coffee plantation", "category": "attraction"}))

        cfg = load_region_config("lamdong", root_dir=ROOT_DIR)
        paths = resolve_region_paths(ROOT_DIR, cfg)
        recs = load_hcmc_combined_pois(
            paths["osm_pois_jsonl"],
            paths["catalog_subset_jsonl"],
            exclude_street_bridge_noise=True,
            curated_venues_csv=paths["curated_venues_csv"],
            default_province=cfg["province_name"],
        )
        cafes = [r for r in recs if r["category"] == "cafe"]
        lodging = [r for r in recs if r["category"] in ("hotel_or_resort", "homestay", "hotel", "resort", "hostel")]
        self.assertGreaterEqual(len(cafes), 390)
        self.assertGreaterEqual(len(lodging), 450)

        resolver = OfflineRegionAdminResolver(cfg, recs)
        curated_only = load_curated_venues_csv(paths["curated_venues_csv"], default_province=cfg["province_name"])
        self.assertGreaterEqual(len(curated_only), 35)
        for c in curated_only:
            addr = format_poi_address_fields(c, resolver=resolver)["address"]
            self.assertIn("Lâm Đồng", addr)

    def test_select_primary_anchor_lamdong_override_and_category_filter(self):
        va_ranked = [
            (0.805, {"poi_id": "datanla", "name": "Thác Datanla", "lat": 11.9012, "lon": 108.4490}),
            (0.710, {"poi_id": "pongour", "name": "Thác Pongour", "lat": 11.6882, "lon": 108.2651}),
        ]
        gc_ev = {"top1_lat": 11.465, "top1_lon": 107.752, "top1_sim": 0.42, "cluster_spread_km": 2.4}
        vpr_c = {"center_lat": 11.915, "center_lon": 108.446, "top1_lat": 11.915, "top1_lon": 108.446, "top1_sim": 0.3714}

        # Lam Dong mode overrides unconverged MegaLoc when strong VA hits
        res_ld = select_primary_anchor(
            ocr_confirmed_poi=None,
            vpr_consensus=vpr_c,
            vpr_converged=False,
            corridor_vpr_hit=None,
            va_ranked=va_ranked,
            va_strong_global=True,
            geoclip_evidence=gc_ev,
            vpr_rescue_va_threshold=0.36,
            vpr_rescue_geoclip_threshold=0.30,
            va_priority_min_sim=0.78,
            va_priority_min_margin=0.02,
            va_override_unconverged_vpr_max=0.68,
        )
        self.assertEqual(res_ld["decision_source"], "VISUAL_ANCHOR_RESCUE")
        self.assertAlmostEqual(res_ld["lat"], 11.9012, places=4)

        # HCMC legacy defaults preserve MEGALOC_TOP1_SUGGESTION
        res_hcmc = select_primary_anchor(
            ocr_confirmed_poi=None,
            vpr_consensus=vpr_c,
            vpr_converged=False,
            corridor_vpr_hit=None,
            va_ranked=va_ranked,
            va_strong_global=True,
            geoclip_evidence=gc_ev,
        )
        self.assertEqual(res_hcmc["decision_source"], "MEGALOC_TOP1_SUGGESTION")

        # Category filter on snap_pois_around_point
        sample_pois = [
            {"poi_id": "p_park", "name": "Công viên Lâm Đồng", "category": "park", "lat": 11.940, "lon": 108.445, "province": "Tỉnh Lâm Đồng"},
            {"poi_id": "p_cafe", "name": "Tiệm Cà Phê Túi Mơ To", "category": "cafe", "lat": 11.941, "lon": 108.446, "province": "Tỉnh Lâm Đồng"},
            {"poi_id": "p_hotel", "name": "Hoa Đỏ Homestay", "category": "homestay", "lat": 11.942, "lon": 108.444, "province": "Tỉnh Lâm Đồng"},
        ]
        coords_rad = np.radians([[r["lat"], r["lon"]] for r in sample_pois])
        z_clip = torch.ones((1, 768), dtype=torch.float32)

        only_cafes = snap_pois_around_point(
            pred_lat=11.941, pred_lon=108.445, z_clip=z_clip,
            poi_records=sample_pois, poi_coords_rad=coords_rad,
            clip_model=None, tokenizer=None, prompt_cfg=None,
            category_filter="cafe", default_province="Tỉnh Lâm Đồng",
        )
        self.assertEqual([c["poi_id"] for c in only_cafes], ["p_cafe"])

        only_lodging = snap_pois_around_point(
            pred_lat=11.941, pred_lon=108.445, z_clip=z_clip,
            poi_records=sample_pois, poi_coords_rad=coords_rad,
            clip_model=None, tokenizer=None, prompt_cfg=None,
            category_filter="lodging", default_province="Tỉnh Lâm Đồng",
        )
        self.assertEqual([c["poi_id"] for c in only_lodging], ["p_hotel"])

    def test_ocr_aliases_for_hospitality_venues(self):
        cfg = load_region_config("lamdong", root_dir=ROOT_DIR)
        paths = resolve_region_paths(ROOT_DIR, cfg)
        curated = load_curated_venues_csv(paths["curated_venues_csv"], default_province=cfg["province_name"])
        matcher = OCRPOIMatcher(curated)

        res_homestay = matcher.match_detailed([{"text": "Hoa đỏ HOMESTAY", "conf": 0.96}])
        self.assertIsNotNone(res_homestay["confirmed_poi"])
        self.assertEqual(res_homestay["confirmed_poi"]["poi_id"], "curated_hoa_do_homestay")

        res_zoodoo = matcher.match_detailed([{"text": "ZOODOO CAFE ZOO", "conf": 0.95}])
        self.assertIsNotNone(res_zoodoo["confirmed_poi"])
        self.assertEqual(res_zoodoo["confirmed_poi"]["poi_id"], "curated_zoodoo_dalat")

    def test_dual_reference_bank_rejects_street_urls_and_leaked_eval_dhash(self):
        with tempfile.TemporaryDirectory() as tmp:
            cur_csv = os.path.join(tmp, "curated.csv")
            with open(cur_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["venue_slug", "poi_id", "name", "category", "lat", "lon", "district", "province", "address", "aliases", "wiki_query"])
                w.writeheader()
                w.writerow({
                    "venue_slug": "tui_mo_to",
                    "poi_id": "curated_tui_mo_to",
                    "name": "Tiệm Cà Phê Túi Mơ To",
                    "category": "cafe",
                    "lat": "11.946518",
                    "lon": "108.488504",
                    "district": "TP. Đà Lạt",
                    "province": "Tỉnh Lâm Đồng",
                    "address": "Hẻm 31 Sào Nam, TP. Đà Lạt, Tỉnh Lâm Đồng",
                    "aliases": "Tui Mo To",
                    "wiki_query": "",
                })

            inbox = os.path.join(tmp, "inbox", "tui_mo_to")
            os.makedirs(inbox, exist_ok=True)
            leaked_img = Image.new("RGB", (96, 96), color=(110, 40, 200))
            leaked_img.save(os.path.join(inbox, "01_leaked.jpg"))
            clean_img = Image.new("RGB", (96, 96), color=(20, 210, 80))
            for k in range(96):
                clean_img.putpixel((k, k // 2), (250, 250, 10))
            clean_img.save(os.path.join(inbox, "02_clean.jpg"))

            eval_csv = os.path.join(tmp, "eval_manifest.csv")
            with open(eval_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["eval_id", "dhash"])
                w.writeheader()
                w.writerow({"eval_id": "E1", "dhash": compute_dhash_pil(leaked_img)})

            anc_urls = os.path.join(tmp, "anc_urls.json")
            with open(anc_urls, "w", encoding="utf-8") as f:
                json.dump({
                    "curated_tui_mo_to": {
                        "name": "Tiệm Cà Phê Túi Mơ To",
                        "urls": ["https://scontent.fsgn5-1.fna.fbcdn.net/street_dashcam.jpg"],
                    }
                }, f)

            out_dir = os.path.join(tmp, "geo_out")
            os.makedirs(out_dir, exist_ok=True)
            # Copy existing minimal model files so RegionalLocalizer can verify load
            geo_src = os.path.join(ROOT_DIR, "weights", "geoclip_lamdong")
            for fn in ("model_manifest.json", "image_encoder_mlp_lamdong.pth", "location_encoder_lamdong.pth", "lamdong_gps_coords.npy", "lamdong_geo_embeddings.npy"):
                with open(os.path.join(geo_src, fn), "rb") as s_f, open(os.path.join(out_dir, fn), "wb") as d_f:
                    d_f.write(s_f.read())

            def _fake_clip(imgs):
                arr = np.ones((len(imgs), 768), dtype=np.float32) / np.sqrt(768.0)
                return arr.astype(np.float16)

            def _fake_vpr(imgs):
                arr = np.ones((len(imgs), 1024), dtype=np.float32) / np.sqrt(1024.0)
                return arr.astype(np.float16)

            meta = build_dual_reference_bank(
                region_id="lamdong",
                curated_csv_path=cur_csv,
                anchor_pois_path="nonexistent_anchor.json",
                anchor_urls_path=anc_urls,
                inbox_dir=os.path.join(tmp, "inbox"),
                out_dir=out_dir,
                eval_manifests=[eval_csv],
                fetch_wikimedia=False,
                custom_clip_fn=_fake_clip,
                custom_megaloc_fn=_fake_vpr,
            )
            self.assertEqual(meta["blocked_eval_near_dups"], 1)
            self.assertEqual(meta["street_dashcam_urls_rejected"], 1)
            self.assertEqual(meta["num_anchors"], 1)
            self.assertEqual(meta["total_vectors"], 1)
            self.assertEqual(meta["vpr_dim"], 1024)

            with patch("src.retrieval.hcmc_localizer.AutoProcessor.from_pretrained", return_value=_DummyProcessorObj()):
                loc = RegionalLocalizer(
                    shared_service=_DummySharedService(),
                    hcmc_weights_dir=out_dir,
                    region_config="lamdong",
                    load_base_for_compare=False,
                    verify_checksums=True,
                )
                self.assertIsNotNone(loc.visual_anchor_vecs)
                self.assertIsNotNone(loc.visual_anchor_vpr_vecs)
                scores, ranked = loc._score_visual_anchors(
                    torch.ones((1, 768), dtype=torch.float32),
                    q_vpr_pca=np.ones((1024,), dtype=np.float32),
                )
                self.assertGreater(ranked[0][0], 1.1)


if __name__ == "__main__":
    unittest.main()
