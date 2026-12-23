# ==============================================================================
# UNIT & DATA QUALITY TESTS: Stage LD-1 (Lam Dong POIs, Anchors & Hard-20 Eval)
# ==============================================================================

import csv
import json
import os
import re
import sys
import unittest

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.evaluation.poi_v2_benchmark import hamming_hex
from src.retrieval.address_formatter import OfflineRegionAdminResolver, format_poi_address_fields
from src.retrieval.hcmc_localizer import load_hcmc_combined_pois
from src.retrieval.ocr_poi_matcher import GENERIC_STOP_WORDS
from src.retrieval.region_config import load_region_config, resolve_region_paths
from tools.build_hcmc_osm_pois import normalize_vn_text


class TestLD1LamDongDataAndEval(unittest.TestCase):
    def test_gate_ld1a_combined_pois_quality_and_100pct_vn_address(self):
        ld_cfg = load_region_config("lamdong", root_dir=root_dir)
        paths = resolve_region_paths(root_dir, ld_cfg)
        self.assertTrue(os.path.exists(paths["osm_pois_jsonl"]))
        self.assertTrue(os.path.exists(paths["catalog_subset_jsonl"]))

        recs = load_hcmc_combined_pois(
            paths["osm_pois_jsonl"],
            paths["catalog_subset_jsonl"],
            exclude_street_bridge_noise=True,
        )
        self.assertGreaterEqual(len(recs), 1400)
        viewpoints = [r for r in recs if r.get("category") == "viewpoint"]
        self.assertGreaterEqual(len(viewpoints), 180)

        resolver = OfflineRegionAdminResolver(ld_cfg, recs)
        bad_eng_re = re.compile(r"\b(?:Da\s*Lat|Dalat|Bao\s*Loc)\s+City\b|\bLam\s+Dong\s+Province\b|\bDistrict\s+\d+", re.IGNORECASE)
        for r in recs:
            fields = format_poi_address_fields(r, resolver=resolver)
            self.assertTrue(len(fields["address"].strip()) > 0, msg=f"Empty address for {r.get('poi_id')}")
            self.assertNotIn("TP. Hồ Chí Minh", fields["address"], msg=f"HCMC leak in {fields}")
            self.assertIsNone(bad_eng_re.search(fields["address"]), msg=f"English leak in {fields['address']}")
            if r.get("category") in ("landmark", "attraction"):
                self.assertGreater(len(str(r.get("name") or "").strip()), 3)

    def test_gate_ld1b_visual_anchors_cover_3_zones_and_clean_names(self):
        anchor_path = os.path.join(root_dir, "configs", "places365", "lamdong_anchor_pois.json")
        self.assertTrue(os.path.exists(anchor_path))
        with open(anchor_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        anchors = data.get("anchors") or []
        self.assertGreaterEqual(len(anchors), 60)
        self.assertLessEqual(len(anchors), 90)

        lats = [float(a["lat"]) for a in anchors]
        # Covers south Bao Loc (~11.46-11.65) through north Dalat/Lac Duong (>=12.0)
        self.assertTrue(any(la <= 11.65 for la in lats), "Missing southern Bao Loc / Pass anchors")
        self.assertTrue(any(11.65 < la < 11.88 for la in lats), "Missing central QL20 corridor anchors")
        self.assertTrue(any(la >= 11.90 for la in lats), "Missing northern Dalat / Lac Duong anchors")

        for a in anchors:
            nm_norm = normalize_vn_text(a["name"])
            self.assertNotIn(nm_norm, GENERIC_STOP_WORDS, msg=f"Generic anchor leaked: {a['name']}")
            self.assertGreaterEqual(len(a["name"].strip()), 5)

    def test_gate_ld1c_hard20_eval_manifest_unique_and_zero_dup_dhash(self):
        manifest_csv = os.path.join(root_dir, "docs", "places365", "eval_manifest_lamdong_hard20.csv")
        self.assertTrue(os.path.exists(manifest_csv))
        with open(manifest_csv, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        self.assertGreaterEqual(len(rows), 38)
        distinct_locs = {int(r["hard20_idx"]) for r in rows}
        self.assertEqual(len(distinct_locs), 20)

        zones = {r["zone"] for r in rows}
        self.assertEqual(zones, {"dalat_core", "baoloc_core", "ql20_corridor_landmarks"})

        shas = [r["sha256"] for r in rows]
        self.assertEqual(len(shas), len(set(shas)), "Duplicate SHA256 image detected in Lam Dong Hard-20")

        dhashes = [r["dhash"] for r in rows]
        for i in range(len(dhashes)):
            for j in range(i + 1, len(dhashes)):
                self.assertGreater(hamming_hex(dhashes[i], dhashes[j]), 4, msg=f"Near-dup dHash between {rows[i]['eval_id']} and {rows[j]['eval_id']}")

        eval_dir = os.path.abspath(os.path.join(root_dir, "..", "eval_images", "lamdong_hard20_eval"))
        if os.path.isdir(eval_dir):
            for r in rows:
                self.assertTrue(os.path.exists(os.path.join(eval_dir, r["file_reference"])), msg=f"Missing image file {r['file_reference']}")


if __name__ == "__main__":
    unittest.main()
