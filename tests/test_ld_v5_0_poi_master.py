# ==============================================================================
# TEST SUITE: Lam Dong V5-0 — POI master list builder (dedup rules, OSM long-tail
#             filter, district-market drop, pending venues) + sanity of the
#             committed data/lamdong_v1/lamdong_poi_master.csv.
# CPU-only, loads NO model weights.
# ==============================================================================

import csv
import json
import os
import sys
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from tools.build_lamdong_poi_master import (  # noqa: E402
    MASTER_FIELDS,
    OUT_CSV,
    REGION_JSON,
    _names_match,
    build_master,
    find_duplicate,
    has_distinctive_name,
    primary_type,
    select_osm_candidates,
)

ZONES = [{"zone_id": "dalat_core", "lat_min": 11.80, "lat_max": 12.10, "lon_min": 108.30, "lon_max": 108.62},
         {"zone_id": "baoloc_core", "lat_min": 11.42, "lat_max": 11.68, "lon_min": 107.68, "lon_max": 107.96}]


def _rec(name, cat="landmark", lat=11.94, lon=108.44, source="osm_longtail", poi_id=None, aliases=""):
    return {"poi_id": poi_id or f"id_{name}", "venue_slug": "", "name": name, "aliases": aliases,
            "category": cat, "lat": lat, "lon": lon, "district": "", "source": source,
            "tier": "core" if source != "osm_longtail" else "candidate"}


class TestNameRules(unittest.TestCase):
    def test_primary_type_is_first_type_word(self):
        self.assertEqual(primary_type("Đèo Prenn"), "pass")
        self.assertEqual(primary_type("Thác Prenn"), "waterfall")
        self.assertEqual(primary_type("Cầu Băng Tải (Vượt Hồ Cai Bảng)"), "bridge")
        self.assertEqual(primary_type("Samten Hills Dalat"), "hill")

    def test_names_match_respects_place_type(self):
        self.assertFalse(_names_match("Đèo Prenn", "Thác Prenn"))
        self.assertFalse(_names_match("Hồ Dambri", "Thác Đambri"))
        self.assertTrue(_names_match("Bao Dai waterfall", "Thác Bảo Đại"))
        self.assertTrue(_names_match("Chùa Tàu (Thiên Vương Cổ Sát)", "Thiên Vương Cổ Sát (Chùa Tàu)"))
        self.assertTrue(_names_match("Đồi trà cầu đất", "Doi tra Cau Dat"))

    def test_distinctive_name_filter(self):
        for generic in ("Waterfall", "Hồ 3", "Hồ 1019", "Đỉnh núi", "Hồ Huyện Đội"):
            self.assertFalse(has_distinctive_name(generic), generic)
        for good in ("Thác Ankroet", "Chùa Linh Quang", "Đèo Sacom"):
            self.assertTrue(has_distinctive_name(good), good)


class TestDuplicateRules(unittest.TestCase):
    def test_two_curated_venues_are_never_merged(self):
        a = _rec("Lưng Chừng Coffee", "cafe", source="curated")
        b = _rec("Horizon Coffee Đà Lạt", "cafe", lat=11.94001, source="curated")
        self.assertIsNone(find_duplicate(b, [a]))

    def test_different_groups_are_never_merged(self):
        falls = _rec("Thác Voi (Elephant Waterfall)", "landmark", source="curated", aliases="Elephant Waterfall")
        cafe = _rec("Elephant Café (Thác Voi)", "cafe", lat=11.9401, source="curated_x", aliases="Elephant Cafe")
        self.assertIsNone(find_duplicate(cafe, [falls]))

    def test_osm_pieces_of_one_pass_are_merged(self):
        kept = [_rec("Đèo Mimosa", lat=11.90, lon=108.45)]
        piece = _rec("Đèo Mimosa", lat=11.88, lon=108.46, poi_id="other_piece")
        dup = find_duplicate(piece, kept)
        self.assertIsNotNone(dup)
        self.assertTrue(dup[1].startswith("same_exact_name"))

    def test_same_name_far_apart_is_kept(self):
        a = _rec("Chùa Linh Quang", "religious", lat=11.9569, lon=108.4284)
        b = _rec("chùa Linh Quang", "religious", lat=11.5434, lon=107.7683, poi_id="bl")
        self.assertIsNone(find_duplicate(b, [a]))


class TestBuildMaster(unittest.TestCase):
    def test_markets_pending_cap_and_unique_slugs(self):
        curated = [_rec("Chợ Đà Lạt", "market", source="curated", poi_id="c1"),
                   _rec("Thác Datanla", "viewpoint", lat=11.90, lon=108.45, source="curated", poi_id="c2")]
        anchors = [_rec("Chợ Lạc Dương", "market", lat=12.0, lon=108.42, source="anchor", poi_id="a1"),
                   _rec("Thác Datanla", "viewpoint", lat=11.9001, lon=108.45, source="anchor_priority", poi_id="a2")]
        osm = [{"poi_id": f"o{i}", "name": f"Thác Số Mười {chr(65 + i)}", "category": "viewpoint",
                "lat": 11.85 + i * 0.02, "lon": 108.40, "record_status": "ACTIVE"} for i in range(6)]
        cands = select_osm_candidates(osm, ZONES)
        res = build_master(curated, anchors, cands, ZONES, max_total=6, pending=(("Kombi Land", ""),))
        rows, s = res["rows"], res["summary"]
        self.assertEqual(len(rows), 6)
        self.assertEqual(s["dropped_district_markets"], ["Chợ Lạc Dương"])
        self.assertIn("Chợ Đà Lạt", [r["name"] for r in rows])
        self.assertEqual([r["name"] for r in rows].count("Thác Datanla"), 1)
        self.assertEqual(rows[-1]["review_status"], "needs_coordinates")
        self.assertEqual(len({r["venue_slug"] for r in rows}), len(rows))
        self.assertEqual(set(rows[0].keys()), set(MASTER_FIELDS))


@unittest.skipUnless(os.path.exists(OUT_CSV), "lamdong_poi_master.csv not built yet")
class TestCommittedMasterList(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(OUT_CSV, "r", encoding="utf-8", newline="") as f:
            cls.rows = list(csv.DictReader(f))
        with open(REGION_JSON, "r", encoding="utf-8") as f:
            cls.bounds = json.load(f)["bounds"]

    def test_size_and_unique_ids(self):
        self.assertTrue(150 <= len(self.rows) <= 250, len(self.rows))
        self.assertEqual(len({r["poi_id"] for r in self.rows}), len(self.rows))
        self.assertEqual(len({r["venue_slug"] for r in self.rows}), len(self.rows))

    def test_coordinates_inside_lam_dong(self):
        b = self.bounds
        for r in self.rows:
            if r["review_status"] == "needs_coordinates":
                self.assertEqual(r["lat"], "")
                continue
            self.assertTrue(b["lat_min"] <= float(r["lat"]) <= b["lat_max"], r["name"])
            self.assertTrue(b["lon_min"] <= float(r["lon"]) <= b["lon_max"], r["name"])

    def test_every_curated_venue_is_kept(self):
        path = os.path.join(ROOT_DIR, "data", "lamdong_v1", "lamdong_curated_venues.csv")
        with open(path, "r", encoding="utf-8", newline="") as f:
            curated = {r["venue_slug"] for r in csv.DictReader(f)}
        self.assertTrue(curated <= {r["venue_slug"] for r in self.rows})

    def test_fame_tier_and_tier_values(self):
        self.assertTrue({r["fame_tier"] for r in self.rows} <= {"famous", "long_tail"})
        self.assertTrue({r["tier"] for r in self.rows} <= {"core", "candidate"})
        self.assertGreater(sum(r["fame_tier"] == "long_tail" for r in self.rows), 50)


if __name__ == "__main__":
    unittest.main()
