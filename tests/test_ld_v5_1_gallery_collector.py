# ==============================================================================
# TEST SUITE: Lam Dong V5-1 — POI reference gallery collector.
#   Query building, title relevance, source adapters (fake HTTP, no network),
#   SerpApi budget planning, cache, image normalization, dedup, outliers,
#   splits (T1 / VAL / gallery) and coverage report. No model weights loaded.
# ==============================================================================

import io
import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import tools.collect_poi_reference_images as collector  # noqa: E402
from tools.collect_poi_reference_images import (  # noqa: E402
    JsonCache,
    OpenverseClient,
    SerpApiClient,
    WikimediaClient,
    add_candidates,
    assign_splits,
    build_queries,
    compute_dhash,
    coverage_report,
    dedup_rows,
    normalize_image_bytes,
    outlier_mask,
    ownership_score,
    plan_serpapi,
    search_serpapi,
    serpapi_query_for,
    support_status,
    text_matches_poi,
)

DATANLA = {"poi_id": "p_datanla", "venue_slug": "thac_datanla", "name": "Thác Datanla", "aliases": "Datanla Waterfall",
           "category": "viewpoint", "group": "landmark", "lat": "11.9014", "lon": "108.4497", "zone": "dalat_core",
           "tier": "core", "fame_tier": "famous"}
COLLINE = {"poi_id": "p_colline", "venue_slug": "colline", "name": "Colline Dalat Hotel", "aliases": "Hotel Colline Dalat",
           "category": "hotel_or_resort", "group": "lodging", "lat": "11.94", "lon": "108.43", "zone": "dalat_core",
           "tier": "core", "fame_tier": "long_tail"}
DOMAINE = {"poi_id": "p_domaine", "venue_slug": "domaine", "name": "Nhà thờ Domaine de Marie", "aliases": "",
           "category": "religious", "group": "landmark", "lat": "11.94", "lon": "108.43", "zone": "dalat_core",
           "tier": "core", "fame_tier": "famous"}


_REAL_MANIFEST = collector.MANIFEST_JSONL


def setUpModule():
    # never let a test overwrite data/lamdong_v1/poi_gallery_manifest.jsonl
    collector.MANIFEST_JSONL = os.path.join(tempfile.mkdtemp(dir=os.environ.get("TMP") or None), "manifest.jsonl")


def tearDownModule():
    collector.MANIFEST_JSONL = _REAL_MANIFEST


def _jpeg(w=400, h=300, seed=0) -> bytes:
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8))
    buf = io.BytesIO()
    im.save(buf, format="JPEG")
    return buf.getvalue()


class TestQueriesAndRelevance(unittest.TestCase):
    def test_build_queries_ascii_and_alias(self):
        qs = build_queries(DATANLA)
        self.assertEqual(qs[0], "thac datanla")
        self.assertIn("datanla waterfall", qs)
        self.assertIn("datanla dalat", qs)

    def test_title_relevance_needs_all_distinctive_tokens(self):
        self.assertTrue(text_matches_poi("Datanla waterfall, Da Lat", DATANLA))
        self.assertFalse(text_matches_poi("Pongour waterfall", DATANLA))

    def test_single_token_name_needs_location_word(self):
        self.assertFalse(text_matches_poi("Colline di Toscana", COLLINE))
        self.assertTrue(text_matches_poi("Hotel Colline, Dalat Vietnam", COLLINE))

    def test_serpapi_query_adds_place_once(self):
        self.assertEqual(serpapi_query_for(DATANLA), "Thác Datanla Đà Lạt")
        self.assertEqual(serpapi_query_for(COLLINE), "Colline Dalat Hotel")


class TestOwnershipAndGenericNames(unittest.TestCase):
    def test_shared_photo_goes_to_the_more_specific_poi(self):
        palace = {"name": "Dinh Bao Dai 1", "aliases": ""}
        falls = {"name": "Thác Bảo Đại", "aliases": ""}
        self.assertGreater(ownership_score("Bao Dai Palace 1, Dalat", palace), ownership_score("Bao Dai Palace 1, Dalat", falls))
        self.assertGreater(ownership_score("Bao Dai waterfall", falls), ownership_score("Bao Dai waterfall", palace))
        self.assertEqual(ownership_score("Bao Dai, Da Lat", palace), ownership_score("Bao Dai, Da Lat", falls))

    def test_generic_english_name_needs_full_phrase(self):
        view = {"name": "Dalat View Hotel", "aliases": "Dalat View|Da Lat View"}
        self.assertFalse(text_matches_poi("Beautiful view of Dalat city", view))
        self.assertTrue(text_matches_poi("Dalat View Hotel lobby", view))


class TestAdapters(unittest.TestCase):
    def test_openverse_filters_irrelevant_and_dashcam(self):
        raw = {"results": [
            {"title": "Datanla falls", "url": "https://live.staticflickr.com/1/a.jpg", "tags": [{"name": "dalat"}],
             "license": "by", "creator": "A", "foreign_landing_url": "https://flickr.com/a", "source": "flickr"},
            {"title": "Random beach", "url": "https://live.staticflickr.com/1/b.jpg", "tags": [], "license": "by"},
            {"title": "Datanla", "url": "https://images.mapillary.com/x.jpg", "tags": [{"name": "vietnam"}]},
        ]}
        c = OpenverseClient.to_candidates(raw, "datanla", DATANLA)
        self.assertEqual([x["url"] for x in c], ["https://live.staticflickr.com/1/a.jpg"])
        self.assertEqual(c[0]["license"], "cc-by")

    def test_openverse_client_auth_and_search(self):
        calls = []

        def fake_http(url, headers=None, data=None, **kw):
            calls.append(url)
            if "auth_tokens" in url:
                return {"access_token": "T", "expires_in": 3600}
            self.assertEqual(headers["Authorization"], "Bearer T")
            return {"results": []}

        cli = OpenverseClient("id", "secret", "ua", http=fake_http, min_interval_s=0)
        cli.search("datanla")
        cli.search("pongour")
        self.assertEqual(sum("auth_tokens" in u for u in calls), 1)

    def test_wikimedia_geo_skips_photo_named_after_another_poi(self):
        def page(title):
            return {"title": f"File:{title}", "imageinfo": [{"mime": "image/jpeg", "thumburl": f"https://upload.wikimedia.org/{title}",
                                                              "width": 800, "height": 600, "extmetadata": {}}]}
        raw = {"query": {"pages": {"1": page("Domaine de Marie church Da Lat.jpg"), "2": page("Datanla falls, Da Lat.jpg"),
                                   "3": page("Street in Dalat.jpg")}}}
        c = WikimediaClient.to_candidates(raw, "geo", DATANLA, "geo", other_pois=[DATANLA, DOMAINE])
        titles = {x["title"]: x["match"] for x in c}
        self.assertNotIn("Domaine de Marie church Da Lat.jpg", titles)
        self.assertEqual(titles["Datanla falls, Da Lat.jpg"], "text")
        self.assertEqual(titles["Street in Dalat.jpg"], "geo")

    def test_serpapi_candidates_keep_relevant_originals(self):
        raw = {"images_results": [
            {"title": "Thác Datanla Đà Lạt - review", "original": "https://x.vn/1.jpg", "source": "x.vn", "link": "https://x.vn/p"},
            {"title": "Hồ Tuyền Lâm", "original": "https://y.vn/2.jpg", "source": "y.vn"},
        ]}
        c = SerpApiClient.to_candidates(raw, "q", DATANLA)
        self.assertEqual([x["url"] for x in c], ["https://x.vn/1.jpg"])
        self.assertEqual(c[0]["license"], "unknown_copyright_research_only")


class TestManifestAndBudget(unittest.TestCase):
    def test_add_candidates_dedups_urls(self):
        m = {}
        c = [{"source": "openverse", "url": "u1"}, {"source": "openverse", "url": "u1"}, {"source": "wikimedia", "url": "u2"}]
        self.assertEqual(add_candidates(m, DATANLA, c), 2)
        self.assertEqual(add_candidates(m, DATANLA, c), 0)

    def test_serpapi_plan_core_first_and_budget(self):
        cand = dict(COLLINE, poi_id="p_cand", venue_slug="cand", name="Thác Cam Ly", tier="candidate")
        m = {f"k{i}": {"poi_id": "p_datanla", "status": "kept"} for i in range(20)}
        plan = plan_serpapi([DATANLA, cand, COLLINE], m, budget=1)
        self.assertEqual([p["poi_id"] for p, _ in plan], ["p_colline"])  # Datanla already at target

    def test_serpapi_budget_zero_only_replays_cache(self):
        d = tempfile.mkdtemp(dir=os.environ.get("TMP") or None)
        cache = JsonCache(os.path.join(d, "queries", "serpapi.json"))
        cache.put(serpapi_query_for(DATANLA), {"images_results": [
            {"title": "Thác Datanla Đà Lạt", "original": "https://x.vn/1.jpg", "source": "x.vn"}]})
        m = {}
        # no API key in env: any paid call would raise SystemExit
        st = search_serpapi([DATANLA, COLLINE], m, env={}, budget=0, dry_run=False, cache_dir=d)
        self.assertEqual(st["paid_calls"], 0)
        self.assertEqual(st["replay_cached"], 1)
        self.assertEqual(len(m), 1)

    def test_json_cache_roundtrip(self):
        d = tempfile.mkdtemp(dir=os.environ.get("TMP") or None)
        c = JsonCache(os.path.join(d, "q", "s.json"))
        c.put("a", {"x": 1})
        self.assertEqual(JsonCache(os.path.join(d, "q", "s.json")).get("a"), {"x": 1})


class TestImagesAndCleaning(unittest.TestCase):
    def test_normalize_resizes_and_rejects_small(self):
        jpg, im, why = normalize_image_bytes(_jpeg(1600, 1200))
        self.assertEqual(why, "")
        self.assertEqual(max(im.size), 640)
        self.assertEqual(normalize_image_bytes(_jpeg(150, 120))[2], "too_small")
        self.assertEqual(normalize_image_bytes(b"not an image")[2], "decode_failed")

    def test_dedup_prefers_better_source(self):
        im = Image.open(io.BytesIO(_jpeg(seed=3)))
        dh = compute_dhash(im)
        rows = [{"cand_id": "b", "source": "serpapi", "sha256": "s2", "dhash": dh},
                {"cand_id": "a", "source": "wikimedia", "sha256": "s1", "dhash": dh},
                {"cand_id": "c", "source": "openverse", "sha256": "s1", "dhash": "0" * 16}]
        kept, dropped = dedup_rows(rows)
        self.assertEqual([r["cand_id"] for r in kept], ["a"])
        self.assertEqual(sorted(why for _, why in dropped), ["dup_dhash", "dup_sha256"])

    def test_outlier_mask_flags_the_odd_photo(self):
        rng = np.random.default_rng(0)
        base = rng.normal(size=32)
        embs = [base + 0.2 * rng.normal(size=32) for _ in range(6)] + [rng.normal(size=32)]
        embs = np.stack([e / np.linalg.norm(e) for e in embs])
        self.assertEqual(outlier_mask(embs), [True] * 6 + [False])


class TestSplitsAndReport(unittest.TestCase):
    def _manifest(self):
        m = {}
        for i in range(12):
            src = "serpapi" if i == 0 else "openverse"
            m[f"c{i}"] = {"cand_id": f"c{i}", "poi_id": "p_datanla", "venue_slug": "thac_datanla", "source": src,
                          "creator": f"user{i % 6}" if i else "site0", "status": "kept", "split": "",
                          "clip_poi_sim": 0.8, "license": "cc-by"}
        m["x"] = {"cand_id": "x", "poi_id": "p_colline", "venue_slug": "colline", "source": "openverse",
                  "creator": "z", "status": "rejected", "reject_reason": "offtopic_clip", "license": ""}
        return m

    def test_splits_hold_out_web_photo_and_whole_creators(self):
        m = self._manifest()
        s = assign_splits(m)
        self.assertEqual(m["c0"]["split"], "t1_candidate")
        self.assertEqual(s["t1_candidate"], 1)
        val_creators = {r["creator"] for r in m.values() if r.get("split") == "val"}
        gal_creators = {r["creator"] for r in m.values() if r.get("split") == "gallery"}
        self.assertFalse(val_creators & gal_creators)
        self.assertEqual(s["gallery"] + s["val"] + s["t1_candidate"], 12)

    def test_support_status_rule(self):
        self.assertEqual(support_status({"kept": 9, "fame_tier": "long_tail"})[0], "unsupported_few_photos")
        self.assertEqual(support_status({"kept": 10, "fame_tier": "long_tail"})[0], "supported_needs_photos")
        self.assertEqual(support_status({"kept": 3, "fame_tier": "famous"})[0], "supported_needs_photos")
        self.assertEqual(support_status({"kept": 15, "fame_tier": "long_tail"})[0], "supported")

    def test_coverage_report_counts(self):
        m = self._manifest()
        assign_splits(m)
        rep = coverage_report(m, [DATANLA, COLLINE], target=10)
        self.assertEqual(rep["pois_at_target"], 1)
        self.assertEqual(rep["reject_reasons"], {"offtopic_clip": 1})
        self.assertEqual(rep["per_poi"][0]["poi_id"], "p_colline")


if __name__ == "__main__":
    unittest.main()
