# ==============================================================================
# TEST SUITE: VivuPlan Production API (FastAPI) — contract, anti-leak, memory guard
#   - valid upload, corrupt image (400), oversize (413), bad params (422)
#   - OOD image -> status_code NOT_FOUND
#   - category_filter cafe / lodging forwarded and honoured
#   - recursive 0 FORBIDDEN_INTERNAL_KEYS in every JSON body
#   - EXIF / GPS metadata never reaches the engine
#   - /places/select payload == build_selected_place_payload() contract
#   - LRU region eviction (VIVUPLAN_MAX_LOADED_REGIONS), busy queue -> 503,
#     inference serialized by ONE lock, optional X-API-Key
# Uses injected fake engines: NO model weights are loaded.
# ==============================================================================

import io
import os
import sys
import threading
import time
import unittest
from typing import Any, Dict, List, Optional

from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import create_app, find_forbidden_keys  # noqa: E402
from src.api.region_manager import ApiError, RegionPackManager  # noqa: E402
from src.api.settings import ApiSettings  # noqa: E402
from src.retrieval.public_response import FORBIDDEN_INTERNAL_KEYS  # noqa: E402

PREFIX = "/api/v1"

_LD_CANDS: List[Dict[str, Any]] = [
    {"poi_id": "curated_tui_mo_to", "name": "Tiệm Cà Phê Túi Mơ To", "category": "cafe", "category_label": "Quán cà phê",
     "lat": 11.946518, "lon": 108.488504, "district": "TP. Đà Lạt", "province": "Tỉnh Lâm Đồng",
     "address": "Hẻm 31 Sào Nam, TP. Đà Lạt, Tỉnh Lâm Đồng"},
    {"poi_id": "curated_hoa_do_homestay", "name": "Hoa Đỏ Homestay", "category": "homestay", "category_label": "Homestay",
     "lat": 11.942796, "lon": 108.428553, "district": "TP. Đà Lạt", "province": "Tỉnh Lâm Đồng",
     "address": "100A Hoàng Diệu, TP. Đà Lạt, Tỉnh Lâm Đồng"},
    {"poi_id": "lamdong_osm_9f10239acca268e2", "name": "Quảng trường Lâm Viên", "category": "public_space",
     "category_label": "Địa điểm tham quan", "lat": 11.938841, "lon": 108.445013, "district": "TP. Đà Lạt",
     "province": "Tỉnh Lâm Đồng", "address": "Quảng trường Lâm Viên, Phường 10, TP. Đà Lạt, Tỉnh Lâm Đồng"},
    {"poi_id": "curated_dalat_palace", "name": "Dalat Palace Heritage Hotel", "category": "hotel_or_resort",
     "category_label": "Khách sạn / Resort", "lat": 11.937524, "lon": 108.44041, "district": "TP. Đà Lạt",
     "province": "Tỉnh Lâm Đồng", "address": "02 Trần Phú, TP. Đà Lạt, Tỉnh Lâm Đồng"},
    {"poi_id": "curated_lung_chung", "name": "Lưng Chừng Coffee", "category": "cafe", "category_label": "Quán cà phê",
     "lat": 11.925539, "lon": 108.446845, "district": "TP. Đà Lạt", "province": "Tỉnh Lâm Đồng",
     "address": "Hẻm 31/8 Đường 3 Tháng 4, TP. Đà Lạt, Tỉnh Lâm Đồng"},
]
_LODGING = {"hotel_or_resort", "homestay"}


def _leaky(c: Dict[str, Any]) -> Dict[str, Any]:
    """Internal candidate as the engine returns it: full of private diagnostics."""
    return dict(c, combined_score=0.91, reason_codes=["VA_STRONG"], visual_anchor_sim=0.88,
                text_sim=0.31, ocr_match_score=0.7, hypothesis_id="H1", source_dataset="osm")


class FakeRouter:
    def __init__(self, recorder: Dict[str, Any], delay_s: float = 0.0):
        self.recorder = recorder
        self.delay_s = delay_s

    def predict_pil(self, image, region_id="auto", top_k=5, skip_ood_guard=False, category_filter=None, **_kw):
        with self.recorder["lock"]:
            self.recorder["active"] += 1
            self.recorder["max_active"] = max(self.recorder["max_active"], self.recorder["active"])
        try:
            self.recorder["calls"].append({"region_id": region_id, "category_filter": category_filter, "top_k": top_k,
                                           "exif_len": len(image.getexif()), "info_keys": sorted(image.info.keys()),
                                           "size": image.size})
            if self.delay_s:
                time.sleep(self.delay_s)
            # Fake OOD: a fully black image is "not a place"
            if image.convert("L").getextrema()[1] < 8:
                return {"status": "UNKNOWN", "candidates": [], "scope": "lamdong_v3",
                        "ood_signals": {"clip_neg": 0.31}, "reason_codes": ["OOD_CLIP_NEGATIVE"]}
            cands = list(_LD_CANDS)
            if category_filter == "cafe":
                cands = [c for c in cands if c["category"] == "cafe"]
            elif category_filter == "lodging":
                cands = [c for c in cands if c["category"] in _LODGING]
            elif category_filter == "landmark":
                cands = [c for c in cands if c["category"] not in _LODGING and c["category"] != "cafe"]
            return {
                "status": "SUGGESTIONS_ONLY",
                "scope": "lamdong_v3",
                "province": "Tỉnh Lâm Đồng",
                "uncertainty": {"expected_error_meters": 450},
                "prediction": {"lat": 11.94, "lon": 108.44, "decision_source": "VISUAL_ANCHOR_RESCUE"},
                "arbiter_decision": {"winner": "VA"},
                "vpr_evidence": {"top1_sim": 0.42},
                "routing": {"selected_region": "lamdong", "routing_reason": "VA_STRONG"},
                "candidates": [_leaky(c) for c in cands[:top_k]],
                "warnings": ["internal"],
            }
        finally:
            with self.recorder["lock"]:
                self.recorder["active"] -= 1


def make_manager(settings: ApiSettings, recorder: Dict[str, Any], ready=("hcmc", "lamdong"), delay_s: float = 0.0,
                 fail_region: Optional[str] = None) -> RegionPackManager:
    def engine_factory(region_id, _settings, _svc, _ocr, _mega):
        if region_id == fail_region:
            raise RuntimeError("checksum mismatch")
        recorder["loads"].append(region_id)
        return {"engine_for": region_id}

    return RegionPackManager(
        settings,
        service_factory=lambda s: {"backbone": True},
        engine_factory=engine_factory,
        router_factory=lambda svc, engines, ocr, mega, en: FakeRouter(recorder, delay_s),
        ocr_factory=lambda s: None,
        megaloc_factory=lambda s, svc: object(),
        region_catalog=lambda s: [{"region_id": r, "ready": r in ready} for r in ("hcmc", "lamdong")],
        memory_probe=lambda: {"rss_mb": 1234.5, "peak_rss_mb": 2345.6},
    )


def _new_recorder() -> Dict[str, Any]:
    return {"calls": [], "loads": [], "lock": threading.Lock(), "active": 0, "max_active": 0}


def _jpeg_bytes(color=(120, 160, 200), size=(64, 48), with_gps_exif=False) -> bytes:
    img = Image.new("RGB", size, color)
    for x in range(0, size[0], 4):
        img.putpixel((x, size[1] // 2), (250, 250, 250))
    buf = io.BytesIO()
    if with_gps_exif:
        exif = Image.Exif()
        exif[0x010F] = "PhoneMaker"          # Make
        exif[0x8825] = {1: "N", 2: (11.0, 56.0, 20.0), 3: "E", 4: (108.0, 26.0, 40.0)}  # GPSInfo
        img.save(buf, format="JPEG", exif=exif)
    else:
        img.save(buf, format="JPEG")
    return buf.getvalue()


class ProductionApiTestBase(unittest.TestCase):
    settings_kwargs: Dict[str, Any] = {}

    def setUp(self):
        self.settings = ApiSettings(**dict({"max_loaded_regions": 2, "max_upload_bytes": 200_000}, **self.settings_kwargs))
        self.rec = _new_recorder()
        self.manager = make_manager(self.settings, self.rec)
        self.client = TestClient(create_app(self.settings, self.manager))

    def recognize(self, data: Optional[bytes] = None, headers=None, **form):
        files = {"file": ("photo.jpg", data if data is not None else _jpeg_bytes(), "image/jpeg")}
        return self.client.post(f"{PREFIX}/places/recognize", files=files,
                                data={k: str(v) for k, v in form.items()}, headers=headers or {})

    def assertNoForbidden(self, body: Any):
        hits = find_forbidden_keys(body)
        self.assertEqual(hits, [], f"forbidden internal keys leaked: {hits}")


class TestRecognizeEndpoint(ProductionApiTestBase):
    def test_valid_upload_returns_sanitized_top5(self):
        r = self.recognize(region_id="lamdong")
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(set(body), {"request_id", "status_code", "status_message", "estimated_radius_text", "candidates"})
        self.assertEqual(body["status_code"], "SUGGESTIONS")
        self.assertEqual(len(body["candidates"]), 5)
        self.assertEqual([c["rank"] for c in body["candidates"]], [1, 2, 3, 4, 5])
        first = body["candidates"][0]
        self.assertEqual(set(first), {"rank", "poi_id", "name", "category_label", "address", "district",
                                      "province", "lat", "lon", "map_url"})
        self.assertEqual(first["name"], "Tiệm Cà Phê Túi Mơ To")
        self.assertIn("Lâm Đồng", first["address"])
        self.assertNoForbidden(body)
        self.assertEqual(self.rec["calls"][-1]["region_id"], "lamdong")

    def test_recursive_zero_forbidden_keys_on_raw_text(self):
        r = self.recognize(region_id="lamdong")
        raw_text = r.text
        for k in FORBIDDEN_INTERNAL_KEYS:
            self.assertNotIn(f'"{k}"', raw_text)
        for internal in ("routing", "prediction", "uncertainty", "decision_source", "VISUAL_ANCHOR_RESCUE"):
            self.assertNotIn(internal, raw_text)

    def test_top_k_and_query_params(self):
        r = self.client.post(f"{PREFIX}/places/recognize?region_id=lamdong&top_k=2",
                             files={"file": ("a.jpg", _jpeg_bytes(), "image/jpeg")})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(r.json()["candidates"]), 2)
        self.assertEqual(self.rec["calls"][-1]["top_k"], 2)

    def test_default_region_is_auto(self):
        self.assertEqual(self.recognize().status_code, 200)
        self.assertEqual(self.rec["calls"][-1]["region_id"], "auto")
        self.assertEqual(sorted(self.rec["loads"]), ["hcmc", "lamdong"])

    def test_category_filters_cafe_and_lodging(self):
        cafe = self.recognize(region_id="lamdong", category_filter="cafe").json()
        self.assertEqual(self.rec["calls"][-1]["category_filter"], "cafe")
        self.assertEqual({c["category_label"] for c in cafe["candidates"]}, {"Quán cà phê"})
        self.assertNoForbidden(cafe)

        lodging = self.recognize(region_id="lamdong", category_filter="lodging").json()
        self.assertEqual(self.rec["calls"][-1]["category_filter"], "lodging")
        self.assertEqual({c["poi_id"] for c in lodging["candidates"]}, {"curated_hoa_do_homestay", "curated_dalat_palace"})

        self.recognize(region_id="lamdong", category_filter="all")
        self.assertIsNone(self.rec["calls"][-1]["category_filter"])

    def test_ood_image_returns_not_found(self):
        buf = io.BytesIO()
        Image.new("RGB", (64, 48), (0, 0, 0)).save(buf, format="JPEG")
        r = self.recognize(data=buf.getvalue(), region_id="lamdong")
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["status_code"], "NOT_FOUND")
        self.assertEqual(body["candidates"], [])
        self.assertIsNone(body["estimated_radius_text"])
        self.assertNoForbidden(body)

    def test_corrupt_and_empty_images_return_400(self):
        r = self.recognize(data=b"\xff\xd8\xff\xe0 definitely not a jpeg", region_id="lamdong")
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(set(r.json()), {"error"})
        self.assertNotIn("Traceback", r.text)
        self.assertEqual(self.recognize(data=b"", region_id="lamdong").status_code, 400)
        self.assertEqual(self.rec["calls"], [])  # engine never touched

    def test_oversized_upload_returns_413(self):
        big = Image.effect_noise((700, 700), 90).convert("RGB")
        buf = io.BytesIO()
        big.save(buf, format="PNG")
        self.assertGreater(len(buf.getvalue()), self.settings.max_upload_bytes)
        r = self.recognize(data=buf.getvalue(), region_id="lamdong")
        self.assertEqual(r.status_code, 413, r.text)
        self.assertEqual(r.json()["error"]["code"], "IMAGE_TOO_LARGE")

    def test_invalid_params_return_422(self):
        self.assertEqual(self.recognize(region_id="hanoi").json()["error"]["code"], "INVALID_REGION_ID")
        self.assertEqual(self.recognize(category_filter="bar").json()["error"]["code"], "INVALID_CATEGORY_FILTER")
        self.assertEqual(self.recognize(top_k=9).status_code, 422)
        self.assertEqual(self.recognize(top_k="abc").status_code, 422)

    def test_exif_gps_metadata_is_stripped_before_inference(self):
        raw = _jpeg_bytes(with_gps_exif=True)
        self.assertGreater(len(Image.open(io.BytesIO(raw)).getexif()), 0)  # the upload really carries EXIF/GPS
        self.assertEqual(self.recognize(data=raw, region_id="lamdong").status_code, 200)
        call = self.rec["calls"][-1]
        self.assertEqual(call["exif_len"], 0)
        self.assertNotIn("exif", call["info_keys"])


class TestSelectEndpoint(ProductionApiTestBase):
    def test_select_by_rank_and_poi_id_matches_payload_contract(self):
        rec = self.recognize(region_id="lamdong").json()
        rid = rec["request_id"]
        r = self.client.post(f"{PREFIX}/places/select", json={"request_id": rid, "rank": 2})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(set(body), {"request_id", "selection_source", "selected_rank", "poi_id", "name",
                                     "category_label", "address", "district", "province", "lat", "lon", "map_url"})
        self.assertEqual(body["request_id"], rid)
        self.assertEqual(body["selection_source"], "user_top5_pick")
        self.assertEqual(body["selected_rank"], 2)
        self.assertEqual(body["poi_id"], rec["candidates"][1]["poi_id"])
        self.assertEqual(body["lat"], rec["candidates"][1]["lat"])
        self.assertNoForbidden(body)

        r2 = self.client.post(f"{PREFIX}/places/select", json={"request_id": rid, "poi_id": "curated_lung_chung"})
        self.assertEqual(r2.status_code, 200, r2.text)
        self.assertEqual(r2.json()["selected_rank"], 5)

    def test_select_rejects_unknown_request_and_injected_places(self):
        r = self.client.post(f"{PREFIX}/places/select", json={"request_id": "deadbeef-0000-0000", "rank": 1})
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["error"]["code"], "SELECTION_EXPIRED")

        rid = self.recognize(region_id="lamdong", top_k=2).json()["request_id"]
        r = self.client.post(f"{PREFIX}/places/select", json={"request_id": rid, "rank": 4})
        self.assertEqual(r.status_code, 404)  # rank 4 was never returned to this client
        r = self.client.post(f"{PREFIX}/places/select", json={"request_id": rid, "poi_id": "fake_injected_poi"})
        self.assertEqual(r.json()["error"]["code"], "CANDIDATE_NOT_FOUND")
        r = self.client.post(f"{PREFIX}/places/select", json={"request_id": rid})
        self.assertEqual(r.json()["error"]["code"], "MISSING_SELECTION")
        self.assertEqual(self.client.post(f"{PREFIX}/places/select", json={"request_id": rid, "rank": 7}).status_code, 422)

    def test_selection_ttl_expiry(self):
        clock = {"t": 1000.0}
        self.manager.selections._clock = lambda: clock["t"]
        rid = self.recognize(region_id="lamdong").json()["request_id"]
        clock["t"] += self.settings.selection_ttl_s + 1
        r = self.client.post(f"{PREFIX}/places/select", json={"request_id": rid, "rank": 1})
        self.assertEqual(r.status_code, 404)


class TestHealthAndMemoryGuard(ProductionApiTestBase):
    def test_health_reports_regions_rss_and_checksums(self):
        h = self.client.get(f"{PREFIX}/health").json()
        self.assertEqual(h["status"], "ok")
        self.assertTrue(h["ready"])
        self.assertEqual(set(h["regions"]), {"hcmc", "lamdong", "national"})
        self.assertEqual(h["rss_mb"], 1234.5)
        self.assertEqual(h["regions"]["lamdong"]["checksum_status"], "NOT_LOADED_YET")
        self.recognize(region_id="lamdong")
        h2 = self.client.get(f"{PREFIX}/health").json()
        self.assertTrue(h2["regions"]["lamdong"]["loaded"])
        self.assertEqual(h2["regions"]["lamdong"]["checksum_status"], "VERIFIED")
        self.assertEqual(h2["regions"]["national"]["checksum_status"], "VERIFIED")
        self.assertNoForbidden(h2)

    def test_region_load_failure_is_503_and_degraded(self):
        mgr = make_manager(self.settings, _new_recorder(), fail_region="lamdong")
        client = TestClient(create_app(self.settings, mgr))
        r = client.post(f"{PREFIX}/places/recognize", files={"file": ("a.jpg", _jpeg_bytes(), "image/jpeg")},
                        data={"region_id": "lamdong"})
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.json()["error"]["code"], "REGION_LOAD_FAILED")
        self.assertNotIn("checksum mismatch", r.text)  # internal cause never leaks
        h = client.get(f"{PREFIX}/health").json()
        self.assertEqual(h["status"], "degraded")
        self.assertTrue(h["regions"]["lamdong"]["checksum_status"].startswith("FAILED"))

    def test_region_not_ready_is_503(self):
        mgr = make_manager(self.settings, _new_recorder(), ready=("hcmc",))
        client = TestClient(create_app(self.settings, mgr))
        r = client.post(f"{PREFIX}/places/recognize", files={"file": ("a.jpg", _jpeg_bytes(), "image/jpeg")},
                        data={"region_id": "lamdong"})
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.json()["error"]["code"], "REGION_NOT_READY")


class TestSingleRegionLRU(ProductionApiTestBase):
    settings_kwargs = {"max_loaded_regions": 1}

    def test_lru_keeps_only_one_region_pack_in_ram(self):
        self.recognize(region_id="hcmc")
        self.assertEqual(self.manager.loaded_regions(), ["hcmc"])
        self.recognize(region_id="lamdong")
        self.assertEqual(self.manager.loaded_regions(), ["lamdong"])
        h = self.client.get(f"{PREFIX}/health").json()
        self.assertEqual(h["regions"]["hcmc"]["checksum_status"], "UNLOADED_LRU")
        self.assertEqual(self.rec["loads"], ["hcmc", "lamdong"])
        self.recognize(region_id="lamdong")  # cache hit, no reload
        self.assertEqual(self.rec["loads"], ["hcmc", "lamdong"])

    def test_auto_routing_refused_when_it_would_exceed_the_cap(self):
        r = self.recognize(region_id="auto")
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "AUTO_ROUTING_UNAVAILABLE")
        self.assertEqual(self.manager.loaded_regions(), [])

    def test_national_never_loads_a_region_pack(self):
        self.assertEqual(self.recognize(region_id="national").status_code, 200)
        self.assertEqual(self.manager.loaded_regions(), [])


class TestConcurrencyGuard(unittest.TestCase):
    def test_inference_is_serialized_and_overflow_gets_503(self):
        settings = ApiSettings(max_loaded_regions=2, max_queue=2)
        rec = _new_recorder()
        mgr = make_manager(settings, rec, delay_s=0.15)
        client = TestClient(create_app(settings, mgr))
        codes: List[int] = []
        codes_lock = threading.Lock()

        def worker():
            r = client.post(f"{PREFIX}/places/recognize", files={"file": ("a.jpg", _jpeg_bytes(), "image/jpeg")},
                            data={"region_id": "lamdong"})
            with codes_lock:
                codes.append(r.status_code)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual(rec["max_active"], 1, "heavy inference must never run concurrently")
        self.assertIn(200, codes)
        self.assertIn(503, codes)
        self.assertEqual(sorted(set(codes)), [200, 503])

    def test_manager_raises_busy_directly(self):
        settings = ApiSettings(max_queue=1)
        mgr = make_manager(settings, _new_recorder())
        mgr._waiting = 1
        with self.assertRaises(ApiError) as ctx:
            mgr.recognize(Image.new("RGB", (8, 8)), region_id="lamdong", category_filter=None)
        self.assertEqual(ctx.exception.status, 503)


class TestApiKeyAndOpenApi(unittest.TestCase):
    def test_api_key_required_when_configured(self):
        settings = ApiSettings(api_key="s3cret-key")
        client = TestClient(create_app(settings, make_manager(settings, _new_recorder())))
        files = {"file": ("a.jpg", _jpeg_bytes(), "image/jpeg")}
        r = client.post(f"{PREFIX}/places/recognize", files=files, data={"region_id": "lamdong"})
        self.assertEqual(r.status_code, 401)
        r = client.post(f"{PREFIX}/places/recognize", files={"file": ("a.jpg", _jpeg_bytes(), "image/jpeg")},
                        data={"region_id": "lamdong"}, headers={"X-API-Key": "s3cret-key"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(client.get(f"{PREFIX}/health").status_code, 200)  # health stays open for probes

    def test_openapi_contract_exposes_only_public_fields(self):
        settings = ApiSettings()
        client = TestClient(create_app(settings, make_manager(settings, _new_recorder())))
        spec = client.get("/openapi.json").json()
        self.assertIn(f"{PREFIX}/places/recognize", spec["paths"])
        self.assertIn(f"{PREFIX}/places/select", spec["paths"])
        self.assertIn(f"{PREFIX}/health", spec["paths"])
        props = spec["components"]["schemas"]["PublicCandidate"]["properties"]
        # confidence_pct: optional V5 (Lâm Đồng) field, additive to the V3 contract
        self.assertEqual(set(props), {"rank", "poi_id", "name", "category_label", "address", "district",
                                      "province", "lat", "lon", "map_url", "confidence_pct"})
        root = spec["components"]["schemas"]["RecognizeResponse"]["properties"]
        # area_hint: optional V5 field (25/12/2026), only when a sign in the photo names a known area
        self.assertEqual(set(root), {"request_id", "status_code", "status_message", "estimated_radius_text",
                                     "confidence_level", "confidence_label", "area_hint", "candidates"})
        self.assertEqual(find_forbidden_keys(spec["components"]["schemas"]), [])


if __name__ == "__main__":
    unittest.main()
