# ==============================================================================
# UNIT TESTS: Wikimedia Evaluation Image Collector & Manifest Builder (P5 Task 5)
# ==============================================================================

import csv
import io
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from tools.build_p5_eval_manifests import build_group_stratified_splits
from tools.collect_wikimedia_eval_images import (
    collect_images,
    is_candidate_metadata_valid,
    is_license_allowed,
)
from src.evaluation.poi_v2_benchmark import audit_manifests


def _jpeg_bytes(seed: int, size=(400, 300), with_exif: bool = False) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    if with_exif:
        exif = Image.Exif()
        exif[0x010E] = "Secret Hanoi EXIF Hint"
        img.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class TestCollectEvalImages(unittest.TestCase):
    def test_license_whitelist_rejects_nonfree_and_unknown(self):
        wl = {"CC0", "Public domain", "CC BY 4.0", "CC BY-SA 4.0"}
        self.assertEqual(is_license_allowed({"LicenseShortName": {"value": "CC BY 4.0"}}, wl)[0], True)
        self.assertEqual(is_license_allowed({"LicenseShortName": {"value": "CC0"}}, wl)[0], True)
        self.assertEqual(is_license_allowed({"LicenseShortName": {"value": "Fair use"}}, wl)[0], False)
        self.assertEqual(is_license_allowed({"LicenseShortName": {"value": "CC BY 4.0"}, "NonFree": {"value": "true"}}, wl)[0], False)
        self.assertEqual(is_license_allowed({}, wl)[0], False)

    def test_dimension_aspect_ratio_and_title_filter(self):
        self.assertFalse(is_candidate_metadata_valid("File:Small.jpg", {"mime": "image/jpeg", "width": 200, "height": 200}, "in_catalog")[0])
        self.assertFalse(is_candidate_metadata_valid("File:Banner.jpg", {"mime": "image/jpeg", "width": 1200, "height": 250}, "in_catalog")[0])
        self.assertFalse(is_candidate_metadata_valid("File:Hanoi map.png", {"mime": "image/png", "width": 800, "height": 600}, "in_catalog")[0])
        self.assertTrue(is_candidate_metadata_valid("File:Pagoda.jpg", {"mime": "image/jpeg", "width": 800, "height": 600}, "in_catalog")[0])

    def test_exif_stripped_near_dup_rejected_and_anonymous_filenames(self):
        img1 = _jpeg_bytes(seed=10)
        img1_exif = _jpeg_bytes(seed=10, with_exif=True)
        img2 = _jpeg_bytes(seed=99)

        fake_pages = [
            {
                "index": 1,
                "title": "File:Chua_Thien_Mu_1.jpg",
                "imageinfo": [{
                    "mime": "image/jpeg", "width": 400, "height": 300,
                    "url": "https://example.com/1.jpg",
                    "descriptionurl": "https://commons.wikimedia.org/wiki/File:1.jpg",
                    "extmetadata": {"LicenseShortName": {"value": "CC BY 4.0"}, "Artist": {"value": "<b>Alice</b>"}},
                }],
            },
            {
                "index": 2,
                "title": "File:Chua_Thien_Mu_dup.jpg",
                "imageinfo": [{
                    "mime": "image/jpeg", "width": 400, "height": 300,
                    "url": "https://example.com/1_exif.jpg",
                    "descriptionurl": "https://commons.wikimedia.org/wiki/File:1_exif.jpg",
                    "extmetadata": {"LicenseShortName": {"value": "CC BY 4.0"}, "Artist": {"value": "Alice"}},
                }],
            },
            {
                "index": 3,
                "title": "File:Distinct_Scene_2.jpg",
                "imageinfo": [{
                    "mime": "image/jpeg", "width": 400, "height": 300,
                    "url": "https://example.com/2.jpg",
                    "descriptionurl": "https://commons.wikimedia.org/wiki/File:2.jpg",
                    "extmetadata": {"LicenseShortName": {"value": "CC0"}, "Artist": {"value": "Bob"}},
                }],
            },
        ]

        url_map = {
            "https://example.com/1.jpg": img1,
            "https://example.com/1_exif.jpg": img1_exif,
            "https://example.com/2.jpg": img2,
        }

        with tempfile.TemporaryDirectory() as tmp:
            plan_path = os.path.join(tmp, "plan.json")
            out_dir = os.path.join(tmp, "eval_out")
            with open(plan_path, "w", encoding="utf-8") as f:
                json.dump({
                    "license_whitelist": ["CC BY 4.0", "CC0"],
                    "queries": [{
                        "query_id": "Q1", "search_query": "Thien Mu", "group_id": "g1",
                        "catalog_membership": "in_catalog", "known_poi_id": "p1",
                        "recognizable": True, "gt_category": "religious", "gt_region": "Huế",
                        "gt_lat": 16.45, "gt_lon": 107.54, "target_count": 2,
                    }],
                }, f)

            with patch("tools.collect_wikimedia_eval_images.search_wikimedia_candidates", return_value=fake_pages), \
                 patch("tools.collect_wikimedia_eval_images.http_get_bytes", side_effect=lambda u, **kw: url_map[u]):
                res = collect_images(plan_path, out_dir, resume=False)

            self.assertEqual(res["total_images"], 2)
            saved_files = sorted(os.listdir(os.path.join(out_dir, "images")))
            self.assertEqual(saved_files, ["IMG_0001.jpg", "IMG_0002.jpg"])
            with Image.open(os.path.join(out_dir, "images", "IMG_0001.jpg")) as saved_im:
                self.assertEqual(saved_im.info.get("exif"), None)

    def test_group_stratified_split_zero_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "images"), exist_ok=True)
            attr_rows = []
            cat = {}
            for i in range(6):
                uid = f"IMG_{i + 1:04d}"
                rel = f"images/{uid}.jpg"
                with open(os.path.join(tmp, rel), "wb") as f:
                    f.write(_jpeg_bytes(seed=100 + i))
                gid = f"grp_{i // 2}"  # 2 images share same group_id
                pid = f"poi_{i // 2}"
                cat[pid] = {"poi_id": pid, "name": f"POI {i // 2}", "lat": 10.7 + i * 0.01, "lon": 106.6}
                attr_rows.append({
                    "image_uid": uid, "file_rel": rel, "group_id": gid,
                    "preferred_split": "auto", "catalog_membership": "in_catalog",
                    "known_poi_id": pid, "recognizable": "true",
                    "gt_category": "landmark", "gt_region": "TP. Hồ Chí Minh",
                    "gt_lat": "10.7", "gt_lon": "106.6", "license": "CC BY 4.0",
                })

            dev, test = build_group_stratified_splits(attr_rows, cat, test_quotas={"in_catalog": 4}, seed=42)
            self.assertEqual(len(test), 4)
            self.assertEqual(len(dev), 2)
            audit = audit_manifests(dev, test, cat, tmp)
            self.assertTrue(audit["leakage_clean"])


if __name__ == "__main__":
    unittest.main()
