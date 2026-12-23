# ==============================================================================
# UNIT TESTS: CatalogIndexBundle & Integrity Guards (P4-05)
# ==============================================================================

import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.retrieval.catalog_index import CatalogIndexBundle, IndexIntegrityError, sha256_file


def _make_mini_bundle(tmp_dir: str, n: int = 3, d_text: int = 4, d_geo: int = 2) -> str:
    cat_dir = os.path.join(tmp_dir, "mini_v2")
    os.makedirs(cat_dir, exist_ok=True)
    records = [
        {"poi_id": f"id_{i}", "name": f"Place {i}", "category": "cafe", "lat": 10.7 + i * 0.01, "lon": 106.6}
        for i in range(n)
    ]
    poi_ids = [r["poi_id"] for r in records]
    with open(os.path.join(cat_dir, "catalog.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(cat_dir, "poi_ids.json"), "w", encoding="utf-8") as f:
        json.dump(poi_ids, f)

    rng = np.random.default_rng(7)
    t_arr = rng.normal(size=(n, d_text)).astype(np.float32)
    t_arr /= np.linalg.norm(t_arr, axis=1, keepdims=True)
    g_arr = rng.normal(size=(n, d_geo)).astype(np.float32)
    g_arr /= np.linalg.norm(g_arr, axis=1, keepdims=True)
    np.save(os.path.join(cat_dir, "text_embeddings.npy"), t_arr, allow_pickle=False)
    np.save(os.path.join(cat_dir, "geo_embeddings.npy"), g_arr, allow_pickle=False)

    manifest = {
        "catalog_version": "mini_v2",
        "num_rows": n,
        "text_dim": d_text,
        "geo_dim": d_geo,
        "artifacts": {
            "catalog.jsonl": sha256_file(os.path.join(cat_dir, "catalog.jsonl")),
            "poi_ids.json": sha256_file(os.path.join(cat_dir, "poi_ids.json")),
            "text_embeddings.npy": sha256_file(os.path.join(cat_dir, "text_embeddings.npy")),
            "geo_embeddings.npy": sha256_file(os.path.join(cat_dir, "geo_embeddings.npy")),
        },
    }
    with open(os.path.join(cat_dir, "index_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    return cat_dir


class TestCatalogIndex(unittest.TestCase):
    def test_valid_mini_bundle_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            cat_dir = _make_mini_bundle(tmp)
            bundle = CatalogIndexBundle(cat_dir, device="cpu", verify_checksums=True)
            self.assertEqual(bundle.catalog_count, 3)
            self.assertEqual(tuple(bundle.text_matrix.shape), (3, 4))
            self.assertEqual(tuple(bundle.geo_matrix.shape), (3, 2))

    def test_rejects_reordered_poi_ids_even_without_checksum_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            cat_dir = _make_mini_bundle(tmp)
            with open(os.path.join(cat_dir, "poi_ids.json"), "w", encoding="utf-8") as f:
                json.dump(["id_2", "id_1", "id_0"], f)
            with self.assertRaises(IndexIntegrityError):
                CatalogIndexBundle(cat_dir, verify_checksums=False)

    def test_rejects_checksum_mismatch_and_nan_vector(self):
        with tempfile.TemporaryDirectory() as tmp:
            cat_dir = _make_mini_bundle(tmp)
            arr = np.load(os.path.join(cat_dir, "text_embeddings.npy"), allow_pickle=False)
            arr[0, 0] = np.nan
            np.save(os.path.join(cat_dir, "text_embeddings.npy"), arr, allow_pickle=False)
            with self.assertRaises(IndexIntegrityError):
                CatalogIndexBundle(cat_dir, verify_checksums=True)
            with self.assertRaises(IndexIntegrityError):
                CatalogIndexBundle(cat_dir, verify_checksums=False)

    def test_real_catalog_v2_bundle_if_built(self):
        cat_dir = os.path.join(root_dir, "data", "poi_v2", "v2_8a77f63ed007")
        if not os.path.exists(os.path.join(cat_dir, "index_manifest.json")):
            self.skipTest("Full Catalog V2 indices not built yet.")
        bundle = CatalogIndexBundle(cat_dir, device="cpu", verify_checksums=True)
        self.assertEqual(bundle.catalog_count, 26353)
        self.assertEqual(tuple(bundle.text_matrix.shape), (26353, 768))
        self.assertEqual(tuple(bundle.geo_matrix.shape), (26353, 512))


if __name__ == "__main__":
    unittest.main()
