# ==============================================================================
# TEST SUITE: Stage LD-3 — Lam Dong Adaptive Gallery, Colab Notebook & CPU E2E
# ==============================================================================

import ast
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.retrieval.regional_localizer import RegionalLocalizer
from src.retrieval.regional_v3_engine import RegionalV3Engine
from training.train_lamdong_all_in_one import (
    _compute_dhash_pil,
    build_lamdong_adaptive_gallery,
    build_lamdong_visual_anchors,
    extract_lamdong_clip_cache,
    load_lamdong_config,
    run_lamdong_megaloc_v3,
    train_geoclip_lamdong,
)


class _DummyMegaLocEncoder:
    def __init__(self, feat_dim: int = 8448):
        self.feat_dim = feat_dim
        self.device = "cpu"

    def preprocess_batch(self, images):
        vecs = []
        for idx, im in enumerate(images):
            arr = np.asarray(im.resize((16, 16)), dtype=np.float32).mean(axis=(0, 1))
            rng = np.random.default_rng(abs(int(arr.sum() * 1000)) + idx + 1)
            v = rng.standard_normal(self.feat_dim).astype(np.float32)
            v /= max(1e-8, float(np.linalg.norm(v)))
            vecs.append(v)
        return torch.from_numpy(np.vstack(vecs))

    def encode_tensor(self, pix: torch.Tensor) -> torch.Tensor:
        return pix


class _DummySharedService:
    def __init__(self):
        self.root_dir = ROOT_DIR
        self.device = "cpu"
        self.offline = True


class _DummyProcessorObj:
    tokenizer = object()


class TestLD3LamDongColabPipeline(unittest.TestCase):
    def test_adaptive_gallery_covers_zones_and_excludes_wilderness(self):
        cfg = load_lamdong_config()
        osm_p = os.path.join(ROOT_DIR, cfg["paths"]["osm_pois_jsonl"])
        cat_p = os.path.join(ROOT_DIR, cfg["paths"]["catalog_subset_jsonl"])
        anc_p = os.path.join(ROOT_DIR, cfg["paths"]["anchor_pois_json"])

        coords = build_lamdong_adaptive_gallery(
            region_cfg=cfg,
            osm_pois_jsonl=osm_p,
            catalog_jsonl=cat_p,
            anchor_pois_json=anc_p,
        )
        self.assertGreaterEqual(len(coords), 20000)
        self.assertLessEqual(len(coords), 35000)
        self.assertEqual(coords.shape[1], 2)

        # Wilderness far corner inside bounds (lat=12.30, lon=107.30) must NOT receive dense urban grid points
        wild = coords[
            (coords[:, 0] >= 12.26)
            & (coords[:, 0] <= 12.34)
            & (coords[:, 1] >= 107.26)
            & (coords[:, 1] <= 107.34)
        ]
        self.assertLess(len(wild), 25)

        # Dalat core & Bao Loc core must both be well covered
        dalat_pts = coords[
            (coords[:, 0] >= 11.80)
            & (coords[:, 0] <= 12.10)
            & (coords[:, 1] >= 108.30)
            & (coords[:, 1] <= 108.62)
        ]
        baoloc_pts = coords[
            (coords[:, 0] >= 11.42)
            & (coords[:, 0] <= 11.68)
            & (coords[:, 1] >= 107.68)
            & (coords[:, 1] <= 107.96)
        ]
        self.assertGreater(len(dalat_pts), 12000)
        self.assertGreater(len(baoloc_pts), 6000)

    def test_colab_notebook_valid_nbformat_and_ast(self):
        nb_path = os.path.join(ROOT_DIR, "training", "lamdong_v3_all_in_one_colab.ipynb")
        self.assertTrue(os.path.exists(nb_path))
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 5)

        full_text = ""
        for idx, cell in enumerate(code_cells):
            lines = [ln for ln in cell.get("source", []) if not ln.lstrip().startswith("!")]
            src = "".join(lines)
            full_text += src + "\n"
            ast.parse(src, filename=f"colab_cell_{idx+1}")

        magic_lines = [ln for cell in code_cells for ln in cell.get("source", []) if ln.lstrip().startswith("!")]
        self.assertFalse(any("torchvision" in ln for ln in magic_lines))
        self.assertIn("lamdong_v3_colab_bundle.zip", full_text)
        self.assertIn("train_lamdong_all_in_one.py", full_text)

    def test_end_to_end_cpu_pipeline_and_engine_load(self):
        cfg = load_lamdong_config()
        with tempfile.TemporaryDirectory() as tmp:
            meta_dir = os.path.join(tmp, "meta")
            m_cache = os.path.join(tmp, "megaloc_cache")
            c_cache = os.path.join(tmp, "clip_cache")
            v3_out = os.path.join(tmp, "lamdong_v3")
            geo_out = os.path.join(tmp, "geoclip_lamdong")
            os.makedirs(meta_dir, exist_ok=True)

            # Build tiny synthetic CSV splits matching LD-2 headers
            def _write_csv(fname: str, n_rows: int, prefix: str):
                p = os.path.join(meta_dir, fname)
                with open(p, "w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(
                        f,
                        fieldnames=[
                            "record_uid", "source", "source_image_id", "sequence_id",
                            "lat", "lon", "image_url",
                        ],
                    )
                    w.writeheader()
                    for i in range(n_rows):
                        w.writerow(
                            {
                                "record_uid": f"{prefix}_{i}",
                                "source": "mapillary_v4",
                                "source_image_id": f"{prefix}_img_{i}",
                                "sequence_id": f"seq_{prefix}_{i % 5}",
                                "lat": f"{11.94 + (i % 10) * 0.001:.6f}",
                                "lon": f"{108.44 + (i // 10) * 0.001:.6f}",
                                "image_url": f"https://example.invalid/{prefix}_{i}.jpg",
                            }
                        )

            _write_csv("lamdong_v3_train_meta.csv", 32, "v3tr")
            _write_csv("lamdong_v3_val_meta.csv", 8, "v3va")
            _write_csv("lamdong_v3_test_meta.csv", 8, "v3te")
            _write_csv("lamdong_train_meta.csv", 24, "gctr")
            _write_csv("lamdong_val_meta.csv", 8, "gcva")
            _write_csv("lamdong_test_meta.csv", 8, "gcte")

            # Fake eval manifest with 1 blocked dHash
            eval_img = Image.new("RGB", (96, 96), color=(120, 45, 200))
            blocked_dh = _compute_dhash_pil(eval_img)
            eval_csv = os.path.join(tmp, "eval_manifest_ld.csv")
            with open(eval_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["eval_id", "dhash"])
                w.writeheader()
                w.writerow({"eval_id": "LD20_001", "dhash": blocked_dh})

            anc_json = os.path.join(meta_dir, "lamdong_anchor_urls.json")
            with open(anc_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "lamdong_osm_a1": {
                            "name": "Quảng trường Lâm Viên",
                            "category": "public_space",
                            "lat": 11.9388,
                            "lon": 108.4450,
                            "urls": ["https://example.invalid/blocked.jpg", "https://example.invalid/clean.jpg"],
                        }
                    },
                    f,
                )

            def _mock_download_megaloc(row, timeout=8):
                seed = sum(ord(c) for c in row["record_uid"])
                im = Image.new("RGB", (64, 64), color=(seed % 200 + 20, (seed * 3) % 200 + 20, 90))
                return (row["record_uid"], row["sequence_id"], float(row["lat"]), float(row["lon"]), im)

            def _mock_clip_rows(rows):
                rng = np.random.default_rng(7)
                feats = rng.standard_normal((len(rows), 768)).astype(np.float32)
                feats /= np.linalg.norm(feats, axis=1, keepdims=True)
                coords = np.asarray([[float(r["lat"]), float(r["lon"])] for r in rows], dtype=np.float32)
                return [r["record_uid"] for r in rows], feats.astype(np.float16), coords

            with patch("training.extract_hcmc_megaloc._download_rgb_image", side_effect=_mock_download_megaloc):
                v3_man = run_lamdong_megaloc_v3(
                    meta_dir=meta_dir,
                    cache_dir=m_cache,
                    out_dir=v3_out,
                    pca_dim=16,
                    whiten=False,
                    batch_size=8,
                    workers=1,
                    cleanup_raw_8448=True,
                    offline=True,
                    custom_megaloc_encoder=_DummyMegaLocEncoder(feat_dim=64),
                )
            self.assertEqual(v3_man["pca_dim"], 16)
            self.assertEqual(v3_man["counts"], {"ref": 32, "val": 8, "test": 8})

            extract_lamdong_clip_cache(
                meta_dir=meta_dir,
                clip_cache_dir=c_cache,
                custom_clip_encode_fn=_mock_clip_rows,
            )

            geo_man = train_geoclip_lamdong(
                clip_cache_dir=c_cache,
                out_dir=geo_out,
                epochs=2,
                batch_size=12,
                base_mlp_path="nonexistent_mlp.pth",
                base_loc_path="nonexistent_loc.pth",
            )
            self.assertEqual(geo_man["train_samples"], 24)
            self.assertGreaterEqual(geo_man["gallery_points"], 20000)

            clean_img = Image.new("RGB", (96, 96), color=(15, 220, 40))
            for x in range(96):
                clean_img.putpixel((x, x // 2), (250, 10, 10))
            url_map = {
                "https://example.invalid/blocked.jpg": eval_img,
                "https://example.invalid/clean.jpg": clean_img,
            }

            def _mock_encode_pils(imgs):
                rng = np.random.default_rng(11)
                arr = rng.standard_normal((len(imgs), 768)).astype(np.float32)
                arr /= np.linalg.norm(arr, axis=1, keepdims=True)
                return arr.astype(np.float16)

            va_meta = build_lamdong_visual_anchors(
                anchor_urls_path=anc_json,
                out_dir=geo_out,
                eval_manifest_csv=eval_csv,
                custom_fetch_pil_fn=lambda u: url_map.get(u),
                custom_clip_encode_pils_fn=_mock_encode_pils,
            )
            self.assertEqual(va_meta["blocked_eval_near_dups"], 1)
            self.assertEqual(va_meta["num_anchors"], 1)
            self.assertEqual(va_meta["total_vectors"], 1)

            # Verify strict artifact loading & SHA-256 verification via RegionalLocalizer + RegionalV3Engine
            with patch("src.retrieval.hcmc_localizer.AutoProcessor.from_pretrained", return_value=_DummyProcessorObj()):
                loc = RegionalLocalizer(
                    shared_service=_DummySharedService(),
                    hcmc_weights_dir=geo_out,
                    load_base_for_compare=False,
                    verify_checksums=True,
                    region_config="lamdong",
                )
                self.assertEqual(loc.region_id, "lamdong")
                self.assertEqual(len(loc.gps_coords), geo_man["gallery_points"])
                self.assertIsNotNone(loc.visual_anchor_vecs)
                self.assertEqual(len(loc.visual_anchor_rows), 1)

                v3_eng = RegionalV3Engine(
                    localizer=loc,
                    v3_weights_dir=v3_out,
                    megaloc_encoder=_DummyMegaLocEncoder(feat_dim=64),
                    enable_ocr=False,
                    verify_checksums=True,
                )
                self.assertEqual(v3_eng.region_id, "lamdong")
                self.assertEqual(v3_eng.ref_feats_fp16.shape, (32, 16))

    def test_updated_colab_bundle_contains_ld3_scripts_and_imports_cleanly(self):
        zip_path = os.path.join(ROOT_DIR, "training", "lamdong_v3_colab_bundle.zip")
        self.assertTrue(os.path.exists(zip_path))
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            for req in (
                "training/train_lamdong_all_in_one.py",
                "training/extract_hcmc_clip_features.py",
                "training/extract_hcmc_megaloc.py",
                "training/train_geoclip_hcmc.py",
                "docs/places365/eval_manifest_lamdong_hard20.csv",
                "configs/regions/lamdong.json",
            ):
                self.assertIn(req, names, f"Missing {req} in Colab bundle")

            with tempfile.TemporaryDirectory() as tmp:
                zf.extractall(tmp)
                env = os.environ.copy()
                env["PYTHONPATH"] = tmp
                res = subprocess.run(
                    [sys.executable, "-c", "import training.train_lamdong_all_in_one as m; print(m.load_lamdong_config()['region_id'])"],
                    cwd=tmp,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertEqual(res.stdout.strip(), "lamdong")


if __name__ == "__main__":
    unittest.main()
