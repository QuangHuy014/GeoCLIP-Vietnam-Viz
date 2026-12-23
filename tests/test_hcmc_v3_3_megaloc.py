# ==============================================================================
# UNIT & INTEGRATION TESTS: Stage V3-3 (MegaLoc Encoder, PCA-512 & E3 Pipeline)
# ==============================================================================

import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.core.megaloc_encoder import (
    MegaLocEncoder,
    fit_pca_whitening,
    load_pca_artifacts,
    preprocess_megaloc_pil,
    project_pca_whitening,
    project_with_artifacts,
    save_pca_artifacts,
)
from training.extract_hcmc_megaloc import evaluate_vpr_retrieval, run_megaloc_v3_pipeline
from training.hcmc_meta_utils import write_meta_csv
from training.package_v3_colab_bundle import package_v3_colab_bundle


class _DummyMegaLocNet(nn.Module):
    def __init__(self, out_dim: int = 8448):
        super().__init__()
        self.proj = nn.Linear(3 * 4 * 4, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = torch.nn.functional.adaptive_avg_pool2d(x, (4, 4)).flatten(1)
        return torch.nn.functional.normalize(self.proj(pooled), p=2, dim=-1)


class TestHCMCStageV33MegaLoc(unittest.TestCase):
    def test_preprocess_and_custom_encoder_l2_normalized_8448(self):
        im = Image.new("RGB", (640, 480), color=(30, 120, 210))
        t = preprocess_megaloc_pil(im)
        self.assertEqual(tuple(t.shape), (3, 322, 322))

        enc = MegaLocEncoder(custom_model=_DummyMegaLocNet(8448), device="cpu")
        vec = enc.encode_pil(im)
        self.assertEqual(vec.shape, (8448,))
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)

    def test_pca_whitening_both_svd_and_cov_paths_and_save_reload(self):
        rng = np.random.default_rng(123)
        # 1) N <= D (SVD branch)
        x_small = rng.standard_normal((120, 256)).astype(np.float32)
        x_small /= np.linalg.norm(x_small, axis=1, keepdims=True)
        p1 = fit_pca_whitening(x_small, out_dim=64, whiten=True)
        z1 = project_pca_whitening(x_small, p1["mean"], p1["components"], p1["scales"], as_fp16=True)
        self.assertEqual(z1.shape, (120, 64))
        self.assertEqual(z1.dtype, np.float16)
        self.assertTrue(np.allclose(np.linalg.norm(z1.astype(np.float32), axis=1), 1.0, atol=5e-3))

        # 2) N > D (chunked covariance branch) + save/reload
        x_large = rng.standard_normal((350, 128)).astype(np.float16)
        p2 = fit_pca_whitening(x_large, out_dim=48, whiten=True, chunk_size=100)
        self.assertGreater(p2["explained_variance_ratio"], 0.3)
        with tempfile.TemporaryDirectory() as tmp:
            save_pca_artifacts(tmp, p2)
            loaded = load_pca_artifacts(tmp)
            z_a = project_pca_whitening(x_large[:10], p2["mean"], p2["components"], p2["scales"], as_fp16=False)
            z_b = project_with_artifacts(x_large[:10], loaded, as_fp16=False)
            self.assertTrue(np.allclose(z_a, z_b, atol=1e-5))

    def test_synthetic_v3_3_pipeline_and_e3_evaluator(self):
        rng = np.random.default_rng(42)
        base_lat, base_lon = 10.78, 106.68
        clusters = 12
        prototypes = rng.standard_normal((clusters, 8448)).astype(np.float32)
        prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)

        def make_split(n_per_cluster: int, noise: float):
            feats, coords = [], []
            for c in range(clusters):
                la = base_lat + 0.005 * (c // 4)
                lo = base_lon + 0.005 * (c % 4)
                for _ in range(n_per_cluster):
                    v = prototypes[c] + noise * rng.standard_normal(8448).astype(np.float32)
                    v /= np.linalg.norm(v)
                    feats.append(v.astype(np.float16))
                    coords.append([la, lo])
            return np.asarray(feats, dtype=np.float16), np.asarray(coords, dtype=np.float32)

        ref_f, ref_c = make_split(20, 0.05)  # 240 ref rows
        val_f, val_c = make_split(4, 0.06)
        test_f, test_c = make_split(4, 0.06)
        ref_seqs = np.asarray([i // 2 for i in range(len(ref_f))], dtype=np.int32)

        res = evaluate_vpr_retrieval(test_f, test_c, ref_f, ref_c, ref_seq_ids=ref_seqs, device="cpu")
        self.assertEqual(res["top1"]["acc_50m"], 100.0)
        self.assertEqual(res["consensus_250m"]["acc_50m"], 100.0)

        with tempfile.TemporaryDirectory() as tmp:
            meta_dir = os.path.join(tmp, "meta")
            cache_dir = os.path.join(tmp, "cache")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(meta_dir, exist_ok=True)
            os.makedirs(cache_dir, exist_ok=True)

            for name_csv, name_cache, arr_f, arr_c in (
                ("train", "ref", ref_f, ref_c),
                ("val", "val", val_f, val_c),
                ("test", "test", test_f, test_c),
            ):
                rows = [
                    {
                        "record_uid": f"{name_csv}_{i}",
                        "source": "mapillary_v4",
                        "source_image_id": str(i),
                        "sequence_id": f"seq_{name_csv}_{i // 3}",
                        "lat": float(arr_c[i, 0]),
                        "lon": float(arr_c[i, 1]),
                        "compass_angle": 0,
                        "captured_at": "",
                        "width": 1024,
                        "height": "",
                        "image_url": f"https://example.com/{i}.jpg",
                        "license": "CC BY-SA 4.0",
                        "balance_cell_id": "c_0",
                        "author": "test",
                    }
                    for i in range(len(arr_f))
                ]
                write_meta_csv(os.path.join(meta_dir, f"hcmc_v3_{name_csv}_meta.csv"), rows)
                np.save(os.path.join(cache_dir, f"megaloc_{name_cache}_8448_fp16.npy"), arr_f)
                np.save(os.path.join(cache_dir, f"megaloc_{name_cache}_coords.npy"), arr_c)
                with open(os.path.join(cache_dir, f"megaloc_{name_cache}_meta.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "uids": [r["record_uid"] for r in rows],
                            "seqs": [r["sequence_id"] for r in rows],
                            "skipped_failed": 0,
                            "shape": list(arr_f.shape),
                        },
                        f,
                    )

            enc = MegaLocEncoder(custom_model=_DummyMegaLocNet(8448), device="cpu")
            manifest = run_megaloc_v3_pipeline(
                meta_dir=meta_dir,
                cache_dir=cache_dir,
                out_dir=out_dir,
                encoder=enc,
                pca_dim=64,
                resume=True,
                cleanup_raw_8448=True,
            )
            self.assertEqual(manifest["e3_test_pca512"]["top1"]["acc_50m"], 100.0)
            self.assertTrue(manifest["gate_v3_3"]["all_passed"])
            for fn in ("megaloc_ref_pca512_fp16.npy", "megaloc_ref_coords.npy", "megaloc_ref_seq_ids.npy", "pca_mean.npy", "pca_components.npy", "pca_scales.npy", "megaloc_v3_manifest.json"):
                self.assertTrue(os.path.exists(os.path.join(out_dir, fn)))
            self.assertFalse(os.path.exists(os.path.join(cache_dir, "megaloc_ref_8448_fp16.npy")))

    def test_v3_colab_notebook_and_bundle_zip_import_cleanly(self):
        nb_path = os.path.join(root_dir, "training", "hcmc_v3_megaloc_colab.ipynb")
        self.assertTrue(os.path.exists(nb_path))
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 5)

        with tempfile.TemporaryDirectory() as tmp:
            zpath = os.path.join(tmp, "v3_bundle.zip")
            package_v3_colab_bundle(out_zip=zpath)
            ex_dir = os.path.join(tmp, "work")
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(ex_dir)

            # Verify no .jpg and isolated import succeeds cleanly without CLIP/EasyOCR/vietnam_landmarks.csv
            self.assertFalse(os.path.exists(os.path.join(ex_dir, "data", "vietnam_landmarks.csv")))
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys; sys.path.insert(0, '.'); "
                    "from src.core.megaloc_encoder import MegaLocEncoder, fit_pca_whitening; "
                    "from training.extract_hcmc_megaloc import evaluate_vpr_retrieval; "
                    "print('V3_BUNDLE_OK')",
                ],
                cwd=ex_dir,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("V3_BUNDLE_OK", proc.stdout)

    def test_resume_from_legacy_ckpt_and_shard_consolidation(self):
        from unittest.mock import patch
        from training.extract_hcmc_megaloc import extract_split_megaloc_8448

        with tempfile.TemporaryDirectory() as tmp:
            csv_p = os.path.join(tmp, "mini.csv")
            rows = [
                {
                    "record_uid": f"u_{i}",
                    "source": "mapillary_v4",
                    "source_image_id": str(i),
                    "sequence_id": f"seq_{i % 2}",
                    "lat": 10.78 + 0.001 * i,
                    "lon": 106.68 + 0.001 * i,
                    "compass_angle": 0,
                    "captured_at": "",
                    "width": 1024,
                    "height": "",
                    "image_url": f"https://example.com/{i}.jpg",
                    "license": "CC BY-SA 4.0",
                    "balance_cell_id": "c0",
                    "author": "t",
                }
                for i in range(6)
            ]
            write_meta_csv(csv_p, rows)

            # Seed legacy _ckpt_megaloc_ref.npz with first 2 items
            cache_dir = os.path.join(tmp, "cache")
            os.makedirs(cache_dir, exist_ok=True)
            np.savez(
                os.path.join(cache_dir, "_ckpt_megaloc_ref.npz"),
                features=np.ones((2, 8448), dtype=np.float16) * 0.01,
                coords=np.asarray([[10.78, 106.68], [10.781, 106.681]], dtype=np.float32),
            )
            with open(os.path.join(cache_dir, "_ckpt_megaloc_ref_meta.json"), "w", encoding="utf-8") as f:
                json.dump({"uids": ["u_0", "u_1"], "seqs": ["seq_0", "seq_1"], "attempted_uids": ["u_0", "u_1"]}, f)

            enc = MegaLocEncoder(custom_model=_DummyMegaLocNet(8448), device="cpu")
            dummy_im = Image.new("RGB", (64, 64), color=(100, 150, 200))

            def fake_dl(r, timeout=8):
                return (r["record_uid"], r["sequence_id"], float(r["lat"]), float(r["lon"]), dummy_im)

            with patch("training.extract_hcmc_megaloc._download_rgb_image", side_effect=fake_dl):
                res = extract_split_megaloc_8448(
                    csv_path=csv_p,
                    cache_dir=cache_dir,
                    split_name="ref",
                    encoder=enc,
                    batch_size=2,
                    workers=2,
                    checkpoint_every=2,
                    resume=True,
                )
            self.assertEqual(res["extracted"], 6)
            arr = np.load(res["feat_path"], allow_pickle=False)
            self.assertEqual(arr.shape, (6, 8448))
            self.assertFalse(os.path.exists(os.path.join(cache_dir, "_ckpt_megaloc_ref.npz")))


if __name__ == "__main__":
    unittest.main()
