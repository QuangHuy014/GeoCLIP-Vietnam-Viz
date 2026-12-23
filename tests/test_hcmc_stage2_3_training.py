import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import torch

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.core.hcmc_location_encoder import (
    HCMCGeoLocationEncoder,
    TrainableImageEncoderMLP,
    equal_earth_projection_device_safe,
)
from src.core.image_encoder import StandaloneImageEncoder
from src.gis.projections import equal_earth_projection
from training.train_geoclip_hcmc import build_hcmc_gps_gallery, train_geoclip_hcmc


class TestHCMCStage2And3(unittest.TestCase):
    def test_equal_earth_device_safe_parity(self):
        coords = torch.tensor([[10.8165, 106.7185], [10.7769, 106.7009], [21.0285, 105.8542]], dtype=torch.float32)
        ref = equal_earth_projection(coords)
        cur = equal_earth_projection_device_safe(coords)
        self.assertTrue(torch.allclose(ref, cur, atol=1e-6))

    def test_hcmc_location_encoder_warmstart_and_strict_reload(self):
        base_loc = os.path.join(root_dir, "weights", "location_encoder_weights.pth")
        self.assertTrue(os.path.exists(base_loc))

        enc = HCMCGeoLocationEncoder(
            sigmas=(1.0, 16.0, 256.0, 2048.0, 8192.0),
            base_weights_path=base_loc,
            seed=42,
            device="cpu",
        )
        coords = torch.tensor([[10.8165, 106.7185], [10.8115, 106.6762]], dtype=torch.float32)
        out1 = enc(coords)
        self.assertEqual(tuple(out1.shape), (2, 512))
        self.assertTrue(torch.isfinite(out1).all())

        with tempfile.TemporaryDirectory() as tmp:
            w_path = os.path.join(tmp, "loc_hcmc.pth")
            torch.save(enc.state_dict(), w_path)
            enc2 = HCMCGeoLocationEncoder(
                sigmas=(1.0, 16.0, 256.0, 2048.0, 8192.0),
                hcmc_weights_path=w_path,
                seed=999,
                device="cpu",
            )
            out2 = enc2(coords)
            self.assertTrue(torch.allclose(out1, out2, atol=1e-6))

    def test_trainable_mlp_state_dict_compatible_with_standalone_image_encoder(self):
        base_mlp = os.path.join(root_dir, "weights", "image_encoder_mlp_weights.pth")
        self.assertTrue(os.path.exists(base_mlp))

        wrapper = TrainableImageEncoderMLP(base_mlp_weights_path=base_mlp, dropout_p=0.1)
        keys = set(wrapper.mlp.state_dict().keys())
        self.assertEqual(keys, {"0.weight", "0.bias", "2.weight", "2.bias"})

        # Verify eval() forward has deterministic 512D output
        wrapper.eval()
        x = torch.randn(3, 768)
        y1 = wrapper(x)
        y2 = wrapper(x)
        self.assertEqual(tuple(y1.shape), (3, 512))
        self.assertTrue(torch.allclose(y1, y2, atol=1e-6))

    def test_synthetic_hcmc_training_loop_and_manifest(self):
        cfg_path = os.path.join(root_dir, "configs", "places365", "hcmc_training_config.json")
        rng = np.random.default_rng(7)
        n_tr, n_va, n_te = 24, 8, 8

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = os.path.join(tmp, "clip_cache")
            out_dir = os.path.join(tmp, "weights_out")
            os.makedirs(cache_dir, exist_ok=True)

            for name, n in (("train", n_tr), ("val", n_va), ("test", n_te)):
                feats = rng.standard_normal((n, 768)).astype(np.float16)
                lats = rng.uniform(10.70, 10.88, size=(n, 1)).astype(np.float32)
                lons = rng.uniform(106.60, 106.80, size=(n, 1)).astype(np.float32)
                coords = np.concatenate([lats, lons], axis=1)
                np.save(os.path.join(cache_dir, f"hcmc_{name}_clip_fp16.npy"), feats)
                np.save(os.path.join(cache_dir, f"hcmc_{name}_coords.npy"), coords)

            manifest = train_geoclip_hcmc(
                clip_cache_dir=cache_dir,
                config_path=cfg_path,
                out_dir=out_dir,
                base_mlp_path=None,
                base_loc_path=None,
                epochs=2,
                batch_size=12,
                hard_neg_count=64,
                eval_every=1,
                seed=42,
                device="cpu",
            )
            self.assertEqual(manifest["schema_version"], "geoclip_hcmc_v1.0")
            self.assertEqual(manifest["sigmas"], [1.0, 16.0, 256.0, 2048.0, 8192.0])
            for fname in (
                "image_encoder_mlp_hcmc.pth",
                "location_encoder_hcmc.pth",
                "hcmc_gps_coords.npy",
                "hcmc_geo_embeddings.npy",
                "model_manifest.json",
            ):
                self.assertTrue(os.path.exists(os.path.join(out_dir, fname)))

            gal_emb = np.load(os.path.join(out_dir, "hcmc_geo_embeddings.npy"), allow_pickle=False)
            norms = np.linalg.norm(gal_emb, axis=1)
            self.assertTrue(np.allclose(norms, 1.0, atol=1e-4))

    def test_colab_notebook_valid_nbformat_and_gallery_builder(self):
        nb_path = os.path.join(root_dir, "training", "geoclip_hcmc_colab.ipynb")
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 5)

        cfg_path = os.path.join(root_dir, "configs", "places365", "hcmc_training_config.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            bounds = json.load(f)["bounds"]
        osm_path = os.path.join(root_dir, "data", "hcmc_v1", "hcmc_osm_pois.jsonl")
        gal = build_hcmc_gps_gallery(bounds=bounds, grid_step_deg=0.01, osm_pois_jsonl=osm_path)
        self.assertGreater(len(gal), 2000)

    def test_colab_bundle_zip_imports_cleanly_in_isolation(self):
        zip_path = os.path.join(root_dir, "training", "geoclip_hcmc_colab_bundle.zip")
        if not os.path.exists(zip_path):
            self.skipTest("Colab bundle zip not built")
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(tmp)
            proc = subprocess.run(
                [sys.executable, "-c", "import training.train_geoclip_hcmc, training.extract_hcmc_clip_features"],
                cwd=tmp,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
