# ==============================================================================
# UNIT & INTEGRATION TESTS: Stage V3-4 (MegaLoc LoRA, CosPlace, GeoMS & Gate)
# ==============================================================================

import ast
import json
import os
import random
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.core.megaloc_arch import MegaLoc
from src.core.megaloc_encoder import MegaLocEncoder
from src.core.megaloc_lora import (
    LoRALinear,
    apply_megaloc_lora,
    load_megaloc_lora,
    merge_megaloc_lora,
    save_megaloc_lora,
)
from training.package_v3_colab_bundle import package_v3_colab_bundle
from training.train_v3_lora_vpr import (
    GeoMultiSimilarityLoss,
    GeoPKBatchSampler,
    augment_street_pil,
    build_cosplace_classes,
    evaluate_lora_gate,
    train_v3_lora_vpr,
)


class _TinyAttn(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        attn = torch.softmax((q @ k.transpose(-2, -1)) / max(1.0, (q.shape[-1] ** 0.5)), dim=-1)
        return self.proj(attn @ v)


class _TinyBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _TinyAttn(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.attn(self.norm1(x))


class _TinyBackbone(nn.Module):
    def __init__(self, dim: int = 32, depth: int = 6):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, kernel_size=14, stride=14)
        self.blocks = nn.ModuleList([_TinyBlock(dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        b = images.shape[0]
        tok = self.patch(images).flatten(2).transpose(1, 2)  # [B, N, D]
        for blk in self.blocks:
            tok = blk(tok)
        tok = self.norm(tok)
        return tok.mean(dim=1)


class _TinyAggregator(nn.Module):
    def __init__(self, dim: int = 32, out_dim: int = 64):
        super().__init__()
        self.agg = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
        self.linear = nn.Linear(dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.agg(x))


class _TinyMegaLoc(nn.Module):
    def __init__(self, dim: int = 32, depth: int = 6, out_dim: int = 64):
        super().__init__()
        self.backbone = _TinyBackbone(dim=dim, depth=depth)
        self.aggregator = _TinyAggregator(dim=dim, out_dim=out_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        images = F.interpolate(images, size=(56, 56), mode="bilinear", align_corners=False)
        return F.normalize(self.aggregator(self.backbone(images)), p=2, dim=-1)


class TestHCMCStageV34LoRA(unittest.TestCase):
    def test_real_megaloc_lora_param_scope_and_freeze(self):
        model = MegaLoc(feat_dim=8448)
        info = apply_megaloc_lora(model, r=16, lora_alpha=32, dropout=0.1, num_last_blocks=4, unfreeze_agg_head=True)

        self.assertEqual(info["target_block_indices"], [8, 9, 10, 11])
        self.assertEqual(len(info["wrapped_layers"]), 8)  # 4 blocks * {qkv, proj}
        # Expect ~1.77M trainable params (294,912 LoRA + ~1,476K aggregator.agg + 1,536 norm)
        self.assertGreater(info["trainable_params"], 1_700_000)
        self.assertLess(info["trainable_params"], 1_900_000)

        for name, param in model.named_parameters():
            if name.startswith("aggregator.linear."):
                self.assertFalse(param.requires_grad, f"{name} must stay frozen")
            if any(name.startswith(f"backbone.blocks.{i}.") for i in range(8)):
                self.assertFalse(param.requires_grad, f"{name} in earlier block must stay frozen")
        for idx in (8, 9, 10, 11):
            self.assertIsInstance(model.backbone.blocks[idx].attn.qkv, LoRALinear)
            self.assertIsInstance(model.backbone.blocks[idx].attn.proj, LoRALinear)

        del model

    def test_zero_init_parity_save_load_merge_and_encoder_integration(self):
        torch.manual_seed(7)
        base = _TinyMegaLoc(dim=32, depth=6, out_dim=64)
        base_sd = {k: v.clone() for k, v in base.state_dict().items()}
        x = torch.randn(2, 3, 56, 56)

        base.eval()
        with torch.no_grad():
            y_base = base(x)

        # Apply LoRA (lora_B=0 -> identical forward at step 0)
        wrapped = _TinyMegaLoc(dim=32, depth=6, out_dim=64)
        wrapped.load_state_dict(base_sd)
        cfg = apply_megaloc_lora(wrapped, r=4, lora_alpha=8, dropout=0.0, num_last_blocks=2, unfreeze_agg_head=True)
        wrapped.eval()
        with torch.no_grad():
            y_step0 = wrapped(x)
        self.assertTrue(torch.allclose(y_base, y_step0, atol=1e-6))

        # Perturb LoRA + agg weights and verify save -> unmerged reload vs merged reload parity
        with torch.no_grad():
            for blk in wrapped.backbone.blocks[-2:]:
                blk.attn.qkv.lora_B.add_(0.05)
                blk.attn.proj.lora_B.sub_(0.03)
            for p in wrapped.aggregator.agg.parameters():
                p.add_(0.02)
            y_trained = wrapped(x)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "tiny_lora.pt")
            save_megaloc_lora(wrapped, ckpt, lora_config=cfg, extra_meta={"epoch": 1})

            unmerged = _TinyMegaLoc(dim=32, depth=6, out_dim=64)
            unmerged.load_state_dict(base_sd)
            load_megaloc_lora(unmerged, ckpt, merge=False)
            unmerged.eval()
            with torch.no_grad():
                y_unmerged = unmerged(x)

            merged = _TinyMegaLoc(dim=32, depth=6, out_dim=64)
            merged.load_state_dict(base_sd)
            enc = MegaLocEncoder(custom_model=merged, device="cpu", lora_weights_path=ckpt, merge_lora=True)
            self.assertTrue(enc.lora_loaded)
            with torch.no_grad():
                y_merged = enc.model(x)

            self.assertTrue(torch.allclose(y_trained, y_unmerged, atol=1e-5))
            self.assertTrue(torch.allclose(y_unmerged, y_merged, atol=1e-5))
            for blk in enc.model.backbone.blocks:
                self.assertNotIsInstance(blk.attn.qkv, LoRALinear)
                self.assertNotIsInstance(blk.attn.proj, LoRALinear)

    def test_cosplace_pk_sampler_augment_and_geo_ms_masks(self):
        rows = []
        # Cell A heading 45 deg (5 images -> kept), Cell B heading 200 deg (4 images -> kept), Cell C (2 images -> dropped)
        for i in range(5):
            rows.append({"record_uid": f"a{i}", "lat": 10.7700 + i * 0.0001, "lon": 106.7000, "compass_angle": 45.0})
        for i in range(4):
            rows.append({"record_uid": f"b{i}", "lat": 10.7800 + i * 0.0001, "lon": 106.7100, "compass_angle": 200.0})
        for i in range(2):
            rows.append({"record_uid": f"c{i}", "lat": 10.7900, "lon": 106.7200, "compass_angle": 10.0})

        kept, stats = build_cosplace_classes(rows, cell_deg=0.00225, num_angle_bins=4, min_per_class=4, seed=42)
        self.assertEqual(stats["num_classes"], 2)
        self.assertEqual(stats["kept_rows"], 9)

        sampler = GeoPKBatchSampler([r["_class_id"] for r in kept], p_classes=2, k_per_class=3, steps_per_epoch=4, seed=42)
        batches = list(sampler)
        self.assertEqual(len(batches), 4)
        self.assertTrue(all(len(b) == 6 for b in batches))

        im = Image.new("RGB", (240, 180), color=(90, 140, 190))
        aug = augment_street_pil(im, rng=random.Random(123))
        self.assertEqual(aug.mode, "RGB")
        self.assertGreaterEqual(aug.size[0], 32)
        self.assertGreaterEqual(aug.size[1], 32)

        # Explicitly test GeoMultiSimilarityLoss geographic + compass pair masks:
        # 0: anchor at (10.77000, 106.70000), angle 10 deg
        # 1: 50m away (~+0.00045 lat), angle 35 deg -> diff 25 <= 60 -> positive
        # 2: 200m away (~+0.00180 lat), angle 15 deg -> buffer zone [100m, 300m] -> neutral
        # 3: 400m away (~+0.00360 lat), angle 10 deg -> > 300m -> negative
        # 4: 80m away (~+0.00072 lat), angle 130 deg -> diff 120 > 60 -> neutral (even though < 100m!)
        coords = torch.tensor([
            [10.77000, 106.70000],
            [10.77045, 106.70000],
            [10.77180, 106.70000],
            [10.77360, 106.70000],
            [10.77072, 106.70000],
        ], dtype=torch.float32)
        angles = torch.tensor([10.0, 35.0, 15.0, 10.0, 130.0], dtype=torch.float32)
        loss_fn = GeoMultiSimilarityLoss(pos_max_m=100.0, neg_min_m=300.0, max_angle_diff=60.0)
        pos_m, neg_m = loss_fn.build_pair_masks(coords, angles)

        self.assertTrue(bool(pos_m[0, 1].item()))
        self.assertFalse(bool(pos_m[0, 2].item()))
        self.assertFalse(bool(neg_m[0, 2].item()))
        self.assertTrue(bool(neg_m[0, 3].item()))
        self.assertFalse(bool(pos_m[0, 4].item()))
        self.assertFalse(bool(neg_m[0, 4].item()))

        emb = torch.randn(5, 32, requires_grad=True)
        loss, st = loss_fn(emb, coords, angles)
        self.assertGreater(st["valid_anchors"], 0)
        loss.backward()
        self.assertIsNotNone(emb.grad)

    def test_synthetic_train_with_grad_checkpoint_reload_and_gate(self):
        base_factory = lambda: _TinyMegaLoc(dim=32, depth=6, out_dim=64)
        torch.manual_seed(99)
        ref_init = base_factory().state_dict()

        with tempfile.TemporaryDirectory() as tmp:
            img_dir = os.path.join(tmp, "imgs")
            os.makedirs(img_dir, exist_ok=True)
            train_items = []
            # 2 far clusters (each at 4 images, separated by ~1.1km)
            for cid, (la, lo, col) in enumerate([
                (10.7600, 106.6800, (220, 40, 40)),
                (10.7700, 106.6900, (40, 40, 220)),
            ]):
                for k in range(4):
                    p = os.path.join(img_dir, f"c{cid}_{k}.jpg")
                    Image.new("RGB", (64, 64), color=col).save(p, format="JPEG")
                    train_items.append({
                        "record_uid": f"tr_{cid}_{k}",
                        "_local_path": p,
                        "_lat": la + k * 0.00005,
                        "_lon": lo,
                        "_compass": 90.0,
                        "_class_id": cid,
                    })
            val_items = [train_items[0], train_items[4]]

            out_dir = os.path.join(tmp, "out_lora")
            res = train_v3_lora_vpr(
                meta_dir=tmp,
                scratch_dir=tmp,
                out_dir=out_dir,
                epochs=1,
                p_classes=2,
                k_per_class=2,
                lr=5e-4,
                lora_r=4,
                lora_alpha=8,
                lora_dropout=0.0,
                num_last_blocks=2,
                device="cpu",
                use_grad_checkpoint=True,
                custom_model_factory=lambda: self._clone_with_sd(_TinyMegaLoc(32, 6, 64), ref_init),
                pre_cached_train=train_items,
                pre_cached_val=val_items,
            )
            ckpt = res["lora_checkpoint"]
            self.assertTrue(os.path.exists(ckpt))

            # Verify ".inner." checkpointing prefix was stripped cleanly so load_megaloc_lora succeeds!
            raw = torch.load(ckpt, map_location="cpu", weights_only=False)
            self.assertTrue(all(".inner." not in k for k in raw["delta_state_dict"].keys()))

            clean_model = self._clone_with_sd(_TinyMegaLoc(32, 6, 64), ref_init)
            load_megaloc_lora(clean_model, ckpt, merge=True)

            # Verify evaluate_lora_gate keeps >= +2.0% and rejects < +2.0% or Hard-20 drop
            b_json = os.path.join(tmp, "base.json")
            l_pass_json = os.path.join(tmp, "lora_pass.json")
            l_fail_json = os.path.join(tmp, "lora_fail.json")
            with open(b_json, "w", encoding="utf-8") as f:
                json.dump({"pca1024_no_whiten_test_top1": {"acc_200m": 37.96, "acc_500m": 40.58}}, f)
            with open(l_pass_json, "w", encoding="utf-8") as f:
                json.dump({"e3_test_pca512": {"top1": {"acc_200m": 41.20, "acc_500m": 44.00}}}, f)
            with open(l_fail_json, "w", encoding="utf-8") as f:
                json.dump({"e3_test_pca512": {"top1": {"acc_200m": 38.90, "acc_500m": 41.10}}}, f)

            g_pass = evaluate_lora_gate(b_json, l_pass_json, hard20_gain_pct=2.5)
            self.assertTrue(g_pass["keep_lora"])
            self.assertEqual(g_pass["decision"], "KEEP_LORA")
            self.assertAlmostEqual(g_pass["delta_acc200m"], 3.24, places=2)

            g_fail_gain = evaluate_lora_gate(b_json, l_fail_json, hard20_gain_pct=0.0)
            self.assertFalse(g_fail_gain["keep_lora"])
            self.assertEqual(g_fail_gain["decision"], "REJECT_LORA_KEEP_ZEROSHOT")

            g_fail_hard20 = evaluate_lora_gate(b_json, l_pass_json, hard20_gain_pct=-2.5)
            self.assertFalse(g_fail_hard20["keep_lora"])

    @staticmethod
    def _clone_with_sd(model: nn.Module, sd: dict) -> nn.Module:
        model.load_state_dict(sd)
        return model

    def test_colab_lora_notebook_and_bundle_packaging(self):
        nb_path = os.path.join(root_dir, "training", "hcmc_v3_lora_colab.ipynb")
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        for cell in code_cells:
            src_lines = [ln for ln in "".join(cell["source"]).splitlines() if not ln.lstrip().startswith(("!", "%"))]
            ast.parse("\n".join(src_lines))
        full_src = "\n".join("".join(c["source"]) for c in code_cells)
        self.assertNotIn("install -u torchvision", full_src.lower())
        self.assertIn("train_v3_lora_vpr", full_src)
        self.assertIn("evaluate_lora_gate", full_src)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = os.path.join(tmp, "bundle.zip")
            out_path = package_v3_colab_bundle(bundle)
            self.assertEqual(out_path, bundle)
            extract_dir = os.path.join(tmp, "work")
            with zipfile.ZipFile(bundle, "r") as zf:
                names = zf.namelist()
                self.assertEqual(len(names), 19)  # 17 source/meta files + 2 minimal __init__.py
                zf.extractall(extract_dir)
            self.assertTrue(os.path.exists(os.path.join(extract_dir, "src", "core", "megaloc_lora.py")))
            self.assertTrue(os.path.exists(os.path.join(extract_dir, "training", "train_v3_lora_vpr.py")))
            import subprocess
            proc = subprocess.run(
                [sys.executable, "-c", "import src.core.megaloc_lora, training.train_v3_lora_vpr; print('OK_IMPORT')"],
                cwd=extract_dir,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("OK_IMPORT", proc.stdout)


if __name__ == "__main__":
    unittest.main()
