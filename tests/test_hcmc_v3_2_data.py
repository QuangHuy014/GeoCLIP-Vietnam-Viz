# ==============================================================================
# UNIT TESTS: Stage V3-2 (Dense KartaView + Mapillary Fine Grid & V3 Split)
# ==============================================================================

import json
import os
import sys
import tempfile
import unittest

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from training.collect_hcmc_kartaview_meta import collect_kartaview_metadata, parse_kartaview_item
from training.collect_hcmc_mapillary_meta import build_v3_fine_grid_cells, collect_mapillary_v3_fine_grid
from training.hcmc_meta_utils import compute_balance_cell_id, spatial_balance_records
from training.split_hcmc_dataset import run_v3_split_pipeline, split_by_sequence_groups


class TestHCMCStageV32Data(unittest.TestCase):
    def test_kartaview_parser_rejects_equirectangular_and_resolves_sizeprefix(self):
        bounds = {"lat_min": 10.69, "lat_max": 10.89, "lon_min": 106.59, "lon_max": 106.82}
        pano = {
            "id": "kv1",
            "projection": "EQUIRECTANGULAR",
            "lat": 10.81,
            "lng": 106.69,
            "fileurl": "https://storage1.openstreetcam.org/files/{{sizeprefix}}/1.jpg",
        }
        self.assertIsNone(parse_kartaview_item(pano, bounds))

        valid = {
            "id": "kv2",
            "projection": "PLANE",
            "isWrapped": "0",
            "lat": 10.8183,
            "lng": 106.6987,
            "heading": 180.0,
            "sequenceId": "seq_kv_99",
            "fileurl": "https://storage1.openstreetcam.org/files/{{sizeprefix}}/2.jpg",
        }
        parsed = parse_kartaview_item(valid, bounds, balance_cell_deg=0.00072)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["source"], "kartaview_v2")
        self.assertEqual(parsed["sequence_id"], "kv_seq_kv_99")
        self.assertIn("/lth/2.jpg", parsed["image_url"])
        self.assertEqual(parsed["balance_cell_id"], compute_balance_cell_id(10.8183, 106.6987, 0.00072))

    def test_kartaview_and_mapillary_v3_dry_runs(self):
        cfg_path = os.path.join(root_dir, "configs", "places365", "hcmc_training_config.json")
        hard20_plan = os.path.join(root_dir, "configs", "places365", "eval_query_plan_hcmc_hard20.json")

        res_kv = collect_kartaview_metadata(cfg_path, out_dir=".", dry_run=True)
        self.assertTrue(res_kv["dry_run"])
        self.assertGreater(res_kv["total_grid_cells"], 80)

        res_mly = collect_mapillary_v3_fine_grid(cfg_path, out_dir=".", token=None, dry_run=True)
        self.assertTrue(res_mly["dry_run"])
        self.assertTrue(res_mly["fine_grid"])
        self.assertGreater(res_mly["total_grid_cells"], 450)

        cells = build_v3_fine_grid_cells(cfg_path, hard20_plan_path=hard20_plan)
        for s, w, n, e in cells:
            self.assertLess((n - s) * (e - w), 0.01)

    def test_v3_split_85_75_75_leakage_free_and_hard20_excluded(self):
        rows = []
        for s_idx in range(60):
            seq = f"seq_v3_{s_idx:03d}"
            for k in range(5):
                rows.append(
                    {
                        "record_uid": f"mly_{s_idx}_{k}",
                        "source": "mapillary_v4",
                        "source_image_id": f"{s_idx}_{k}",
                        "sequence_id": seq,
                        "lat": 10.78 + 0.001 * (s_idx % 10),
                        "lon": 106.68 + 0.001 * k,
                        "compass_angle": 90,
                        "captured_at": "",
                        "width": 1024,
                        "height": "",
                        "image_url": f"https://example.com/{s_idx}_{k}.jpg",
                        "license": "CC BY-SA 4.0",
                        "balance_cell_id": f"c_{s_idx}",
                        "author": "test",
                    }
                )
        tr, va, te, audit = split_by_sequence_groups(rows, train_ratio=0.85, val_ratio=0.075, test_ratio=0.075, seed=42)
        self.assertTrue(audit["leakage_clean"])
        self.assertEqual(audit["sequence_overlap_count"], 0)
        self.assertEqual(audit["record_uid_overlap_count"], 0)
        self.assertEqual(len(tr) + len(va) + len(te), 300)
        self.assertGreater(len(tr), 230)
        self.assertGreaterEqual(len(va), 15)
        self.assertGreaterEqual(len(te), 15)

        # Kiểm tra pipeline loại đúng sequence đã nằm trong eval_manifest_hcmc_hard20.csv
        with tempfile.TemporaryDirectory() as tmpd:
            import csv as _csv
            from training.hcmc_meta_utils import write_meta_csv

            h20_csv = os.path.join(root_dir, "docs", "places365", "eval_manifest_hcmc_hard20.csv")
            leaked_seq = None
            with open(h20_csv, "r", encoding="utf-8", newline="") as f:
                for row in _csv.DictReader(f):
                    if row["source_note"].startswith("mapillary_seq:"):
                        leaked_seq = row["source_note"].split(":")[1]
                        break
            self.assertIsNotNone(leaked_seq)
            rows_with_leak = list(rows[:40])
            rows_with_leak.append({**rows[0], "record_uid": "mly_leak_01", "source_image_id": "leak1", "sequence_id": leaked_seq, "image_url": "https://example.com/leak1.jpg"})
            write_meta_csv(os.path.join(tmpd, "hcmc_mapillary_v3_meta.csv"), rows_with_leak)

            cfg_path = os.path.join(root_dir, "configs", "places365", "hcmc_training_config.json")
            out_audit = run_v3_split_pipeline(cfg_path, tmpd, include_kartaview=False, probe_urls=False)
            self.assertTrue(out_audit["leakage_clean"])
            self.assertEqual(out_audit["inputs"]["removed_hard20_holdout_leakage"], 1)

    def test_generated_v3_split_artifacts_and_zero_jpg_storage(self):
        meta_dir = os.path.join(root_dir, "training", "data_meta")
        audit_path = os.path.join(meta_dir, "hcmc_v3_split_audit.json")
        self.assertTrue(os.path.exists(audit_path), "Missing V3-2 split audit JSON")
        with open(audit_path, "r", encoding="utf-8") as f:
            audit = json.load(f)

        self.assertTrue(audit["leakage_clean"])
        self.assertEqual(audit["sequence_overlap_count"], 0)
        self.assertEqual(audit["record_uid_overlap_count"], 0)
        self.assertGreaterEqual(audit["total_clean_rows"], 30000)
        self.assertGreaterEqual(audit["split_counts"]["test"], 1500)
        self.assertGreaterEqual(audit["density_v3"]["inner_urban_density_per_km2"], 60.0)
        self.assertGreater(audit["density_v3"]["hard20_min_within_500m"], 0)

        for fname in ("hcmc_v3_train_meta.csv", "hcmc_v3_val_meta.csv", "hcmc_v3_test_meta.csv", "hcmc_mapillary_v3_meta.csv", "hcmc_kartaview_v3_meta.csv"):
            self.assertTrue(os.path.exists(os.path.join(meta_dir, fname)), f"Missing {fname}")

        # Zero .jpg saved anywhere inside training/
        jpgs = []
        for r_dir, _, fnames in os.walk(os.path.join(root_dir, "training")):
            for fn in fnames:
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    jpgs.append(os.path.join(r_dir, fn))
        self.assertEqual(jpgs, [])


if __name__ == "__main__":
    unittest.main()
