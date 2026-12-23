# ==============================================================================
# MODULE: Catalog Index Loader & Integrity Guard (P4-05)
# RESPONSIBILITY: Load and verify Catalog V2 metadata, POI IDs, and .npy indices
# ==============================================================================

import hashlib
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class IndexIntegrityError(RuntimeError):
    """Raised when catalog or embedding index artifacts fail integrity validation."""


class CatalogIndexBundle:
    """
    Immutable, verified in-memory bundle for full-catalog search (N=26,353).
    Loads only safe JSON/JSONL and allow_pickle=False NumPy matrices.
    """

    def __init__(
        self,
        catalog_dir: str,
        device: str = "cpu",
        verify_checksums: bool = True,
    ):
        self.catalog_dir = catalog_dir
        self.device = device

        manifest_path = os.path.join(catalog_dir, "index_manifest.json")
        catalog_path = os.path.join(catalog_dir, "catalog.jsonl")
        poi_ids_path = os.path.join(catalog_dir, "poi_ids.json")
        text_npy_path = os.path.join(catalog_dir, "text_embeddings.npy")
        geo_npy_path = os.path.join(catalog_dir, "geo_embeddings.npy")

        for p in (manifest_path, catalog_path, poi_ids_path, text_npy_path, geo_npy_path):
            if not os.path.exists(p):
                raise IndexIntegrityError(f"Missing required index artifact: {p}")

        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest: Dict[str, Any] = json.load(f)

        self.catalog_version: str = self.manifest["catalog_version"]
        expected_n = int(self.manifest["num_rows"])
        expected_text_dim = int(self.manifest["text_dim"])
        expected_geo_dim = int(self.manifest["geo_dim"])

        if verify_checksums:
            expected_hashes = self.manifest.get("artifacts", {})
            for fname, fpath in (
                ("catalog.jsonl", catalog_path),
                ("poi_ids.json", poi_ids_path),
                ("text_embeddings.npy", text_npy_path),
                ("geo_embeddings.npy", geo_npy_path),
            ):
                exp = expected_hashes.get(fname)
                if not exp:
                    raise IndexIntegrityError(f"Manifest missing SHA256 for {fname}")
                actual = sha256_file(fpath)
                if actual.lower() != exp.lower():
                    raise IndexIntegrityError(
                        f"Checksum mismatch for {fname}: expected {exp}, got {actual}"
                    )

        with open(poi_ids_path, "r", encoding="utf-8") as f:
            self.poi_ids: List[str] = json.load(f)

        self.records: List[Dict[str, Any]] = []
        with open(catalog_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))

        if len(self.records) != expected_n or len(self.poi_ids) != expected_n:
            raise IndexIntegrityError(
                f"Row count mismatch: manifest={expected_n}, catalog={len(self.records)}, poi_ids={len(self.poi_ids)}"
            )
        if len(set(self.poi_ids)) != expected_n:
            raise IndexIntegrityError("Duplicate poi_id in poi_ids.json")

        record_ids = [r["poi_id"] for r in self.records]
        if record_ids != self.poi_ids:
            raise IndexIntegrityError("Order/ID mismatch between catalog.jsonl and poi_ids.json")

        text_arr = np.load(text_npy_path, allow_pickle=False)
        geo_arr = np.load(geo_npy_path, allow_pickle=False)

        self._validate_matrix("text_embeddings", text_arr, expected_n, expected_text_dim)
        self._validate_matrix("geo_embeddings", geo_arr, expected_n, expected_geo_dim)

        self.text_matrix: torch.Tensor = torch.from_numpy(text_arr).to(self.device)
        self.geo_matrix: torch.Tensor = torch.from_numpy(geo_arr).to(self.device)
        self.catalog_count: int = expected_n

    @staticmethod
    def _validate_matrix(name: str, arr: np.ndarray, expected_n: int, expected_dim: int) -> None:
        if arr.dtype != np.float32:
            raise IndexIntegrityError(f"{name} dtype must be float32, got {arr.dtype}")
        if arr.shape != (expected_n, expected_dim):
            raise IndexIntegrityError(
                f"{name} shape mismatch: expected ({expected_n}, {expected_dim}), got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise IndexIntegrityError(f"{name} contains NaN or Inf")
        norms = np.linalg.norm(arr, axis=1)
        if np.any(norms <= 1e-6) or np.any(np.abs(norms - 1.0) > 1e-2):
            raise IndexIntegrityError(f"{name} failed unit-norm validation")
