import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.retrieval.catalog_index import IndexIntegrityError, sha256_file
from src.retrieval.poi_v2_service import VietnamPOIRetrievalService

RUNTIME_CONFIG_FILES = [
    "configs/places365/poi_taxonomy.json",
    "configs/places365/ranking_config.json",
    "configs/places365/scene_category_map.json",
    "configs/places365/ood_guard_config.json",
]

RUNTIME_WEIGHT_FILES = [
    "weights/image_encoder_mlp_weights.pth",
    "weights/places365/resnet18_places365_state_dict.pt",
    "weights/places365/categories_places365.txt",
    "weights/places365/model_manifest.json",
]

RUNTIME_CATALOG_FILES = [
    "index_manifest.json",
    "catalog_manifest.json",
    "catalog.jsonl",
    "poi_ids.json",
    "text_embeddings.npy",
    "geo_embeddings.npy",
    "global_geo_manifest.json",
    "global_geo_ref.npy",
    "global_geo_coords.npy",
]

FORBIDDEN_PATHS = [
    "data/vietnam_landmarks.csv",
    "data/images.jpg",
    "data/pilot_pn_gv",
    "eval_images",
]


def provision_bundle(src_root: Path, dst_root: Path, catalog_version: str) -> List[Dict[str, object]]:
    entries: List[Dict[str, object]] = []
    rel_paths = list(RUNTIME_CONFIG_FILES) + list(RUNTIME_WEIGHT_FILES) + [
        f"data/poi_v2/{catalog_version}/{fname}" for fname in RUNTIME_CATALOG_FILES
    ]
    for rel in rel_paths:
        src = src_root / rel
        if not src.exists():
            raise FileNotFoundError(f"Required runtime artifact missing: {src}")
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        entries.append(
            {
                "path": rel,
                "size_bytes": dst.stat().st_size,
                "sha256": sha256_file(str(dst)),
            }
        )
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="P6-03 Offline Bundle Provisioning, Integrity & Rollback Test")
    parser.add_argument("--catalog-version", default="v2_8a77f63ed007")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    smoke_img = ROOT / "data" / "images.jpg"
    if not smoke_img.exists():
        raise FileNotFoundError(f"Missing local smoke image: {smoke_img}")

    rollback_log: List[str] = []

    with tempfile.TemporaryDirectory(prefix="p6_bundle_stage_") as tmp:
        tmp_path = Path(tmp)
        bundle_dir = tmp_path / "runtime_bundle_next"
        bundle_dir.mkdir(parents=True, exist_ok=True)

        # 1. Provision strictly runtime artifacts
        manifest_entries = provision_bundle(ROOT, bundle_dir, args.catalog_version)
        total_bytes = sum(int(e["size_bytes"]) for e in manifest_entries)
        rollback_log.append(f"[1] Provisioned {len(manifest_entries)} runtime artifacts ({total_bytes / (1024*1024):.2f} MB) into {bundle_dir}")

        # Assert forbidden files were NOT copied into runtime bundle
        for forb in FORBIDDEN_PATHS:
            if (bundle_dir / forb).exists():
                raise RuntimeError(f"Forbidden raw/eval path leaked into bundle: {forb}")
        rollback_log.append("[2] Verified 0 raw CSV / image gallery / eval leaks inside runtime bundle")

        # 2. Boot VietnamPOIRetrievalService offline strictly from isolated bundle_dir
        svc = VietnamPOIRetrievalService(
            root_dir=str(bundle_dir),
            catalog_version=args.catalog_version,
            variant="B",
            offline=True,
            verify_checksums=True,
            enable_ood_guard_2a=True,
        )
        out = svc.predict(str(smoke_img), top_k=5)
        assert out["scope"] == "vietnam_poi_v2"
        assert out["catalog_count"] == 26353
        assert out["status"] in ("SUGGESTIONS_ONLY", "UNKNOWN")
        rollback_log.append(
            f"[3] Isolated offline boot + checksums PASSED | smoke_status={out['status']} | top1={(out['candidates'][0]['poi_id'] if out['candidates'] else 'NONE')}"
        )

        # 3. Tamper detection: corrupt text_embeddings.npy -> fail fast with IndexIntegrityError
        bad_bundle = tmp_path / "bad_bundle_text"
        shutil.copytree(bundle_dir, bad_bundle)
        tamper_npy = bad_bundle / "data" / "poi_v2" / args.catalog_version / "text_embeddings.npy"
        with open(tamper_npy, "r+b") as f:
            f.seek(128)
            orig = f.read(1)
            f.seek(128)
            f.write(bytes([orig[0] ^ 0xFF]))
        try:
            VietnamPOIRetrievalService(
                root_dir=str(bad_bundle),
                catalog_version=args.catalog_version,
                variant="B",
                offline=True,
                verify_checksums=True,
                enable_ood_guard_2a=True,
            )
            raise AssertionError("Tampered text_embeddings.npy did NOT fail!")
        except IndexIntegrityError as exc:
            rollback_log.append(f"[4] Tampered text_embeddings.npy blocked fail-fast: {exc}")

        # 4. Tamper detection: corrupt global_geo_ref.npy -> fail fast with RuntimeError
        bad_geo = tmp_path / "bad_bundle_global_geo"
        shutil.copytree(bundle_dir, bad_geo)
        tamper_geo = bad_geo / "data" / "poi_v2" / args.catalog_version / "global_geo_ref.npy"
        with open(tamper_geo, "r+b") as f:
            f.seek(128)
            orig = f.read(1)
            f.seek(128)
            f.write(bytes([orig[0] ^ 0xFF]))
        try:
            VietnamPOIRetrievalService(
                root_dir=str(bad_geo),
                catalog_version=args.catalog_version,
                variant="B",
                offline=True,
                verify_checksums=True,
                enable_ood_guard_2a=True,
            )
            raise AssertionError("Tampered global_geo_ref.npy did NOT fail!")
        except RuntimeError as exc:
            rollback_log.append(f"[5] Tampered global_geo_ref.npy blocked fail-fast: {exc}")

        # 5. Atomic release swap + rollback smoke test (preserving simulated user workspace files)
        deploy_root = tmp_path / "serving_host"
        user_uploads = deploy_root / "user_uploads"
        user_uploads.mkdir(parents=True, exist_ok=True)
        sentinel = user_uploads / "user_keep_me.txt"
        sentinel.write_text("do_not_delete_user_data", encoding="utf-8")

        active_cat_dir = deploy_root / "data" / "poi_v2" / "active"
        prev_release = deploy_root / "releases" / "v2_prev_backup"
        next_release = deploy_root / "releases" / args.catalog_version

        prev_release.mkdir(parents=True, exist_ok=True)
        (prev_release / "VERSION").write_text("v2_prev_backup", encoding="utf-8")
        shutil.copytree(bundle_dir, next_release)

        # Initial active = prev
        shutil.copytree(prev_release, active_cat_dir)
        assert (active_cat_dir / "VERSION").read_text(encoding="utf-8") == "v2_prev_backup"

        # Atomic promote: stage beside active, rename active -> old, rename stage -> active
        staged_new = deploy_root / "data" / "poi_v2" / ".staging_active"
        shutil.copytree(next_release, staged_new)
        old_backup = deploy_root / "data" / "poi_v2" / ".old_active"
        os.replace(active_cat_dir, old_backup)
        os.replace(staged_new, active_cat_dir)
        assert (active_cat_dir / "configs" / "places365" / "ood_guard_config.json").exists()
        rollback_log.append("[6] Atomic promote staging -> active succeeded cleanly")

        # Atomic rollback: restore .old_active -> active without touching user_uploads
        failed_new = deploy_root / "data" / "poi_v2" / ".rolled_back"
        os.replace(active_cat_dir, failed_new)
        os.replace(old_backup, active_cat_dir)
        assert (active_cat_dir / "VERSION").read_text(encoding="utf-8") == "v2_prev_backup"
        assert sentinel.exists() and sentinel.read_text(encoding="utf-8") == "do_not_delete_user_data"
        rollback_log.append("[7] Atomic rollback -> v2_prev_backup succeeded; user_uploads preserved intact")

    # Write release_manifest.json, artifact_integrity_report.md, rollback_smoke.txt
    docs_dir = ROOT / "docs" / "places365"
    release_manifest = {
        "schema_version": "p6_release_manifest_v1.0",
        "catalog_version": args.catalog_version,
        "scope": "vietnam_poi_v2",
        "deployment_mode": "PREVIEW_ONLY / RELATED_SUGGESTIONS",
        "artifact_count": len(manifest_entries),
        "total_runtime_bytes": total_bytes,
        "total_runtime_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "forbidden_raw_files_excluded": FORBIDDEN_PATHS,
        "artifacts": manifest_entries,
    }
    with open(docs_dir / "release_manifest.json", "w", encoding="utf-8") as f:
        json.dump(release_manifest, f, ensure_ascii=False, indent=2)

    integrity_md = [
        "# P6-03: Runtime Artifact Integrity Report",
        "",
        f"- **Catalog version:** `{args.catalog_version}`",
        f"- **Total runtime artifacts verified:** `{len(manifest_entries)}` files (`{release_manifest['total_runtime_mb']} MB`)",
        f"- **Strict offline mode:** `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `weights_only=True` (Places365), `allow_pickle=False` (.npy)",
        "- **Raw/eval exclusions verified:** `data/vietnam_landmarks.csv`, `data/images.jpg`, `data/pilot_pn_gv`, `eval_images`",
        "",
        "## Integrity & Tamper Checks",
        "- Isolated clean bundle boot & inference (`verify_checksums=True`): **PASS**",
        "- Corrupted `text_embeddings.npy` fail-fast (`IndexIntegrityError`): **PASS**",
        "- Corrupted `global_geo_ref.npy` fail-fast (`RuntimeError` SHA256 mismatch): **PASS**",
        "- Atomic directory swap promote & rollback with user file preservation: **PASS**",
        "",
        "## Artifact Checksums",
        "| Artifact Path | Size (MB) | SHA256 |",
        "| :--- | ---: | :--- |",
    ]
    for e in manifest_entries:
        mb = int(e["size_bytes"]) / (1024.0 * 1024.0)
        integrity_md.append(f"| `{e['path']}` | {mb:.2f} | `{e['sha256']}` |")

    with open(docs_dir / "artifact_integrity_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(integrity_md) + "\n")

    with open(docs_dir / "rollback_smoke.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(rollback_log) + "\n")

    for line in rollback_log:
        print(line)


if __name__ == "__main__":
    main()
