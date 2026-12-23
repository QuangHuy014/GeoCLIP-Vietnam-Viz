# ==============================================================================
# TOOL: Build Full-Catalog CLIP Text Embeddings Index (P4-03)
# RESPONSIBILITY: Batch-encode Catalog V2 prompts into L2-normalized float32 .npy
# ==============================================================================

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoProcessor, CLIPModel

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.retrieval.poi_text_index import (
    build_unique_prompt_table,
    extract_projected_text_features,
    load_prompt_config,
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_npy(path: str, arr: np.ndarray) -> None:
    tmp_path = path + ".tmp.npy"
    np.save(tmp_path, arr, allow_pickle=False)
    os.replace(tmp_path, path)


def atomic_write_json(path: str, obj: Any) -> None:
    tmp_path = path + ".tmp.json"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def load_catalog_records(catalog_dir: str) -> List[Dict[str, Any]]:
    jsonl_path = os.path.join(catalog_dir, "catalog.jsonl")
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"Missing catalog.jsonl: {jsonl_path}")
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser(description="Build CLIP text embeddings for Catalog V2")
    parser.add_argument("--catalog-version", default="v2_8a77f63ed007")
    parser.add_argument("--data-dir", default=os.path.join(root_dir, "data", "poi_v2"))
    parser.add_argument("--prompt-config", default=os.path.join(root_dir, "configs", "places365", "text_prompts.json"))
    parser.add_argument("--template-mode", default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit-csv", default=os.path.join(root_dir, "docs", "places365", "prompt_audit.csv"))
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    catalog_dir = os.path.join(args.data_dir, args.catalog_version)
    manifest_path = os.path.join(catalog_dir, "catalog_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        cat_manifest = json.load(f)

    records = load_catalog_records(catalog_dir)
    n_pois = len(records)
    poi_ids = [r["poi_id"] for r in records]
    if len(set(poi_ids)) != n_pois:
        raise ValueError("Duplicate poi_id detected in catalog.jsonl")

    prompt_cfg = load_prompt_config(args.prompt_config)
    template_mode = args.template_mode or prompt_cfg["default_template_mode"]
    model_name = prompt_cfg["clip_model_name"]
    max_tokens = int(prompt_cfg.get("max_tokens", 77))

    unique_prompts, row_to_unique_idx, row_prompts = build_unique_prompt_table(
        records, prompt_cfg, template_mode=template_mode
    )
    n_unique = len(unique_prompts)

    cache_key = hashlib.sha256(
        f"{cat_manifest['catalog_content_sha256']}|{prompt_cfg['prompt_version']}|{template_mode}|{model_name}".encode("utf-8")
    ).hexdigest()[:16]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[TextIndex] Catalog={args.catalog_version} POIs={n_pois:,} UniquePrompts={n_unique:,} Device={device}")

    clip_model = CLIPModel.from_pretrained(model_name, local_files_only=True).to(device)
    clip_model.eval()
    processor = AutoProcessor.from_pretrained(model_name, local_files_only=True)
    tokenizer = processor.tokenizer

    # Audit token lengths on unique prompts & build length-sorted order for fast CPU batching
    tok_lens = []
    truncated_samples = 0
    for i in range(0, n_unique, 512):
        batch_txt = unique_prompts[i:i + 512]
        enc_untrunc = tokenizer(batch_txt, truncation=False, padding=False)
        for ids in enc_untrunc["input_ids"]:
            L = len(ids)
            tok_lens.append(L)
            if L > max_tokens:
                truncated_samples += 1

    sorted_u_order = sorted(range(n_unique), key=lambda idx: tok_lens[idx])
    sorted_prompts = [unique_prompts[idx] for idx in sorted_u_order]

    os.makedirs(os.path.dirname(args.audit_csv), exist_ok=True)
    with open(args.audit_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["metric", "value"],
        )
        w.writeheader()
        w.writerow({"metric": "catalog_version", "value": args.catalog_version})
        w.writerow({"metric": "prompt_version", "value": prompt_cfg["prompt_version"]})
        w.writerow({"metric": "template_mode", "value": template_mode})
        w.writerow({"metric": "total_pois", "value": n_pois})
        w.writerow({"metric": "unique_prompts", "value": n_unique})
        w.writerow({"metric": "generic_template_rows_excluded_desc", "value": sum(1 for r in records if r.get("description_kind") == "GENERIC_TEMPLATE")})
        w.writerow({"metric": "descriptive_rows_included", "value": sum(1 for r in records if r.get("description_kind") == "DESCRIPTIVE")})
        w.writerow({"metric": "max_token_length", "value": max(tok_lens) if tok_lens else 0})
        w.writerow({"metric": "unique_prompts_exceeding_77_tokens", "value": truncated_samples})

    # Chunked checkpoint encode
    ckpt_dir = os.path.join(catalog_dir, ".tmp_text_chunks")
    os.makedirs(ckpt_dir, exist_ok=True)
    meta_ckpt = os.path.join(ckpt_dir, "meta.json")
    if args.resume and os.path.exists(meta_ckpt):
        with open(meta_ckpt, "r", encoding="utf-8") as f:
            old_meta = json.load(f)
        if old_meta.get("cache_key") != cache_key:
            print("[TextIndex] Cache invalidated due to catalog/prompt/model change.")
            for fn in os.listdir(ckpt_dir):
                os.remove(os.path.join(ckpt_dir, fn))
    else:
        for fn in os.listdir(ckpt_dir):
            os.remove(os.path.join(ckpt_dir, fn))

    atomic_write_json(meta_ckpt, {"cache_key": cache_key, "n_unique": n_unique})

    t0 = time.perf_counter()
    unique_chunks: List[np.ndarray] = []
    for chunk_idx, start in enumerate(range(0, n_unique, args.chunk_size)):
        end = min(start + args.chunk_size, n_unique)
        chunk_npy = os.path.join(ckpt_dir, f"chunk_{chunk_idx}.npy")
        chunk_sha_file = os.path.join(ckpt_dir, f"chunk_{chunk_idx}.sha256")
        if args.resume and os.path.exists(chunk_npy) and os.path.exists(chunk_sha_file):
            with open(chunk_sha_file, "r", encoding="utf-8") as f:
                expected = f.read().strip()
            if sha256_file(chunk_npy) == expected:
                unique_chunks.append(np.load(chunk_npy, allow_pickle=False))
                continue

        batch_vecs = []
        with torch.inference_mode():
            for b_start in range(start, end, args.batch_size):
                b_txt = sorted_prompts[b_start:min(b_start + args.batch_size, end)]
                toks = tokenizer(
                    b_txt,
                    padding=True,
                    truncation=True,
                    max_length=max_tokens,
                    return_tensors="pt",
                )
                feats = extract_projected_text_features(
                    clip_model,
                    toks["input_ids"].to(device),
                    toks["attention_mask"].to(device),
                )
                batch_vecs.append(feats.cpu().numpy().astype(np.float32))
        chunk_arr = np.concatenate(batch_vecs, axis=0)
        atomic_write_npy(chunk_npy, chunk_arr)
        with open(chunk_sha_file, "w", encoding="utf-8") as f:
            f.write(sha256_file(chunk_npy))
        unique_chunks.append(chunk_arr)
        print(f"  encoded {end:,}/{n_unique:,} unique prompts ({time.perf_counter() - t0:.1f}s)", flush=True)

    sorted_matrix = np.concatenate(unique_chunks, axis=0).astype(np.float32)
    unique_matrix = np.empty_like(sorted_matrix)
    unique_matrix[np.asarray(sorted_u_order, dtype=np.int64)] = sorted_matrix
    idx_arr = np.asarray(row_to_unique_idx, dtype=np.int64)
    full_matrix = unique_matrix[idx_arr]

    if full_matrix.shape[0] != n_pois or full_matrix.ndim != 2:
        raise RuntimeError(f"Unexpected text matrix shape: {full_matrix.shape}")
    if not np.isfinite(full_matrix).all():
        raise RuntimeError("Non-finite values in text_embeddings")
    norms = np.linalg.norm(full_matrix, axis=1)
    if np.any(np.abs(norms - 1.0) > 1e-3):
        raise RuntimeError("Text embeddings failed unit-norm check")

    text_npy_path = os.path.join(catalog_dir, "text_embeddings.npy")
    poi_ids_path = os.path.join(catalog_dir, "poi_ids.json")
    atomic_write_npy(text_npy_path, full_matrix)
    atomic_write_json(poi_ids_path, poi_ids)

    # Cleanup temp chunks after atomic commit
    for fn in os.listdir(ckpt_dir):
        os.remove(os.path.join(ckpt_dir, fn))
    os.rmdir(ckpt_dir)

    text_manifest = {
        "catalog_version": args.catalog_version,
        "catalog_content_sha256": cat_manifest["catalog_content_sha256"],
        "prompt_version": prompt_cfg["prompt_version"],
        "template_mode": template_mode,
        "clip_model_name": model_name,
        "num_rows": n_pois,
        "dim": int(full_matrix.shape[1]),
        "dtype": "float32",
        "l2_normalized": True,
        "build_sec": round(time.perf_counter() - t0, 2),
        "artifacts": {
            "text_embeddings.npy": sha256_file(text_npy_path),
            "poi_ids.json": sha256_file(poi_ids_path),
        },
    }
    atomic_write_json(os.path.join(catalog_dir, "text_index_manifest.json"), text_manifest)
    print(f"[OK] Text index ready: shape={full_matrix.shape} in {text_manifest['build_sec']}s")


if __name__ == "__main__":
    main()
