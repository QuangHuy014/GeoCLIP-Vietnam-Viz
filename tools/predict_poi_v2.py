# ==============================================================================
# TOOL: Single-Image V2 Prediction CLI (P4-09)
# RESPONSIBILITY: Offline full-catalog prediction from one local image (A0/T/A/B)
# ==============================================================================

import argparse
import json
import os
import sys

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.core.image_input import InvalidImageError
from src.retrieval.poi_v2_service import VietnamPOIRetrievalService


def main():
    parser = argparse.ArgumentParser(description="Predict Top-K Vietnamese POIs from a single image (V2)")
    parser.add_argument("--image", required=True, help="Path to local image file")
    parser.add_argument("--scope", default="vietnam_poi_v2", choices=["vietnam_poi_v2"])
    parser.add_argument("--catalog-version", default="v2_8a77f63ed007")
    parser.add_argument("--variant", default="B", choices=["A0", "T", "A", "B"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--offline", action="store_true", default=True)
    args = parser.parse_args()

    svc = VietnamPOIRetrievalService(
        root_dir=root_dir,
        catalog_version=args.catalog_version,
        variant=args.variant,
        offline=args.offline,
    )
    try:
        res = svc.predict(args.image, top_k=args.top_k, variant=args.variant)
    except InvalidImageError as exc:
        print(json.dumps({"status": "INVALID_IMAGE", "code": exc.code, "message": exc.message}, ensure_ascii=False, indent=2))
        sys.exit(1)

    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
