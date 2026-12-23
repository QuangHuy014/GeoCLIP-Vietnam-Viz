# ==============================================================================
# TOOL: Places365 Local Scene Demo CLI (P3-04)
# RESPONSIBILITY: Run local offline ResNet18 scene classification + category compatibility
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

from src.core.image_input import InvalidImageError, load_image_file_safe
from src.core.scene_classifier import get_scene_classifier
from src.retrieval.scene_mapping import SceneCategoryMapper


def main():
    parser = argparse.ArgumentParser(description="Local Places365 Scene Classifier Demo")
    parser.add_argument("--image", required=True, help="Path to local image file")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    clf = get_scene_classifier(weights_path=args.weights, device=args.device)
    mapper = SceneCategoryMapper(labels=clf.labels)
    mapped_indices = mapper.mapped_scene_indices(clf.labels)

    if clf.status != "AVAILABLE":
        print(json.dumps({
            "status": clf.status,
            "reason": clf.unavailable_reason,
            "top_scenes": [],
            "category_compatibility": {"informative": False, "mapped_mass": 0.0, "scores": {}},
        }, ensure_ascii=False, indent=2))
        sys.exit(2)

    try:
        img = load_image_file_safe(args.image)
    except InvalidImageError as exc:
        print(json.dumps({"status": "INVALID_IMAGE", "code": exc.code, "message": exc.message}, ensure_ascii=False, indent=2))
        sys.exit(1)

    res = clf.predict_image(img, top_k=args.top_k, mapped_indices=mapped_indices)
    compat = mapper.compute_compatibility(res["probs"], clf.labels)
    top_cats = sorted(compat["scores"].items(), key=lambda x: -x[1])[:5]

    out = {
        "status": res["status"],
        "top_scenes": res["top_scenes"],
        "margin": res["margin"],
        "entropy": res["entropy"],
        "normalized_entropy": res["normalized_entropy"],
        "mapped_mass": res["mapped_mass"],
        "category_compatibility_informative": compat["informative"],
        "top_compatible_categories": [{"category": k, "score": v} for k, v in top_cats if v > 0],
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
