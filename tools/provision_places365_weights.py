# ==============================================================================
# TOOL: Isolated One-Time Provision & Safe Conversion for Places365 ResNet18 (P3-01)
# RESPONSIBILITY: Fetch official checkpoint, extract pure tensor state_dict, verify weights_only=True
# ==============================================================================

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.request
from collections import OrderedDict

import torch
import torchvision.models as models

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

UPSTREAM_URL = "http://places2.csail.mit.edu/models_places365/resnet18_places365.pth.tar"
EXPECTED_BYTES = 45506139


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Isolated conversion for Places365 ResNet18 checkpoint")
    parser.add_argument(
        "--out",
        default=os.path.join(root_dir, "weights", "places365", "resnet18_places365_state_dict.pt"),
    )
    parser.add_argument(
        "--manifest",
        default=os.path.join(root_dir, "weights", "places365", "model_manifest.json"),
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        raw_path = os.path.join(tmp, "resnet18_places365.pth.tar")
        print(f"[1/4] Downloading {UPSTREAM_URL} ...")
        req = urllib.request.Request(UPSTREAM_URL, headers={"User-Agent": "VivuPlan-Provision/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(raw_path, "wb") as f:
            while True:
                chunk = r.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)

        actual_bytes = os.path.getsize(raw_path)
        if actual_bytes != EXPECTED_BYTES:
            raise RuntimeError(f"Size mismatch: expected {EXPECTED_BYTES}, got {actual_bytes}")
        raw_sha256 = sha256_file(raw_path)
        print(f"      Downloaded {actual_bytes} bytes, raw sha256={raw_sha256}")

        print("[2/4] Inspecting checkpoint & extracting pure tensor state_dict ...")
        weights_only_native = False
        try:
            ckpt = torch.load(raw_path, map_location="cpu", weights_only=True)
            weights_only_native = True
            print("      Native weights_only=True succeeded!")
        except Exception as exc:
            print(f"      Native weights_only=True failed as expected on legacy tar ({type(exc).__name__}); using isolated conversion.")
            ckpt = torch.load(raw_path, map_location="cpu", weights_only=False)

        raw_sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        clean_sd = OrderedDict()
        for k, v in raw_sd.items():
            if not isinstance(k, str) or not isinstance(v, torch.Tensor):
                raise ValueError(f"Unexpected non-tensor entry in state_dict: {k!r} ({type(v)})")
            if not torch.isfinite(v).all():
                raise ValueError(f"Non-finite tensor detected for key {k!r}")
            new_k = k[len("module."):] if k.startswith("module.") else k
            clean_sd[new_k] = v.detach().cpu().contiguous()

        # Verify strict compatibility with torchvision resnet18(num_classes=365) before saving
        ref_model = models.resnet18(weights=None, num_classes=365)
        missing, unexpected = ref_model.load_state_dict(clean_sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"Strict mismatch: missing={missing}, unexpected={unexpected}")

        torch.save(clean_sd, args.out)
        print(f"[3/4] Saved pure tensor state_dict -> {args.out}")

    # Verify reload strictly with weights_only=True
    reloaded = torch.load(args.out, map_location="cpu", weights_only=True)
    verify_model = models.resnet18(weights=None, num_classes=365)
    verify_model.load_state_dict(reloaded, strict=True)
    out_sha256 = sha256_file(args.out)
    out_bytes = os.path.getsize(args.out)
    print(f"[4/4] Verified weights_only=True reload OK! size={out_bytes} bytes, sha256={out_sha256}")

    if os.path.exists(args.manifest):
        with open(args.manifest, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        manifest["status"] = "PROVISIONED_WEIGHTS_ONLY_SAFE"
        manifest["checkpoint"]["upstream_raw_sha256"] = raw_sha256
        manifest["checkpoint"]["weights_only_native_upstream"] = weights_only_native
        manifest["checkpoint"]["sha256"] = out_sha256
        manifest["checkpoint"]["converted_size_bytes"] = out_bytes
        manifest["checkpoint"]["security_note"] = (
            "Approved one-time isolated conversion from official CSAILVision checkpoint to pure-tensor state_dict verified with torch.load(..., weights_only=True)."
        )
        with open(args.manifest, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        print(f"      Updated manifest: {args.manifest}")


if __name__ == "__main__":
    main()
